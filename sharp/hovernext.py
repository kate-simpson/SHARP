"""Run Hover-Next inference, or adopt an existing Hover-Next output directory.

Two entry points, same return type (a path to a directory of ``pred_*.tsv``
files that :func:`sharp.points.load_hovernext` can consume):

* :func:`run_inference` shells out to a cloned `hover_next_inference` repo's
  ``main.py`` to segment a WSI.
* :func:`resolve_output_dir` validates a directory you already have (e.g. from a
  previous run, a collaborator, or a non-Hover-Next tool that emits the same
  per-class TSV layout).

:func:`get_hovernext_dir` dispatches between the two based on a
:class:`HoverNextConfig`, so the rest of the package never has to care which
path produced the segmentation.

Notes that come from hard-won experience running this on Windows + 1 GPU:

* ``--inf_workers 0`` is required on Windows — OpenSlide handles don't pickle,
  so any worker count > 0 crashes the dataloader. It is the default here.
* ``.ndpi`` support requires a one-line edit to the repo's
  ``src/data_utils.py`` extension check. :func:`ensure_ndpi_support` applies it
  idempotently.
* A leftover ``*_inst.zip`` file-locking error at the very end of a run on
  Windows is harmless; results are already written.

Checkpoints and class vocabularies
----------------------------------
Hover-Next's class names depend on the weights. Lizard-Mitosis
(``lizard_convnextv2_{large,base,tiny}``, colon H&E) emits seven classes;
PanNuke (``pannuke_convnextv2_tiny_{1,2,3}``, 19 tissue types) emits five,
under entirely different filenames.

Since v0.9.4 nothing here hardcodes a vocabulary: :func:`discover_class_files`
globs ``pred_*.tsv`` and takes the class names from the filenames, so any
checkpoint works, including weights trained after this was written.
:func:`identify_taxonomy` names the result when it recognizes it, which is
recorded in the pipeline manifest so a matched CSV is never ambiguous about
whose vocabulary its labels come from.

One trap this creates and then closes: Hover-Next names its output folder after
the *slide*, not the weights, so two checkpoints sharing an ``output_root``
land in the same ``<slide_stem>/`` directory. :func:`run_inference` refuses to
reuse an output whose taxonomy disagrees with the configured checkpoint, and
``checkpoint_subdir=True`` avoids the collision entirely.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import (
    KNOWN_HN_TAXONOMIES,
    class_files_for_checkpoint,
    taxonomy_for_checkpoint,
)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class HoverNextConfig:
    """How to obtain a Hover-Next segmentation.

    Provide EITHER an existing ``output_dir`` (adopt mode) OR enough to run
    inference (``repo_dir`` + ``input_slide``). If both are given, an existing,
    valid ``output_dir`` is reused and inference is skipped unless
    ``force_rerun`` is set.

    Parameters
    ----------
    output_dir:
        A directory of ``pred_*.tsv`` files to use directly. In run mode this is
        where results are expected to land (``output_root/<slide_stem>``); if
        left ``None`` it is derived from ``output_root`` and ``input_slide``.
    repo_dir:
        Path to a cloned ``hover_next_inference`` checkout (contains ``main.py``).
    input_slide:
        WSI to segment (``.ndpi``, ``.svs``, ``.tif``, ``.czi``, ``.mrxs``).
    output_root:
        Root under which Hover-Next writes ``<slide_stem>/``.
    checkpoint:
        Weights id. Colon tissue -> ``lizard_convnextv2_large``.
    tta:
        Test-time augmentation factor.
    inf_workers, pp_tiling, pp_workers:
        Inference / post-processing parallelism. ``inf_workers`` is forced to 0
        on Windows regardless of this value (see module docstring).
    python_executable:
        Interpreter to launch ``main.py`` with. Defaults to the current one;
        set this to the ``hovernext`` conda env's python if you are calling the
        package from a different environment.
    extra_args:
        Additional raw CLI args appended verbatim.
    patch_ndpi:
        If True, apply the ``.ndpi`` extension patch to the repo before running.
    force_rerun:
        Re-run inference even if a valid ``output_dir`` already exists.
    class_files:
        Class -> filename map used to validate/locate outputs.
    """

    # adopt mode
    output_dir: Optional[Path] = None

    # run mode
    repo_dir: Optional[Path] = None
    input_slide: Optional[Path] = None
    output_root: Optional[Path] = None
    checkpoint: str = "lizard_convnextv2_large"
    tta: int = 4
    inf_workers: int = 0
    pp_tiling: int = 10
    pp_workers: int = 15
    python_executable: str = field(default_factory=lambda: sys.executable)
    extra_args: List[str] = field(default_factory=list)

    patch_ndpi: bool = True
    force_rerun: bool = False
    class_files: Optional[Dict[str, str]] = None
    checkpoint_subdir: bool = False

    def __post_init__(self) -> None:
        for attr in ("output_dir", "repo_dir", "input_slide", "output_root"):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val))

    @property
    def mode(self) -> str:
        """'run' if able to invoke inference, else 'adopt'."""
        if self.repo_dir is not None and self.input_slide is not None:
            return "run"
        return "adopt"

    @property
    def checkpoint_slug(self) -> str:
        """Filesystem-safe form of ``checkpoint`` (ensembles join on ``+``)."""
        parts = [p.strip() for p in str(self.checkpoint).split(",") if p.strip()]
        return "+".join(parts) or "unknown"

    @property
    def taxonomy(self) -> Optional[str]:
        """Class taxonomy implied by ``checkpoint``, or None if unfamiliar."""
        return taxonomy_for_checkpoint(self.checkpoint)

    def effective_output_root(self) -> Optional[Path]:
        """``output_root``, with the checkpoint appended if ``checkpoint_subdir``.

        Hover-Next names its output folder after the *slide*, not the weights,
        so two checkpoints sharing an ``output_root`` write into the same
        ``<slide_stem>/`` directory. Setting ``checkpoint_subdir=True`` gives
        each checkpoint its own root and sidesteps that entirely.
        """
        if self.output_root is None:
            return None
        root = Path(self.output_root)
        return root / self.checkpoint_slug if self.checkpoint_subdir else root

    def derived_output_dir(self) -> Optional[Path]:
        """Where Hover-Next would write results for ``input_slide``."""
        if self.output_dir is not None:
            return self.output_dir
        root = self.effective_output_root()
        if root is not None and self.input_slide is not None:
            return root / self.input_slide.stem
        return None


# --------------------------------------------------------------------------- #
# class discovery
# --------------------------------------------------------------------------- #
PRED_GLOB = "pred_*.tsv"


def discover_class_files(output_dir: Path) -> Dict[str, str]:
    """Derive the class -> filename map from what a run actually wrote.

    Globs ``pred_*.tsv`` and strips the ``pred_`` prefix and ``.tsv`` suffix to
    get the class label, so any checkpoint's vocabulary is picked up without
    the package knowing it in advance -- Lizard-Mitosis, PanNuke, or weights you
    train yourself later.

    Returns an empty dict for a missing directory or one with no predictions;
    callers decide whether that is an error.

    >>> discover_class_files(d)                      # doctest: +SKIP
    {'epithelial-cell': 'pred_epithelial-cell.tsv', 'lymphocyte': 'pred_lymphocyte.tsv'}
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return {}
    return {
        p.name[len("pred_"):-len(".tsv")]: p.name
        for p in sorted(output_dir.glob(PRED_GLOB))
        if p.name.startswith("pred_") and p.name.endswith(".tsv")
    }


def identify_taxonomy(class_files: Dict[str, str]) -> str:
    """Name the taxonomy a discovered class map most resembles.

    Returns a key of :data:`sharp.config.KNOWN_HN_TAXONOMIES` (``"lizard"``
    / ``"pannuke"``) or ``"unknown"``. Scored by filename overlap, so a partial
    run -- Hover-Next omits files for classes with zero detections -- still
    identifies correctly.
    """
    if not class_files:
        return "unknown"
    found = set(class_files.values())
    best, best_score = "unknown", 0
    for name, ref in KNOWN_HN_TAXONOMIES.items():
        score = len(found & set(ref.values()))
        if score > best_score:
            best, best_score = name, score
    return best


def describe_output(output_dir: Path) -> Dict:
    """Summarize a Hover-Next output directory for the manifest / logs."""
    discovered = discover_class_files(output_dir)
    return {
        "output_dir": str(output_dir),
        "taxonomy": identify_taxonomy(discovered),
        "classes": sorted(discovered),
        "class_files": discovered,
        "n_class_files": len(discovered),
    }


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #
def find_hovernext_output(base: Path, max_depth: int = 4) -> tuple:
    """Find the directory under ``base`` that actually holds ``pred_*.tsv``.

    Adopting a previous run by pointing at ``<hovernext_root>/<sample_id>``
    only works if the predictions sit directly there. They often don't: with
    ``checkpoint_subdir=True`` the layout is
    ``<sample_id>/<checkpoint>/<he_stem>/``, and Hover-Next names its leaf
    folder after the H&E file regardless. Checking only that the sample folder
    *exists* hands the pipeline an empty directory, which fails later and
    further from the cause.

    Returns ``(chosen, all_candidates)``; ``chosen`` is None when nothing under
    ``base`` contains predictions. Several candidates means several checkpoints
    were run for this sample, which the caller should surface rather than pick
    silently.
    """
    base = Path(base)
    if not base.is_dir():
        return None, []

    candidates: List[Path] = []
    frontier = [(base, 0)]
    while frontier:
        current, depth = frontier.pop(0)
        if any(current.glob(PRED_GLOB)):
            candidates.append(current)      # don't descend into a match
            continue
        if depth >= max_depth:
            continue
        try:
            frontier.extend((c, depth + 1) for c in sorted(current.iterdir())
                            if c.is_dir())
        except OSError:
            continue

    if not candidates:
        return None, []
    candidates = sorted(candidates, key=lambda p: tuple(p.parts))
    return candidates[-1], candidates


def output_is_complete(
    output_dir: Path,
    class_files: Optional[Dict[str, str]] = None,
    require_all: bool = False,
) -> bool:
    """Whether ``output_dir`` looks like a usable Hover-Next result.

    With ``class_files=None`` (the default since v0.9.4) this is checkpoint
    agnostic: any ``pred_*.tsv`` counts. Pass an explicit map to require that
    *specific* vocabulary -- which is how you make a Lizard-configured run fail
    loudly on a PanNuke output directory instead of silently loading nothing.

    ``require_all=True`` demands every expected class file. When no map was
    given, "expected" is inferred from the taxonomy the present files match;
    if they match none, there is nothing to be complete against and the check
    degrades to "at least one".
    """
    output_dir = Path(output_dir)
    if not output_dir.is_dir():
        return False

    if class_files is None:
        discovered = discover_class_files(output_dir)
        if not discovered:
            return False
        if not require_all:
            return True
        tax = identify_taxonomy(discovered)
        if tax == "unknown":
            return True  # no reference set to be complete against
        expected = KNOWN_HN_TAXONOMIES[tax]
        return all((output_dir / f).exists() for f in expected.values())

    present = [(output_dir / f).exists() for f in class_files.values()]
    return all(present) if require_all else any(present)


def resolve_output_dir(
    output_dir: Path,
    class_files: Optional[Dict[str, str]] = None,
) -> Path:
    """Validate and return a user-supplied Hover-Next output directory.

    Raises ``FileNotFoundError`` if it contains no usable ``pred_*.tsv``. This
    is the "bring your own segmentation" entry point — any tool that emits the
    same per-class TSV layout (columns ``x``, ``y`` in full-res H&E pixels)
    will work here, whatever its class names.
    """
    output_dir = Path(output_dir)
    if output_is_complete(output_dir, class_files):
        return output_dir

    # Distinguish "nothing there" from "there, but not the vocabulary you asked
    # for" -- the second is the PanNuke-output-with-Lizard-config case, and
    # saying so saves a long debugging detour.
    discovered = discover_class_files(output_dir)
    if discovered and class_files is not None:
        raise FileNotFoundError(
            f"{output_dir} contains {len(discovered)} pred_*.tsv file(s), but "
            f"none of the {len(class_files)} you configured via `class_files` / "
            f"`hn_class_files`.\n"
            f"  found:    {sorted(discovered.values())}\n"
            f"  expected: {sorted(class_files.values())}\n"
            f"This usually means the directory was produced by a different "
            f"checkpoint (looks like: {identify_taxonomy(discovered)}). Leave "
            f"`hn_class_files=None` to accept whatever the run wrote."
        )
    raise FileNotFoundError(
        f"No Hover-Next pred_*.tsv files found in {output_dir}. "
        "Expected files named like 'pred_<class>.tsv' with x/y columns."
    )


# --------------------------------------------------------------------------- #
# .ndpi patch
# --------------------------------------------------------------------------- #
def ensure_ndpi_support(repo_dir: Path) -> bool:
    """Idempotently add ``.ndpi`` to the repo's extension allow-list.

    Returns True if a change was made, False if support was already present or
    the target block could not be located.
    """
    data_utils = Path(repo_dir) / "src" / "data_utils.py"
    if not data_utils.exists():
        raise FileNotFoundError(f"Could not find {data_utils}")
    text = data_utils.read_text(encoding="utf-8")
    if '.ndpi' in text:
        return False

    anchor = 'extension != ".czi"'
    if anchor not in text:
        # repo layout changed; leave a clear signal rather than silently passing
        raise RuntimeError(
            "Could not find the extension check in src/data_utils.py to patch. "
            "Add '.ndpi' to the allowed-extensions block manually."
        )
    patched = text.replace(
        anchor,
        'extension != ".czi"\n            and extension != ".ndpi"',
        1,
    )
    patched = patched.replace(
        '"Only *.svs, *.tif, *.czi, and *.mrxs files supported"',
        '"Only *.svs, *.tif, *.czi, *.mrxs, and *.ndpi files supported"',
    )
    data_utils.write_text(patched, encoding="utf-8")
    return True


# --------------------------------------------------------------------------- #
# run inference
# --------------------------------------------------------------------------- #
def build_command(config: HoverNextConfig) -> List[str]:
    """Construct the ``main.py`` argument vector for ``config``."""
    if config.repo_dir is None or config.input_slide is None:
        raise ValueError("repo_dir and input_slide are required to run inference.")
    if config.output_root is None:
        raise ValueError("output_root is required to run inference.")

    inf_workers = config.inf_workers
    if platform.system() == "Windows" and inf_workers != 0:
        print("  NOTE: forcing --inf_workers 0 on Windows (OpenSlide pickling).")
        inf_workers = 0

    main_py = Path(config.repo_dir) / "main.py"
    cmd = [
        config.python_executable, str(main_py),
        "--input", str(config.input_slide),
        "--output_root", str(config.effective_output_root()) + os.sep,
        "--cp", config.checkpoint,
        "--tta", str(config.tta),
        "--inf_workers", str(inf_workers),
        "--pp_tiling", str(config.pp_tiling),
        "--pp_workers", str(config.pp_workers),
    ]
    cmd.extend(config.extra_args)
    return cmd



def check_environment(config: "HoverNextConfig", verbose: bool = False) -> tuple:
    """Verify the Hover-Next repo actually imports in its configured Python.

    Returns ``(ok, message)``. This costs a couple of seconds and catches the
    class of failure that otherwise surfaces only *after* a full registration
    has run -- a broken dependency in the inference environment, which the
    pipeline cannot see because inference runs in a subprocess.

    The most common instance is ``zarr``: Hover-Next imports
    ``zarr.ZipStore``, which zarr 3 moved out of the top-level namespace, so an
    unrelated package pulling the environment onto zarr 3 breaks inference
    while leaving everything else working.
    """
    repo = Path(config.repo_dir)
    if not repo.is_dir():
        return False, f"repo_dir does not exist: {repo}"
    if not (repo / "main.py").exists():
        return False, f"no main.py in {repo} -- is this the hover_next_inference repo?"

    code = (
        "import sys; sys.path.insert(0, r'{repo}');"
        "import src.post_process; import src.inference;"
        "print('HOVERNEXT_IMPORT_OK')"
    ).format(repo=str(repo))

    try:
        proc = subprocess.run(
            [config.python_executable, "-c", code],
            cwd=str(repo), capture_output=True, text=True, timeout=180,
        )
    except Exception as e:
        return False, f"could not launch {config.python_executable}: {e}"

    if "HOVERNEXT_IMPORT_OK" in (proc.stdout or ""):
        return True, "ok"

    err = (proc.stderr or proc.stdout or "").strip()
    hint = ""
    if "zarr" in err and "ZipStore" in err:
        hint = (
            "\n  FIX: this environment has zarr 3, but Hover-Next needs zarr 2.\n"
            "       pip install \"zarr<3\""
        )
    elif "No module named" in err:
        hint = "\n  FIX: install Hover-Next's requirements into this environment."
    return False, f"Hover-Next imports failed:\n{err}{hint}"


def run_inference(config: HoverNextConfig, verbose: bool = True) -> Path:
    """Run Hover-Next inference and return the resulting output directory.

    Skips the run if a valid output already exists and ``force_rerun`` is False.
    """
    out_dir = config.derived_output_dir()
    if (
        not config.force_rerun
        and out_dir is not None
        and output_is_complete(out_dir, config.class_files)
    ):
        # Hover-Next folders are named after the slide, not the weights, so an
        # existing directory may be a *different* checkpoint's result. Adopting
        # it silently would attach the wrong class vocabulary to this run.
        want = config.taxonomy
        got = identify_taxonomy(discover_class_files(out_dir))
        if want is not None and got != "unknown" and want != got:
            raise RuntimeError(
                f"{out_dir} already holds a '{got}' segmentation, but this "
                f"config asks for checkpoint {config.checkpoint!r} ('{want}').\n"
                f"Hover-Next names output folders by slide, not by weights, so "
                f"reusing this would mislabel every nucleus.\n"
                f"  FIX: set checkpoint_subdir=True (writes "
                f"<output_root>/{config.checkpoint_slug}/<slide>/), or point "
                f"output_root somewhere else, or pass force_rerun=True to "
                f"overwrite."
            )
        if verbose:
            print(f"  Reusing existing Hover-Next output: {out_dir} ({got})")
        return out_dir

    if config.repo_dir is None:
        raise ValueError("repo_dir not set; cannot run inference.")
    main_py = Path(config.repo_dir) / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(f"main.py not found in repo_dir: {main_py}")

    if config.patch_ndpi and str(config.input_slide).lower().endswith(".ndpi"):
        changed = ensure_ndpi_support(config.repo_dir)
        if verbose and changed:
            print("  Patched src/data_utils.py to allow .ndpi inputs.")

    eff_root = config.effective_output_root()
    if eff_root is not None:
        Path(eff_root).mkdir(parents=True, exist_ok=True)

    cmd = build_command(config)
    if verbose:
        print("  Running Hover-Next:\n    " + " ".join(cmd))

    proc = subprocess.run(
        cmd, cwd=str(config.repo_dir),
        capture_output=True, text=True,
    )
    if verbose:
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)
    if proc.returncode != 0:
        # The harmless Windows *_inst.zip locking error at the end can leave a
        # nonzero code while results are still written — fall back to checking
        # for the actual outputs before declaring failure.
        if out_dir is not None and output_is_complete(out_dir, config.class_files):
            if verbose:
                print(
                    "  Hover-Next exited nonzero but outputs are present "
                    "(likely the harmless *_inst.zip locking issue)."
                )
        else:
            msg = proc.stderr or proc.stdout or "(no captured output)"
            raise RuntimeError(
                f"Hover-Next inference failed (exit {proc.returncode}):\n{msg}"
            )

    if out_dir is None or not output_is_complete(out_dir, config.class_files):
        raise FileNotFoundError(
            f"Inference finished but no pred_*.tsv found under {out_dir}."
        )
    if verbose:
        found = discover_class_files(out_dir)
        tax = identify_taxonomy(found)
        print(f"  Hover-Next output ready: {out_dir}")
        print(f"  {len(found)} class file(s) [{tax}]: {', '.join(sorted(found))}")
        if tax == "unknown":
            print(
                "  NOTE: these class names match no taxonomy this package knows "
                "(lizard / pannuke). That is fine -- discovery handles it -- but "
                "downstream code keyed on class names will need updating."
            )
    return out_dir


# --------------------------------------------------------------------------- #
# dispatch
# --------------------------------------------------------------------------- #
def get_hovernext_dir(config: HoverNextConfig, verbose: bool = True) -> Path:
    """Return a usable Hover-Next output directory for ``config``.

    Dispatches to :func:`run_inference` (run mode) or :func:`resolve_output_dir`
    (adopt mode). This is the single function the pipeline calls; downstream
    code only ever sees a directory of ``pred_*.tsv`` files.
    """
    if config.mode == "run":
        return run_inference(config, verbose=verbose)
    if config.output_dir is None:
        raise ValueError(
            "HoverNextConfig has neither (repo_dir + input_slide) for inference "
            "nor output_dir to adopt an existing segmentation."
        )
    return resolve_output_dir(config.output_dir, config.class_files)
