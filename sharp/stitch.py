"""Stitch CosMx FOVs into a zarr by wrapping napari-cosmx's ``stitch-images``.

``stitch-images`` is a console script installed by the ``napari_CosMx`` wheel.
It typically lives in a *different* conda environment (``napari_cosmx``) than
the one running this package (``hovernext``), because napari and antspyx have
conflicting dependency stacks. This module shells out to that other
environment's executable, so you never have to leave your analysis env.

CLI reference (napari-cosmx 0.4.17.x / 0.5.x)::

    stitch-images -i INPUTDIR --imagesdir IMAGESDIR -o OUTPUTDIR -f OFFSETSDIR
                  [-l] [-u UMPERPX] [-z ZSLICE] [--dotzarr]

    -i / --inputdir    Path to CellLabels and morphology images (CellStatsDir).
    --imagesdir        Morphology images, if different from inputdir.
    -o / --outputdir   Where to create the zarr output.
    -f / --offsetsdir  Directory with a ``*FOV_Locations.csv`` (or legacy
                       ``latest.fovs.csv``) -- i.e. RunSummary.
    -l / --labels      Only stitch labels.
    -u / --umperpx     Override image scale (microns per pixel).
    -z / --zslice      Z slice to stitch.

Typical single-sample call mirrors what you ran by hand::

    stitch-images -i .../CellStatsDir -f .../RunSummary -o stitched/sampleA
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


# Channel-name reference for the stitched zarr (informational; the registration
# package reads the DNA channel for alignment).
STITCH_CHANNELS = {
    "PanCK": "Channel-B",
    "CD3": "Channel-G",
    "Membrane": "Channel-Y",
    "CD45": "Channel-R",
    "DNA": "Channel-U",
}


@dataclass
class StitchConfig:
    """Inputs for one ``stitch-images`` run.

    Parameters
    ----------
    cellstats_dir:
        ``CellStatsDir`` -- contains CellLabels and morphology TIFFs (``-i``).
    runsummary_dir:
        ``RunSummary`` -- contains the ``*FOV_Locations.csv`` offsets (``-f``).
    output_zarr:
        Destination zarr directory (``-o``). Created if absent.
    images_dir:
        Optional separate morphology-images dir (``--imagesdir``), if your
        morphology TIFFs are not inside ``cellstats_dir``.
    um_per_px:
        Optional scale override (``-u``). Set this to your CosMx pixel size
        (e.g. ``0.1203``) so the stitched zarr's scale matches what the
        registration pipeline assumes. ``None`` leaves the stitcher default.
    labels_only:
        Pass ``-l`` to stitch only the labels image.
    zslice:
        Optional Z slice (``-z``).
    dotzarr:
        Pass ``--dotzarr`` (writes a ``.zarr``-suffixed store; only set if your
        downstream tooling expects it).
    stitch_executable:
        Path to the ``stitch-images`` console script. Defaults to whatever is
        on PATH, but you will usually point this at the napari env, e.g.
        ``C:/Users/<you>/AppData/Local/miniconda3/envs/napari_cosmx/Scripts/stitch-images.exe``.
    extra_args:
        Raw extra CLI args appended verbatim.
    force_restitch:
        Re-run even if ``output_zarr`` already looks complete.
    """

    cellstats_dir: Path
    runsummary_dir: Path
    output_zarr: Path
    images_dir: Optional[Path] = None
    um_per_px: Optional[float] = None
    labels_only: bool = False
    zslice: Optional[int] = None
    dotzarr: bool = False
    stitch_executable: str = "stitch-images"
    extra_args: List[str] = field(default_factory=list)
    force_restitch: bool = False

    def __post_init__(self) -> None:
        for attr in ("cellstats_dir", "runsummary_dir", "output_zarr", "images_dir"):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val))


def output_is_complete(output_zarr: Path) -> bool:
    """Heuristic check that a stitched zarr exists and is non-empty.

    The napari-cosmx stitcher writes a zarr group (pyramid levels + a labels
    subgroup). We treat a directory that exists and contains at least one entry
    as complete; set ``force_restitch=True`` to override.
    """
    output_zarr = Path(output_zarr)
    if not output_zarr.is_dir():
        return False
    # A genuine napari-cosmx stitch writes morphology channels + labels, by
    # convention under an `images/` subgroup, alongside zarr metadata. Require
    # real evidence of that rather than "folder is merely non-empty" -- the
    # latter false-positives on any pre-existing folder and silently skips
    # stitching.
    dna, labels = stitched_subpaths(output_zarr)
    if dna.is_dir() and labels.is_dir():
        return True
    # Fallback: accept a top-level zarr group marker only if an images/ group
    # is also present (avoids matching unrelated folders).
    images_dir = output_zarr / "images"
    has_group_marker = (output_zarr / ".zgroup").exists() or (output_zarr / "zarr.json").exists()
    return images_dir.is_dir() and has_group_marker


def find_stitch_executable(extra_roots: Optional[List[Path]] = None) -> Optional[str]:
    """Locate ``stitch-images`` across conda environments.

    It is installed by the ``napari_CosMx`` wheel, which normally lives in a
    different environment from the one running this package -- napari and
    antspyx have conflicting dependency stacks -- so it is usually absent from
    the current PATH. Searches, in order:

    1. the current PATH,
    2. sibling envs of the running interpreter (``<...>/envs/*/Scripts``),
    3. the usual Windows and POSIX conda install locations,
    4. anything in ``extra_roots``.

    Returns the first hit, or ``None``. Never raises -- callers decide whether
    a miss is fatal, since a batch that adopts pre-stitched zarrs does not need
    this at all.
    """
    on_path = shutil.which("stitch-images")
    if on_path:
        return on_path

    names = ("stitch-images.exe", "stitch-images")
    bindirs = ("Scripts", "bin")

    roots: List[Path] = []
    # Envs sitting next to the current interpreter's env.
    here = Path(sys.executable).resolve()
    for parent in here.parents:
        if parent.name == "envs":
            roots.append(parent)
            break
    home = Path.home()
    roots += [
        home / "miniconda3" / "envs", home / "anaconda3" / "envs",
        home / "AppData" / "Local" / "miniconda3" / "envs",
        home / "AppData" / "Local" / "anaconda3" / "envs",
        home / "mambaforge" / "envs", home / "miniforge3" / "envs",
        Path("C:/ProgramData/miniconda3/envs"), Path("C:/ProgramData/anaconda3/envs"),
        Path("/opt/conda/envs"),
    ]
    roots += [Path(p) for p in (extra_roots or [])]

    for root in roots:
        try:
            if not root.is_dir():
                continue
            for env in sorted(root.iterdir()):
                for bindir in bindirs:
                    for name in names:
                        cand = env / bindir / name
                        if cand.is_file():
                            return str(cand)
        except OSError:
            continue
    return None


def resolve_executable(stitch_executable: Optional[str]) -> str:
    """Validate the stitch-images executable, with a helpful error if missing.

    ``None`` (or the bare name) triggers :func:`find_stitch_executable`.
    """
    if stitch_executable:
        # Direct path that exists -> use as-is.
        p = Path(stitch_executable)
        if p.exists():
            return str(p)
        # Otherwise rely on PATH lookup.
        found = shutil.which(stitch_executable)
        if found:
            return found

    discovered = find_stitch_executable()
    if discovered:
        return discovered

    raise FileNotFoundError(
        f"Could not find {stitch_executable or 'stitch-images'!r}, and no "
        "stitch-images was found in any conda env.\n"
        "It is installed by the napari_CosMx wheel and usually lives in the "
        "napari env, not this one. Find it with:\n"
        "    conda activate <your napari env>\n"
        "    where.exe stitch-images\n"
        "then pass the full path as stitch_executable, e.g.\n"
        r"    r'C:\Users\<you>\AppData\Local\miniconda3\envs\napari_cosmx\Scripts\stitch-images.exe'"
        "\nIf your zarrs are already stitched, pass stitch=None / omit the "
        "stitch config instead and point cosmx_zarr_dna at them."
    )


def build_command(config: StitchConfig) -> List[str]:
    """Construct the ``stitch-images`` argument vector for ``config``."""
    if not config.cellstats_dir.exists():
        raise FileNotFoundError(f"cellstats_dir not found: {config.cellstats_dir}")
    if not config.runsummary_dir.exists():
        raise FileNotFoundError(f"runsummary_dir not found: {config.runsummary_dir}")

    exe = resolve_executable(config.stitch_executable)
    cmd = [
        exe,
        "-i", str(config.cellstats_dir),
        "-f", str(config.runsummary_dir),
        "-o", str(config.output_zarr),
    ]
    if config.images_dir is not None:
        cmd += ["--imagesdir", str(config.images_dir)]
    if config.um_per_px is not None:
        cmd += ["-u", str(config.um_per_px)]
    if config.labels_only:
        cmd += ["-l"]
    if config.zslice is not None:
        cmd += ["-z", str(config.zslice)]
    if config.dotzarr:
        cmd += ["--dotzarr"]
    cmd += config.extra_args
    return cmd


def stitched_subpaths(
    output_zarr: Path,
    dna_channel: str = "DNA",
    labels_name: str = "labels",
    images_subdir: str = "images",
) -> tuple:
    """Derive the (dna_zarr, labels_zarr) subpaths inside a stitched output.

    The napari-cosmx stitcher lays out morphology channels and labels as
    separate arrays under ``<output_zarr>/<images_subdir>/``. This returns the
    two paths the registration pipeline needs:
    ``(<root>/images/DNA, <root>/images/labels)`` by default.

    These are conventional defaults matching the established layout; if your
    stitcher version differs, inspect ``output_zarr`` and pass the right names.
    """
    root = Path(output_zarr) / images_subdir
    return root / dna_channel, root / labels_name


def stitch_cosmx(config: StitchConfig, verbose: bool = True) -> Path:
    """Run ``stitch-images`` and return the path to the stitched zarr.

    Skips the run if ``output_zarr`` already looks complete and
    ``force_restitch`` is False.
    """
    if not config.force_restitch and output_is_complete(config.output_zarr):
        if verbose:
            print(f"  Reusing existing stitched zarr: {config.output_zarr}")
        return config.output_zarr

    config.output_zarr.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_command(config)
    if verbose:
        print("  Running stitch-images:\n    " + " ".join(cmd))

    # Always capture, so a failure can report the stitcher's actual error even
    # in verbose mode. Echo captured streams to the console when verbose.
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if verbose:
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)
    if proc.returncode != 0:
        msg = proc.stderr or proc.stdout or "(no captured output)"
        raise RuntimeError(
            f"stitch-images failed (exit {proc.returncode}):\n{msg}"
        )

    if not output_is_complete(config.output_zarr):
        raise FileNotFoundError(
            f"stitch-images finished but no zarr content found at {config.output_zarr}."
        )
    if verbose:
        print(f"  Stitched zarr ready: {config.output_zarr}")
    return config.output_zarr
