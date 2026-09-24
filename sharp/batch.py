"""Batch driver: run the full pipeline across many samples from a manifest.

The manifest is a CSV with (at least) these columns::

    experiment, original_cosmx_ID, HE_ID, sample_ID

* ``sample_ID``    -> subfolder name under ``<root>/CosMx/<sample_ID>/`` that
                      holds ``CellStatsDir`` and ``RunSummary``.
* ``HE_ID``        -> H&E filename under ``<root>/ndpi/<HE_ID>``.
* ``experiment`` / ``original_cosmx_ID`` are carried through for reference.

For each row this driver builds a :class:`RegistrationConfig` that stitches the
CosMx FOVs, (optionally) runs Hover-Next, registers H&E to DNA, and matches
nuclei to CosMx cells -- writing everything under
``<root>/<outputs_subdir>/<sample_ID>/``.

Each sample runs inside a try/except so one failure doesn't abort the batch; a
summary of successes/failures is returned and written to disk.
"""

from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from .config import PixelSizes, RegistrationConfig
from .hovernext import (
    HoverNextConfig,
    check_environment,
    find_hovernext_output,
    get_hovernext_dir,
)
from .pipeline import run_pipeline
from .stitch import StitchConfig, resolve_executable as resolve_stitch_executable


@dataclass
class BatchPaths:
    """Resolved input/output paths for one sample."""

    sample_id: str
    he_id: str
    experiment: str
    original_cosmx_id: str
    cellstats_dir: Path
    runsummary_dir: Path
    he_path: Path
    out_dir: Path
    stitched_zarr: Path
    hovernext_dir: Optional[Path] = None
    meta_path: Optional[Path] = None
    # The per-sample ST folder, and the level inside it where CellStatsDir /
    # RunSummary were actually found (they may be several levels down in an
    # AtoMx SIP export). Kept for error messages and provenance.
    st_sample_dir: Optional[Path] = None
    st_run_dir: Optional[Path] = None


@dataclass
class BatchResult:
    """Outcome for one sample."""

    sample_id: str
    status: str                    # "ok", "skipped", or "failed"
    message: str = ""
    n_matched: Optional[int] = None
    out_dir: Optional[str] = None


def read_manifest(manifest_path: Path) -> pd.DataFrame:
    """Read the manifest CSV and validate the required columns are present."""
    df = pd.read_csv(manifest_path)
    required = {"experiment", "original_cosmx_ID", "HE_ID", "sample_ID"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Manifest is missing required column(s): {sorted(missing)}. "
            f"Found columns: {list(df.columns)}"
        )
    return df


def _normalize_sample_token(s: str) -> str:
    """Normalize a sample identifier for tolerant matching.

    Strips separators (``. - _`` and whitespace), lowercases, and removes
    leading zeros within each numeric run so that e.g. ``ABC12.345``,
    ``ABC12-00345`` and ``ABC12_345`` all compare equal. Letter/number group
    boundaries are preserved.
    """
    import re

    s = str(s)
    # split into alphabetic and numeric runs, drop separators
    parts = re.findall(r"[A-Za-z]+|\d+", s)
    out = []
    for p in parts:
        if p.isdigit():
            out.append(str(int(p)))  # drops leading zeros
        else:
            out.append(p.lower())
    return "".join(out)


def subset_shared_metadata(
    meta_csv: Path,
    sample_values: List[str],
    out_csv: Path,
    sample_col: str = "sample",
) -> Optional[Path]:
    """Write a per-sample slice of one shared metadata CSV.

    ``sample_values`` are the value(s) belonging to this physical slide (a slide
    may carry two samples). Matching is *separator-insensitive*: tokens are
    normalized by removing ``. - _`` and whitespace and lowercasing, so
    ``XYZ12.34567`` in the metadata matches ``XYZ1234567`` from the manifest.
    A metadata row matches if its (normalized) sample value equals, or contains,
    any of the (normalized) wanted tokens, or vice versa. Returns the path, or
    None if no rows matched.
    """
    meta_csv = Path(meta_csv)
    df = pd.read_csv(meta_csv)
    if sample_col not in df.columns:
        raise ValueError(
            f"Metadata CSV has no '{sample_col}' column. Columns: {list(df.columns)}"
        )
    wanted = [_normalize_sample_token(s) for s in sample_values if str(s).strip()]
    wanted = [w for w in wanted if w]
    if not wanted:
        return None

    norm_col = df[sample_col].astype(str).map(_normalize_sample_token)

    def matches(val: str) -> bool:
        for w in wanted:
            if val == w:
                return True
            # containment only for reasonably distinctive tokens, to avoid a
            # short id spuriously matching unrelated combined sample strings
            if len(w) >= 5 and len(val) >= 5 and (w in val or val in w):
                return True
        return False

    sub = df[norm_col.map(matches)]
    if len(sub) == 0:
        return None
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
    return out_csv


def resolve_sample_paths(
    row: pd.Series,
    root: Path,
    outputs_subdir: str = "registration_out",
    cosmx_subdir: str = "CosMx",
    ndpi_subdir: str = "ndpi",
    hovernext_root: Optional[Path] = None,
    meta_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    discover_run_dir: bool = True,
    max_search_depth: int = 5,
    verbose: bool = False,
) -> BatchPaths:
    """Build all input/output paths for one manifest row.

    ``CellStatsDir`` / ``RunSummary`` are located by :func:`find_atomx_run_dir`
    rather than assumed to sit directly under the sample folder, because AtoMx
    SIP exports bury them under ``RawFiles/<slot>/<timestamp>/`` with per-sample
    middle segments. A manifest column ``st_run_dir`` overrides the search
    (absolute, or relative to the sample folder); ``discover_run_dir=False``
    restores the old assume-it's-directly-under behavior.

    ``output_root`` overrides ``root/outputs_subdir`` as the destination, for
    when results belong somewhere other than beside the raw data.

    ``hovernext_root``, if given, is searched for this sample's predictions:
    not just ``<hovernext_root>/<sample_id>``, but any directory beneath it
    containing ``pred_*.tsv`` -- with ``checkpoint_subdir=True`` they sit at
    ``<sample_id>/<checkpoint>/<he_stem>/``. A ``hovernext_dir`` manifest
    column overrides the search. ``meta_root`` is checked for
    ``<meta_root>/<sample_id>.csv``. Missing ones are left as None so the
    pipeline skips those stages.
    """
    root = Path(root)
    sample_id = str(row["sample_ID"])
    he_id = str(row["HE_ID"])

    sample_cosmx = root / cosmx_subdir / sample_id
    out_base = Path(output_root) if output_root is not None else root / outputs_subdir
    out_dir = out_base / sample_id

    # Where CellStatsDir / RunSummary actually live.
    override = row.get("st_run_dir", None)
    if override is not None and str(override).strip() != "" and not pd.isna(override):
        cand = Path(str(override).strip())
        run_dir = cand if cand.is_absolute() else sample_cosmx / cand
    elif discover_run_dir:
        run_dir, all_found = find_atomx_run_dir(sample_cosmx, max_depth=max_search_depth)
        if run_dir is None:
            run_dir = sample_cosmx          # keep the old path for the error message
        elif len(all_found) > 1:
            print(
                f"  WARNING [{sample_id}]: {len(all_found)} run folders contain "
                f"{STATS_DIRNAME} + {SUMMARY_DIRNAME}; using the most recent.\n"
                + "\n".join(f"      {'->' if p == run_dir else '  '} {p}"
                            for p in all_found)
                + f"\n      Set an `st_run_dir` column in the manifest to pin one."
            )
        elif verbose:
            rel = run_dir.relative_to(sample_cosmx) if run_dir != sample_cosmx else "."
            print(f"  [{sample_id}] run dir: {rel}")
    else:
        run_dir = sample_cosmx

    paths = BatchPaths(
        sample_id=sample_id,
        he_id=he_id,
        experiment=str(row.get("experiment", "")),
        original_cosmx_id=str(row.get("original_cosmx_ID", "")),
        cellstats_dir=run_dir / STATS_DIRNAME,
        runsummary_dir=run_dir / SUMMARY_DIRNAME,
        he_path=root / ndpi_subdir / he_id,
        out_dir=out_dir,
        stitched_zarr=out_dir / "stitched",
        st_sample_dir=sample_cosmx,
        st_run_dir=run_dir,
    )

    # An explicit `hovernext_dir` manifest column always wins.
    hn_override = row.get("hovernext_dir", None)
    if hn_override is not None and str(hn_override).strip() != "" and not pd.isna(hn_override):
        paths.hovernext_dir = Path(str(hn_override).strip())
    elif hovernext_root is not None:
        hn = Path(hovernext_root) / sample_id
        found, all_found = find_hovernext_output(hn)
        if found is not None and len(all_found) > 1:
            print(
                f"  WARNING [{sample_id}]: {len(all_found)} Hover-Next outputs "
                f"under {hn}; using the last.\n"
                + "\n".join(f"      {'->' if p == found else '  '} {p}"
                             for p in all_found)
                + "\n      Add a `hovernext_dir` manifest column to pin one."
            )
        elif found is not None and verbose and found != hn:
            print(f"  [{sample_id}] hovernext: {found.relative_to(hn)}")
        paths.hovernext_dir = found
    if meta_root is not None:
        m = Path(meta_root) / f"{sample_id}.csv"
        paths.meta_path = m if m.exists() else None

    return paths


STATS_DIRNAME = "CellStatsDir"
SUMMARY_DIRNAME = "RunSummary"


def find_atomx_run_dir(
    sample_dir: Path,
    max_depth: int = 5,
) -> tuple:
    """Locate the directory holding both ``CellStatsDir`` and ``RunSummary``.

    AtoMx SIP exports nest these under a per-run path like::

        <sample>/RawFiles/<slot_name>/<YYYYMMDD_HHMMSS>/

    where the middle segments differ per sample, so they cannot be composed
    from the manifest. This walks down from ``sample_dir`` (breadth-first,
    depth-bounded because ``root`` is typically a network share) and returns
    the first level at which both appear together.

    Both must be found in the *same* directory. Searching for them
    independently would happily pair a ``CellStatsDir`` from one run with a
    ``RunSummary`` from another, which produces a stitch that looks fine and is
    silently misaligned.

    Returns ``(chosen_dir_or_None, all_candidates)``. When an export contains
    several runs, candidates are sorted so the last is the most recent --
    AtoMx's timestamp folder names sort chronologically -- and callers should
    surface the ambiguity rather than hide it.
    """
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        return None, []

    def _has_both(d: Path) -> bool:
        return (d / STATS_DIRNAME).is_dir() and (d / SUMMARY_DIRNAME).is_dir()

    candidates: List[Path] = []
    frontier = [(sample_dir, 0)]
    while frontier:
        current, depth = frontier.pop(0)
        if _has_both(current):
            candidates.append(current)      # don't descend into a match
            continue
        if depth >= max_depth:
            continue
        try:
            children = sorted(c for c in current.iterdir() if c.is_dir())
        except OSError:                     # permissions, dead symlink, share hiccup
            continue
        for child in children:
            if child.name in (STATS_DIRNAME, SUMMARY_DIRNAME):
                continue
            frontier.append((child, depth + 1))

    if not candidates:
        return None, []
    candidates = sorted(candidates, key=lambda p: tuple(p.parts))
    return candidates[-1], candidates


def validate_sample(paths: BatchPaths) -> List[str]:
    """Return a list of problems for a sample (empty list == OK to run)."""
    problems = []
    if not paths.cellstats_dir.exists():
        problems.append(
            f"missing {STATS_DIRNAME} (searched under {paths.st_sample_dir or '?'}): "
            f"{paths.cellstats_dir}"
        )
    if not paths.runsummary_dir.exists():
        problems.append(
            f"missing {SUMMARY_DIRNAME} (searched under {paths.st_sample_dir or '?'}): "
            f"{paths.runsummary_dir}"
        )
    if not paths.he_path.exists():
        problems.append(f"missing H&E file: {paths.he_path}")
    return problems


def _parse_fov_list(spec) -> List[int]:
    """Parse a FOV spec into a sorted list of ints.

    Accepts comma- or semicolon-separated tokens, where each token is either a
    single number ("12") or an inclusive range ("45-78"). Whitespace is ignored.
    Examples: "3,4,12" -> [3,4,12]; "45-78" -> [45,...,78];
    "3,5,45-78,90" -> [3,5,45,...,78,90].
    """
    out: set = set()
    for tok in str(spec).replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
            if lo > hi:
                lo, hi = hi, lo
            out.update(range(lo, hi + 1))
        else:
            out.add(int(tok))
    return sorted(out)


def build_config(
    paths: BatchPaths,
    slide_id: int,
    *,
    stitch_executable: str,
    um_per_px: float = 0.1203,
    hovernext: Optional[HoverNextConfig] = None,
    cosmx_mpp: float = 0.1203,
    he_full_mpp: float,
    he_pyramid_downsample: int = 4,
    work_mpp: float = 1.0,
    he_rot90_k: int = 1,
    he_fliplr: bool = True,
    sample_token: Optional[str] = None,
    slide_tissue_name: Optional[str] = None,
    use_tissue_mask: bool = False,
    affine_only: bool = False,
    drop_fovs: Optional[List[int]] = None,
    he_crop: Optional[tuple] = None,
    initial_align: str = "com",
) -> RegistrationConfig:
    """Assemble the RegistrationConfig for one sample (stitch + register [+ HN])."""
    config = RegistrationConfig(
        pixels=PixelSizes(
            cosmx_mpp=cosmx_mpp, he_full_mpp=he_full_mpp,
            he_pyramid_downsample=he_pyramid_downsample, work_mpp=work_mpp,
        ),
        he_pyramid=paths.he_path,
        meta_path=paths.meta_path,
        hovernext_dir=paths.hovernext_dir,
        hovernext=hovernext,
        out_dir=paths.out_dir,
        slide_id=slide_id,
        he_rot90_k=he_rot90_k,
        he_fliplr=he_fliplr,
        sample_token=sample_token,
        slide_tissue_name=slide_tissue_name,
        use_tissue_mask=use_tissue_mask,
        affine_only=affine_only,
        drop_fovs=drop_fovs,
        he_crop=he_crop,
        initial_align=initial_align,
        stitch=StitchConfig(
            cellstats_dir=paths.cellstats_dir,
            runsummary_dir=paths.runsummary_dir,
            output_zarr=paths.stitched_zarr,
            um_per_px=um_per_px,
            stitch_executable=stitch_executable,
        ),
    )
    return config


def build_sample_hovernext_config(
    template: HoverNextConfig,
    paths: BatchPaths,
    hovernext_output_root: Optional[Path] = None,
) -> HoverNextConfig:
    """Specialize a Hover-Next template to one sample.

    Everything except ``input_slide`` and ``output_root`` is inherited, so
    tuning ``pp_workers`` or adding ``extra_args`` on the template actually
    reaches the batch -- an earlier version copied only a handful of fields and
    silently dropped the rest.

    ``hovernext_output_root`` redirects inference output away from
    ``<out_dir>/hovernext``. Worth using whenever ``root`` is a network share:
    Hover-Next writes large intermediate zarrs, and doing that over SMB is the
    difference between minutes and hours per slide.

    Note the resulting directory is named after the *H&E file* stem, not
    ``sample_ID`` -- that is Hover-Next's own convention and the pipeline
    resolves it automatically. It only matters if you later adopt these
    directories via ``hovernext_root``, which looks them up by ``sample_ID``.
    """
    root = Path(hovernext_output_root) / paths.sample_id \
        if hovernext_output_root is not None else paths.out_dir / "hovernext"

    return HoverNextConfig(
        repo_dir=template.repo_dir,
        input_slide=paths.he_path,
        output_root=root,
        checkpoint=template.checkpoint,
        tta=template.tta,
        inf_workers=template.inf_workers,
        pp_tiling=template.pp_tiling,
        pp_workers=template.pp_workers,
        python_executable=template.python_executable,
        extra_args=list(template.extra_args),
        patch_ndpi=template.patch_ndpi,
        force_rerun=template.force_rerun,
        class_files=(dict(template.class_files) if template.class_files else None),
        checkpoint_subdir=template.checkpoint_subdir,
    )


def run_hovernext_pass(
    df: pd.DataFrame,
    root: Path,
    template: HoverNextConfig,
    *,
    outputs_subdir: str = "registration_out",
    cosmx_subdir: str = "CosMx",
    ndpi_subdir: str = "ndpi",
    hovernext_output_root: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, str]:
    """Run Hover-Next for every sample up front, before any registration.

    Ordering matters on a multi-slide batch. Interleaved, a GPU or environment
    failure on sample 4 arrives only after three stitches and three SyN
    registrations have already been paid for. Front-loading inference means the
    expensive-and-fragile stage either clears for the whole batch or fails in
    the first few minutes.

    Results are left on disk, so the main pass finds them complete and skips
    re-running. Returns ``{sample_id: "ok" | "failed: ..."}``.
    """
    outcomes: Dict[str, str] = {}
    rows = list(df.iterrows())
    for i, (_, row) in enumerate(rows, start=1):
        sample_id = str(row["sample_ID"])
        if sample_id in outcomes:
            continue
        paths = resolve_sample_paths(
            row, root, outputs_subdir=outputs_subdir,
            cosmx_subdir=cosmx_subdir, ndpi_subdir=ndpi_subdir,
            discover_run_dir=False,     # HN only needs the H&E, skip the walk
        )
        if verbose:
            print(f"\n[HN {i}/{len(rows)}] {sample_id}\n  slide: {paths.he_path}")
        if not paths.he_path.exists():
            outcomes[sample_id] = f"failed: missing H&E {paths.he_path}"
            print(f"  SKIP: {outcomes[sample_id]}")
            continue
        hn_cfg = build_sample_hovernext_config(template, paths, hovernext_output_root)
        try:
            out = get_hovernext_dir(hn_cfg, verbose=verbose)
            outcomes[sample_id] = "ok"
            if verbose:
                print(f"  -> {out}")
        except Exception as e:
            outcomes[sample_id] = f"failed: {e}"
            print(f"  FAILED: {e}")
    if verbose:
        ok = sum(1 for v in outcomes.values() if v == "ok")
        print(f"\nHover-Next pass: {ok}/{len(outcomes)} succeeded")
    return outcomes


def run_batch(
    manifest_path: Path,
    root: Path,
    *,
    stitch_executable: Optional[str] = None,
    outputs_subdir: str = "registration_out",
    output_root: Optional[Path] = None,
    cosmx_subdir: str = "CosMx",
    ndpi_subdir: str = "ndpi",
    hovernext_template: Optional[HoverNextConfig] = None,
    hovernext_root: Optional[Path] = None,
    hovernext_output_root: Optional[Path] = None,
    hovernext_first: bool = False,
    check_hovernext_env: bool = True,
    discover_run_dir: bool = True,
    max_search_depth: int = 5,
    meta_root: Optional[Path] = None,
    meta_csv: Optional[Path] = None,
    meta_sample_col: str = "sample",
    meta_sample_split: str = "_",
    um_per_px: float = 0.1203,
    cosmx_mpp: float = 0.1203,
    he_full_mpp: Optional[float] = None,
    he_pyramid_downsample: int = 4,
    work_mpp: float = 1.0,
    he_rot90_k: int = 1,
    he_fliplr: bool = True,
    use_tissue_mask: bool = False,
    affine_only: bool = False,
    initial_align: str = "com",
    save_overlays: bool = False,
    overlay_stages: Optional[List[str]] = None,
    save_canvases: bool = True,
    canvases_only: bool = False,
    show_plots: bool = False,
    verbose: bool = True,
    only_samples: Optional[List[str]] = None,
    dry_run: bool = False,
) -> List[BatchResult]:
    """Run the full pipeline for every sample in the manifest.

    Parameters
    ----------
    manifest_path, root:
        The manifest CSV and the root containing the per-sample ST folders and
        the H&E folder.
    cosmx_subdir, ndpi_subdir:
        Where under ``root`` those two live. Defaults suit the
        layout (``CosMx/<sample_ID>/``, ``ndpi/<HE_ID>``); for a flat export
        where sample folders sit directly under ``root`` alongside an
        ``HE_Images/`` folder, pass ``cosmx_subdir="."`` and
        ``ndpi_subdir="HE_Images"``.
    stitch_executable:
        Full path to ``stitch-images.exe`` in the napari env. Leave ``None`` to
        search PATH and the usual conda env locations
        (:func:`sharp.stitch.find_stitch_executable`). Resolved once before
        the batch starts, so a bad path fails immediately.
    he_full_mpp:
        Full-resolution H&E pixel size (um/px) for every sample. There is no
        default: it is required unless the manifest has a ``he_full_mpp``
        column filled for every H&E, and a filled cell overrides it for that
        H&E -- necessary whenever one manifest spans scanners. Missing values
        fail before any sample runs. Each sample's file is checked against the
        effective value and a mismatch (or a file that declares nothing) is
        reported.
    output_root:
        Where results go. Defaults to ``root/outputs_subdir``; set it when
        results belong somewhere other than beside the raw data (e.g. raw data
        on a shared lab drive, outputs in your own project folder).
    discover_run_dir, max_search_depth:
        AtoMx SIP exports nest ``CellStatsDir`` / ``RunSummary`` under
        ``RawFiles/<slot>/<timestamp>/``, so they are located by searching down
        from each sample folder rather than assumed to sit directly inside it.
        Add an ``st_run_dir`` manifest column to pin a specific run per sample;
        set ``discover_run_dir=False`` for the old flat assumption.
    hovernext_template:
        If given, a HoverNextConfig whose settings are reused for every sample;
        per-sample ``input_slide`` and ``output_root`` are filled in
        automatically (so inference runs). If None, Hover-Next is only run when
        a per-sample ``hovernext_root`` dir already exists (adopt mode),
        otherwise it is skipped.
    hovernext_output_root:
        Where inference writes, instead of ``<out_dir>/hovernext``. Point this
        at a local disk when ``root`` is a network share -- Hover-Next's
        intermediate zarr traffic over SMB dominates runtime otherwise.
    hovernext_first:
        Run inference for every sample before starting any registration. On a
        multi-slide batch this front-loads the fragile, GPU-bound stage so a
        failure costs minutes rather than arriving after several completed
        registrations. Results are reused by the main pass.
    check_hovernext_env:
        Verify the Hover-Next repo imports in its configured Python before
        starting. Catches a broken inference environment (the classic being
        zarr 3, which moved ``zarr.ZipStore``) in seconds instead of after the
        first sample's registration.
    only_samples:
        Optional list of sample_IDs to restrict the run to.
    dry_run:
        If True, validate and print the plan for each sample but run nothing.

    Returns
    -------
    A list of :class:`BatchResult`, also written to
    ``<output_root>/batch_summary.json``.
    """
    root = Path(root)
    df = read_manifest(manifest_path)
    if only_samples is not None:
        df = df[df["sample_ID"].astype(str).isin([str(s) for s in only_samples])]

    # The H&E pixel size has no default (see PixelSizes). Fail before any work
    # if an H&E would have none: neither `he_full_mpp=` nor a filled
    # `he_full_mpp` manifest cell. Mirrors the per-group lookup further down.
    if he_full_mpp is None:
        def _blank(v) -> bool:
            return v is None or str(v).strip() in ("", "nan", "NaN", "None")

        if "sample" in df.columns:
            firsts = [(str(k), g.iloc[0]) for k, g in df.groupby("HE_ID", sort=False)]
        else:
            firsts = [(str(r["HE_ID"]), r) for _, r in df.iterrows()]
        lacking = [k for k, r in firsts if _blank(r.get("he_full_mpp", None))]
        if lacking:
            shown = ", ".join(lacking[:10]) + (" ..." if len(lacking) > 10 else "")
            raise ValueError(
                f"No H&E pixel size for {len(lacking)} H&E file(s): {shown}. "
                "Pass he_full_mpp=... (the full-resolution um/px of the H&E) or "
                "fill a `he_full_mpp` column in the manifest; there is no default."
            )

    out_root = Path(output_root) if output_root is not None else root / outputs_subdir
    out_root.mkdir(parents=True, exist_ok=True)

    # Resolve the stitcher once, up front. It lives in the napari env rather
    # than this one, so a wrong path is common, and finding out after the first
    # sample's Hover-Next pass is an expensive way to learn it.
    #
    # A miss is a warning, not an error: `stitch_cosmx` skips samples whose
    # zarr is already complete, so a re-run over previously-stitched data never
    # invokes the executable and must not be blocked by its absence. If a
    # sample does need stitching, that call raises with the same guidance.
    if not dry_run:
        try:
            stitch_executable = resolve_stitch_executable(stitch_executable)
            if verbose:
                print(f"stitch-images: {stitch_executable}")
        except FileNotFoundError as e:
            print(f"\nWARNING: {e}\n\nContinuing -- samples with an existing "
                  f"stitched zarr will still run; any that need stitching will "
                  f"fail.\n")

    # Fail fast on a broken inference environment. Without this, a bad zarr
    # version surfaces only after the first sample's stitch and SyN
    # registration have already run -- tens of minutes to learn that nothing
    # was ever going to work.
    if hovernext_template is not None and check_hovernext_env and not dry_run:
        ok, msg = check_environment(hovernext_template, verbose=verbose)
        if not ok:
            raise RuntimeError(
                f"Hover-Next environment check failed before starting the "
                f"batch:\n{msg}\n\nPass check_hovernext_env=False to run "
                f"anyway (registration will still work; inference will not)."
            )
        if verbose:
            print(f"Hover-Next environment OK "
                  f"({hovernext_template.checkpoint}, "
                  f"{hovernext_template.python_executable})")

    # Optionally clear the whole GPU stage before any registration starts.
    if hovernext_template is not None and hovernext_first and not dry_run:
        if verbose:
            print(f"\n{'=' * 70}\nHover-Next pass ({len(df)} sample(s)) before "
                  f"registration\n{'=' * 70}")
        run_hovernext_pass(
            df, root, hovernext_template,
            outputs_subdir=outputs_subdir,
            cosmx_subdir=cosmx_subdir, ndpi_subdir=ndpi_subdir,
            hovernext_output_root=hovernext_output_root,
            verbose=verbose,
        )

    has_sample_col = "sample" in df.columns

    # Group manifest rows by H&E file. Each HE_ID is unique to one slide, so a
    # group is "all samples scanned into this one H&E". If a group has >1 sample
    # the H&E covers the whole slide: register once, unmasked, into one
    # slide-level folder, and split per sample at the end (metadata-driven). If a
    # group has exactly one sample, only that sample was scanned: mask the CosMx
    # to its FOVs and use a per-sample folder.
    if has_sample_col:
        groups = list(df.groupby("HE_ID", sort=False))
    else:
        # no sample column -> legacy slide-level behavior, one group per row
        groups = [(str(r["HE_ID"]), df.iloc[[idx]]) for idx, (_, r) in enumerate(df.iterrows())]

    results: List[BatchResult] = []
    total = len(groups)
    for i, (he_id, group) in enumerate(groups, start=1):
        first = group.iloc[0]
        sample_id = str(first["sample_ID"])
        group_samples = (
            [str(s) for s in group["sample"].tolist()] if has_sample_col else []
        )
        multi = len(group) > 1
        # masked single-sample run only when the group names exactly one sample
        mask_sample = group_samples[0] if (has_sample_col and not multi) else None
        label = mask_sample or sample_id

        if verbose:
            mode = "whole-slide (>1 sample)" if multi else (
                f"masked to {mask_sample}" if mask_sample else "whole-slide")
            print(f"\n{'=' * 70}\n[{i}/{total}] {label}  [{mode}]\n{'=' * 70}")

        paths = resolve_sample_paths(
            first, root, outputs_subdir=outputs_subdir,
            cosmx_subdir=cosmx_subdir, ndpi_subdir=ndpi_subdir,
            hovernext_root=hovernext_root, meta_root=meta_root,
            output_root=out_root,
            discover_run_dir=discover_run_dir,
            max_search_depth=max_search_depth, verbose=verbose,
        )
        problems = validate_sample(paths)
        if problems:
            msg = "; ".join(problems)
            if verbose:
                print(f"  SKIP {label}: {msg}")
            results.append(BatchResult(label, "skipped", msg))
            continue

        # output folder: per-sample for a masked single-sample run, otherwise
        # slide-level (shared by the two samples). Stitch always stays
        # slide-level (paths.stitched_zarr was set under the slide folder).
        if mask_sample is not None:
            paths.out_dir = out_root / mask_sample
        else:
            paths.out_dir = out_root / sample_id
        paths.out_dir.mkdir(parents=True, exist_ok=True)

        # metadata subset: to the single sample if masked, else to all of the
        # group's samples (so the per-sample split at the end has both).
        if meta_csv is not None:
            if mask_sample is not None:
                sample_values = [mask_sample]
            elif has_sample_col:
                sample_values = group_samples
            else:
                sample_values = sample_id.split(meta_sample_split) if meta_sample_split else [sample_id]
                orig = str(first.get("original_cosmx_ID", "")).strip()
                if orig:
                    sample_values += orig.split(meta_sample_split) if meta_sample_split else [orig]
                sample_values = [s for s in dict.fromkeys(sample_values) if s]
            try:
                sub = subset_shared_metadata(
                    meta_csv, sample_values,
                    out_csv=paths.out_dir / "metadata_subset.csv",
                    sample_col=meta_sample_col,
                )
                paths.meta_path = sub
                if verbose and sub is not None:
                    print(f"  metadata: matched {sample_values} -> {sub}")
                elif verbose:
                    print(f"  metadata: no rows matched {sample_values} in {meta_sample_col} column")
            except Exception as e:
                if verbose:
                    print(f"  metadata subset failed: {e}")

        # Hover-Next inference config (one run per H&E)
        hn_cfg = None
        if hovernext_template is not None:
            hn_cfg = build_sample_hovernext_config(
                hovernext_template, paths, hovernext_output_root
            )

        # orientation override (from the first row of the group)
        row_rot = first.get("he_rot90_k", None)
        row_flip = first.get("he_fliplr", None)
        eff_rot = int(row_rot) if row_rot is not None and str(row_rot).strip() != "" and not pd.isna(row_rot) else he_rot90_k
        if row_flip is not None and str(row_flip).strip() != "" and not pd.isna(row_flip):
            eff_flip = str(row_flip).strip().lower() in ("1", "true", "yes", "t")
        else:
            eff_flip = he_fliplr

        # mask-constrained registration override (per-row manifest column
        # `use_tissue_mask`); falls back to the batch-level default.
        row_tm = first.get("use_tissue_mask", None)
        if row_tm is not None and str(row_tm).strip() != "" and not pd.isna(row_tm):
            eff_tissue_mask = str(row_tm).strip().lower() in ("1", "true", "yes", "t")
        else:
            eff_tissue_mask = use_tissue_mask

        # drop_fovs (missing-tissue fix): manifest column like "3,4,12" or with
        # ranges, e.g. "45-78" or "3,5,45-78,90".
        eff_drop_fovs = None
        row_drop = first.get("drop_fovs", None)
        if row_drop is not None and str(row_drop).strip() != "" and not pd.isna(row_drop):
            eff_drop_fovs = _parse_fov_list(row_drop)

        # he_crop (background-stain fix): manifest column "row0,row1,col0,col1".
        eff_he_crop = None
        row_crop = first.get("he_crop", None)
        if row_crop is not None and str(row_crop).strip() != "" and not pd.isna(row_crop):
            parts = [int(x) for x in str(row_crop).replace(";", ",").split(",")
                     if str(x).strip() != ""]
            if len(parts) == 4:
                eff_he_crop = tuple(parts)

        # Pixel size: per-row override, then the batch default. Two scanners in
        # one manifest almost never share an mpp, and a wrong value mis-scales
        # registration in a way that looks like an orientation problem.
        eff_mpp = he_full_mpp
        row_mpp = first.get("he_full_mpp", None)
        if row_mpp is not None and str(row_mpp).strip() != "" and not pd.isna(row_mpp):
            eff_mpp = float(row_mpp)

        # Cross-check against what the file itself declares. Some exports carry
        # no resolution metadata at all -- Hover-Next then silently assumes its
        # own default, and nothing downstream would otherwise notice.
        if verbose:
            try:
                from .io_images import read_he_pixel_size
                declared = read_he_pixel_size(paths.he_path)
            except Exception:
                declared = None
            if declared is None:
                print(f"  WARNING: {paths.he_path.name} declares no pixel size; "
                      f"using he_full_mpp={eff_mpp}. Verify this against the "
                      f"scanner -- it is not read from the file.")
            elif abs(declared - eff_mpp) / max(declared, 1e-9) > 0.02:
                print(f"  WARNING: {paths.he_path.name} declares mpp="
                      f"{declared:.5f} but he_full_mpp={eff_mpp} is configured "
                      f"({abs(declared - eff_mpp) / declared:.0%} apart). Add a "
                      f"`he_full_mpp` manifest column to set it per sample.")

        row_ia = first.get("initial_align", None)
        eff_initial_align = (str(row_ia).strip() if row_ia is not None and str(row_ia).strip() != "" and not pd.isna(row_ia) else initial_align)

        config = build_config(
            paths, slide_id=i,
            stitch_executable=stitch_executable, um_per_px=um_per_px,
            hovernext=hn_cfg,
            cosmx_mpp=cosmx_mpp, he_full_mpp=eff_mpp,
            he_pyramid_downsample=he_pyramid_downsample, work_mpp=work_mpp,
            he_rot90_k=eff_rot, he_fliplr=eff_flip,
            use_tissue_mask=eff_tissue_mask,
            affine_only=affine_only,
            drop_fovs=eff_drop_fovs,
            he_crop=eff_he_crop,
            initial_align=eff_initial_align,
            sample_token=mask_sample,   # None -> whole-slide, no masking
        )

        if dry_run:
            if verbose:
                print(f"  DRY RUN plan for {label}:")
                print(f"    H&E          : {paths.he_path}")
                print(f"    run dir      : {paths.st_run_dir}")
                print(f"    samples      : {group_samples or [sample_id]}")
                print(f"    mode         : {'MASK to ' + mask_sample if mask_sample else 'WHOLE SLIDE (split at end)'}")
                print(f"    orientation  : rot90_k={eff_rot}, fliplr={eff_flip}")
                print(f"    he_full_mpp  : {eff_mpp}")
                print(f"    tissue mask  : {'ON' if eff_tissue_mask else 'off'}")
                print(f"    drop_fovs    : {eff_drop_fovs if eff_drop_fovs else '(none)'}")
                print(f"    he_crop      : {eff_he_crop if eff_he_crop else '(none)'}")
                print(f"    hovernext    : {'inference' if hn_cfg else paths.hovernext_dir}")
                if hn_cfg is not None:
                    from .hovernext import build_command
                    print(f"      output_dir : {hn_cfg.derived_output_dir()}")
                    try:
                        print("      command    : " + " ".join(build_command(hn_cfg)))
                    except ValueError as e:
                        print(f"      command    : (cannot build: {e})")
                print(f"    metadata     : {paths.meta_path}")
                print(f"    out_dir      : {paths.out_dir}")
            results.append(BatchResult(label, "ok", "dry-run", out_dir=str(paths.out_dir)))
            continue

        try:
            artifacts = run_pipeline(
                config, save_overlays=save_overlays,
                overlay_stages=overlay_stages,
                save_canvases=save_canvases,
                canvases_only=canvases_only,
                show_plots=show_plots, verbose=verbose,
            )
            n = None if artifacts.final is None else len(artifacts.final)
            results.append(
                BatchResult(label, "ok", n_matched=n, out_dir=str(paths.out_dir))
            )
            if verbose:
                print(f"  OK {label}: {n if n is not None else 'no'} nuclei matched"
                      + (f" (split across {len(group_samples)} samples)" if multi else ""))
        except Exception as e:  # isolate failures per H&E group
            tb = traceback.format_exc(limit=4)
            if verbose:
                print(f"  FAILED {label}: {e}")
            results.append(BatchResult(label, "failed", f"{e}\n{tb}"))

    # write summary
    summary_path = out_root / "batch_summary.json"
    with open(summary_path, "w") as f:
        json.dump([r.__dict__ for r in results], f, indent=2)
    if verbose:
        ok = sum(r.status == "ok" for r in results)
        sk = sum(r.status == "skipped" for r in results)
        fl = sum(r.status == "failed" for r in results)
        print(f"\n{'=' * 70}\nBatch done: {ok} ok, {sk} skipped, {fl} failed")
        print(f"Summary written to {summary_path}")
        for r in results:
            if r.status != "ok":
                print(f"  [{r.status}] {r.sample_id}: {r.message.splitlines()[0]}")

    return results
