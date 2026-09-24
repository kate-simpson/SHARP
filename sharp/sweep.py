"""Run one spatial sample against many H&E variants, and compare the results.

The intended use is a robustness sweep: the same tissue, the same ST run, and a
folder of H&E exports that differ by some processing choice (compression, colour
normalization, sharpening, downsampling, ...). Registering each one and putting
the match rates side by side answers "does this preprocessing choice matter?" in
a way a single run cannot.

Design notes:

* **Each variant is isolated.** One variant failing (bad orientation, unreadable
  file, out-of-memory) records the error and moves on rather than killing the
  sweep. Errors land in the results table as rows with ``ok=False``.
* **Results are written incrementally.** The comparison CSV is rewritten after
  every variant, so a crash or an interrupt three hours in still leaves you with
  everything computed so far.
* **Pixel size is read per file.** Variants of the "same" image routinely
  declare slightly different values, and a wrong one rescales every coordinate.
* **Existing outputs are skipped by default**, so re-running the sweep resumes
  rather than repeating work.

The headline column is ``pct_cells_1to1``: the fraction of ST cells that
received exactly one nucleus. That is the number that characterizes a
cell-to-cell matching pipeline, and it is the one worth comparing across
variants -- ``pct_nuclei_matched`` can look excellent while many-to-one
collisions quietly inflate it.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from .config import RegistrationConfig
from .io_images import read_he_pixel_size
from .probe import probe_he_files, probe_report

# Extensions worth treating as whole-slide images when scanning a folder.
HE_SUFFIXES = (".ome.tif", ".ome.tiff", ".tif", ".tiff", ".ndpi", ".svs", ".mrxs")


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def discover_he_variants(
    folder: Path,
    pattern: str = "*",
    recursive: bool = False,
) -> List[Path]:
    """Find H&E files in ``folder``, sorted by name.

    ``pattern`` is a glob applied to the filename (e.g. ``"sample1_*"``).
    Sorting is by name so the sweep order is reproducible run to run.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a directory")
    globber = folder.rglob if recursive else folder.glob
    hits = [
        p for p in globber(pattern)
        if p.is_file() and any(p.name.lower().endswith(s) for s in HE_SUFFIXES)
    ]
    return sorted(set(hits), key=lambda p: p.name)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def match_metrics(
    final: Optional[pd.DataFrame],
    n_cells_total: Optional[int],
    n_nuclei_reachable: Optional[int] = None,
) -> Dict:
    """Summarize one run's matching quality.

    Parameters
    ----------
    final:
        The pipeline's matched dataframe, or ``None`` for a registration-only
        run (all match columns come back as ``None``).
    n_cells_total:
        Every segmented cell in the label raster, matched or not -- the honest
        denominator. ``None`` leaves the cell-side rates unset.
    n_nuclei_reachable:
        Nuclei that could possibly match (those inside the capture footprint),
        which sets the ceiling; defaults to every nucleus in ``final``.
    """
    out = {
        "n_cells_total": n_cells_total,
        "n_nuclei": None,
        "n_nuclei_matched": None,
        "pct_nuclei_matched": None,
        "n_cells_hit": None,
        "pct_cells_hit": None,
        "n_cells_1to1": None,
        "pct_cells_1to1": None,
        "mean_nuclei_per_hit_cell": None,
        # A run can give one nucleus each to at most as many cells as it has
        # nuclei: 264k nuclei in the capture footprint for 388k cells caps the
        # share of cells with exactly one nucleus at 68%, however good the
        # registration. pct_of_ceiling reports pct_cells_1to1 against that cap
        # (the protocol's Table 4 criterion).
        "pct_cells_reachable": None,
        "pct_of_ceiling": None,
        # the protocol's headline, from the run's own footprint (if recorded)
        "pct_nuclei_1to1_in_footprint": None,
    }
    if final is None or len(final) == 0 or "cell_ID" not in final.columns:
        return out

    matched = final.dropna(subset=["cell_ID"])
    per_cell = matched.groupby("cell_ID").size()
    n_1to1 = int((per_cell == 1).sum())

    out.update(
        n_nuclei=int(len(final)),
        n_nuclei_matched=int(len(matched)),
        pct_nuclei_matched=round(100 * len(matched) / max(len(final), 1), 2),
        n_cells_hit=int(per_cell.size),
        n_cells_1to1=n_1to1,
        mean_nuclei_per_hit_cell=(
            round(float(per_cell.mean()), 3) if per_cell.size else None
        ),
    )
    # Cell-side rates need the true cell count. Without it (a resumed run whose
    # manifest predates the count) they stay None rather than use a wrong one.
    if n_cells_total:
        out["pct_cells_hit"] = round(100 * per_cell.size / n_cells_total, 2)
        out["pct_cells_1to1"] = round(100 * n_1to1 / n_cells_total, 2)
        reachable = len(final) if n_nuclei_reachable is None else int(n_nuclei_reachable)
        ceiling = min(100.0, 100.0 * reachable / n_cells_total)
        out["pct_cells_reachable"] = round(ceiling, 2)
        out["pct_of_ceiling"] = (
            round(100.0 * (100 * n_1to1 / n_cells_total) / ceiling, 2)
            if ceiling > 0 else None
        )
    return out


# --------------------------------------------------------------------------- #
# result record
# --------------------------------------------------------------------------- #
@dataclass
class VariantResult:
    """One H&E variant's outcome. ``ok=False`` rows carry the error text."""

    he_name: str
    he_path: str
    out_dir: str
    ok: bool
    status: str            # "done" | "skipped" | "failed"
    he_full_mpp: Optional[float] = None
    seconds: Optional[float] = None
    error: Optional[str] = None
    metrics: Dict = field(default_factory=dict)

    def to_row(self) -> Dict:
        row = {
            "he_name": self.he_name,
            "status": self.status,
            "ok": self.ok,
            "he_full_mpp": self.he_full_mpp,
            "seconds": self.seconds,
        }
        row.update(self.metrics)
        row["error"] = self.error
        row["he_path"] = self.he_path
        row["out_dir"] = self.out_dir
        return row


# --------------------------------------------------------------------------- #
# the sweep
# --------------------------------------------------------------------------- #
def _variant_config(
    base: RegistrationConfig,
    he_path: Path,
    out_dir: Path,
    auto_he_mpp: bool,
    mpp_override: Optional[float] = None,
):
    """Clone ``base`` for one variant. Returns ``(config, mpp_was_declared)``;
    ``config`` is ``None`` when no pixel size is available at all.

    The flag matters: silently falling back to a default pixel size is how a
    variant ends up registered at the wrong scale while still "succeeding".
    """
    # Deep-copy so setting he_full_mpp on one variant can't leak into the next
    # (dataclasses.replace would copy the *reference* to `pixels`), and settle
    # the pixel size BEFORE building the config: a config that names an H&E
    # must carry one, since there is no default.
    pixels = copy.deepcopy(base.pixels)
    mpp_declared = True
    if mpp_override is not None:
        # explicit override wins over anything the file claims
        pixels.he_full_mpp = float(mpp_override)
    elif auto_he_mpp:
        declared = read_he_pixel_size(he_path)
        if declared is not None:
            pixels.he_full_mpp = declared
        else:
            mpp_declared = False
    if pixels.he_full_mpp is None:
        # nothing declared by the file and nothing configured: no usable value
        return None, False
    cfg = dataclasses.replace(
        base,
        he_pyramid=he_path,
        out_dir=out_dir,
        pixels=pixels,
        hovernext=copy.deepcopy(base.hovernext),
    )
    if cfg.hovernext is not None:
        # each variant is a different image, so it needs its own segmentation;
        # point Hover-Next at this file and let it derive its own output dir
        cfg.hovernext.input_slide = he_path
        cfg.hovernext.output_dir = None
    return cfg, mpp_declared


def run_he_sweep(
    base_config: RegistrationConfig,
    he_paths: Sequence[Path],
    out_root: Path,
    *,
    auto_he_mpp: bool = True,
    he_mpp_overrides: Optional[Dict[str, float]] = None,
    preflight: bool = True,
    require_declared_mpp: bool = True,
    skip_existing: bool = True,
    continue_on_error: bool = True,
    results_name: str = "he_sweep_results.csv",
    verbose: bool = True,
    run_pipeline_fn: Optional[Callable] = None,
    **pipeline_kwargs,
) -> pd.DataFrame:
    """Register each H&E in ``he_paths`` against the sample in ``base_config``.

    ``base_config`` supplies everything shared: the platform inputs, the
    orientation, masking options, and (optionally) a ``HoverNextConfig``. Its
    ``he_pyramid`` and ``out_dir`` are overridden per variant.

    Returns a DataFrame with one row per variant, also written to
    ``out_root / results_name`` after every variant.

    Parameters
    ----------
    auto_he_mpp:
        Read each file's declared pixel size and use it. Turn off only if you
        know the declared values are wrong and have set one explicitly.
    preflight:
        Probe every file for readability before running anything. Unreadable
        files are reported and marked failed up front, so a folder of cloud
        placeholders or over-long paths is caught in seconds rather than after
        each one has burned through setup.
    he_mpp_overrides:
        Per-file pixel sizes, keyed by filename, for variants whose metadata is
        missing or wrong. Essential for resampled variants: a file downsampled
        10x has a 10x larger pixel size, and if the export dropped the
        resolution tags, inheriting the original's value silently registers it
        at a tenth of its true scale. An override takes precedence over both
        the file's metadata and the base configuration's value.
    require_declared_mpp:
        Skip variants whose pixel size cannot be read from the file, rather
        than silently registering them at the base configuration's value. A wrong
        pixel size rescales every coordinate and produces a plausible-looking
        but meaningless result, so this defaults to on.
    skip_existing:
        Skip variants whose output directory already holds a matched CSV.
    continue_on_error:
        Record failures and carry on. Set False to raise on the first error.
    run_pipeline_fn:
        Injection point for testing; defaults to the real ``run_pipeline``.
    """
    if run_pipeline_fn is None:
        from .pipeline import run_pipeline as run_pipeline_fn

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    results_path = out_root / results_name

    he_paths = [Path(p) for p in he_paths]
    if not he_paths:
        raise ValueError("No H&E variants given -- nothing to sweep.")

    results: List[VariantResult] = []
    unreadable: Dict[str, str] = {}

    if preflight:
        # Check the Hover-Next environment ONCE, before any registration. A
        # broken inference environment otherwise costs a full registration per
        # variant before it surfaces.
        hn_cfg = getattr(base_config, "hovernext", None)
        if hn_cfg is not None and getattr(hn_cfg, "repo_dir", None):
            from .hovernext import check_environment

            if verbose:
                print("Checking the Hover-Next environment...")
            hn_ok, hn_msg = check_environment(hn_cfg, verbose=verbose)
            if not hn_ok:
                raise RuntimeError(
                    "Hover-Next cannot run in its configured environment, so "
                    "every variant would register and then fail. Aborting "
                    f"before doing any work.\n\n{hn_msg}\n\n"
                    "To sweep registration only in the meantime, set "
                    "base_config.hovernext = None."
                )
            if verbose:
                print("  Hover-Next environment OK")

        if verbose:
            print(f"Pre-flighting {len(he_paths)} variant(s)...")
        probes = probe_he_files(he_paths)
        if verbose:
            print(probe_report(probes))
        for pr in probes:
            if not pr.ok:
                unreadable[pr.path] = pr.diagnosis()
        if unreadable and verbose:
            print(f"\n{len(unreadable)} variant(s) will be skipped as unreadable.")
        if len(unreadable) == len(he_paths):
            print("\nNo readable variants -- aborting before doing any work.")

    def _flush():
        df = pd.DataFrame([r.to_row() for r in results])
        df.to_csv(results_path, index=False)
        return df

    for i, he_path in enumerate(he_paths, start=1):
        name = he_path.name
        out_dir = out_root / he_path.stem.replace(".ome", "")
        if verbose:
            print(f"\n[{i}/{len(he_paths)}] {name}")

        if str(he_path) in unreadable:
            why = unreadable[str(he_path)]
            if verbose:
                print(f"  -> UNREADABLE: {why}")
            results.append(VariantResult(
                he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                ok=False, status="unreadable", error=why,
                metrics=match_metrics(None, 0),
            ))
            _flush()
            continue

        existing = list(out_dir.glob("nuclei_to_*_matched.csv")) if out_dir.is_dir() else []
        if skip_existing and existing:
            if verbose:
                print(f"  -> already done ({existing[0].name}); skipping")
            prior = pd.read_csv(existing[0])
            # The table alone says how many cells received a nucleus, not how
            # many the raster held, so the denominator comes from the manifest.
            mq = _saved_matching_quality(out_dir)
            m = match_metrics(prior, n_cells_total=mq.get("n_cells"),
                              n_nuclei_reachable=mq.get("n_nuclei_in_footprint"))
            m["pct_nuclei_1to1_in_footprint"] = mq.get("pct_1to1")
            results.append(VariantResult(
                he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                ok=True, status="skipped",
                he_full_mpp=read_he_pixel_size(he_path) if auto_he_mpp else None,
                metrics=m,
            ))
            _flush()
            continue

        override = (he_mpp_overrides or {}).get(name)
        cfg, mpp_declared = _variant_config(
            base_config, he_path, out_dir, auto_he_mpp, mpp_override=override
        )
        if cfg is None:
            msg = (
                f"no pixel size declared in {name} and none configured "
                "(base_config.pixels.he_full_mpp is unset); give one in "
                "he_mpp_overrides or on the base configuration."
            )
            if verbose:
                print(f"  -> SKIPPED: {msg}")
            results.append(VariantResult(
                he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                ok=False, status="no_pixel_size", error=msg,
                he_full_mpp=None, metrics=match_metrics(None, 0),
            ))
            _flush()
            continue
        if override is not None and verbose:
            print(f"  he_full_mpp = {override:.7f}   <-- explicit override")
        if auto_he_mpp and override is None and not mpp_declared:
            msg = (
                f"no pixel size declared in {name}; the base configuration's "
                f"he_full_mpp ({cfg.pixels.he_full_mpp}) would be used, which "
                "silently rescales every coordinate if it doesn't fit this file."
            )
            if require_declared_mpp:
                if verbose:
                    print(f"  -> SKIPPED: {msg}")
                results.append(VariantResult(
                    he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                    ok=False, status="no_pixel_size", error=msg,
                    he_full_mpp=None, metrics=match_metrics(None, 0),
                ))
                _flush()
                continue
            if verbose:
                print(f"  WARNING: {msg}")
        if verbose and override is None and cfg.pixels.he_full_mpp:
            print(f"  he_full_mpp = {cfg.pixels.he_full_mpp:.7f}"
                  + ("" if mpp_declared else "   <-- base config, not declared"))

        t0 = time.time()
        try:
            art = run_pipeline_fn(cfg, verbose=verbose, **pipeline_kwargs)
            dt = time.time() - t0
            # Prefer the run's own footprint-based numbers: its cell count is
            # the working label raster's (sample-masked where applicable), and
            # its in-footprint nucleus count sets the fair ceiling.
            mq = getattr(art, "matching_quality", None) or {}
            n_cells = mq.get("n_cells") or art.platform_inputs.n_cells
            m = match_metrics(art.final, n_cells_total=n_cells,
                              n_nuclei_reachable=mq.get("n_nuclei_in_footprint"))
            m["pct_nuclei_1to1_in_footprint"] = mq.get("pct_1to1")
            results.append(VariantResult(
                he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                ok=True, status="done", he_full_mpp=cfg.pixels.he_full_mpp,
                seconds=round(dt, 1), metrics=m,
            ))
            if verbose:
                pct = m.get("pct_cells_1to1")
                print(f"  -> {dt/60:.1f} min, "
                      + (f"{pct}% of cells matched 1:1" if pct is not None
                         else "registration only (no nuclei source)"))
        except Exception as e:
            dt = time.time() - t0
            if verbose:
                print(f"  -> FAILED after {dt/60:.1f} min: {e}")
            results.append(VariantResult(
                he_name=name, he_path=str(he_path), out_dir=str(out_dir),
                ok=False, status="failed", he_full_mpp=cfg.pixels.he_full_mpp,
                seconds=round(dt, 1),
                error=f"{type(e).__name__}: {e}",
                metrics=match_metrics(None, 0),
            ))
            if not continue_on_error:
                _flush()
                raise
            if verbose:
                traceback.print_exc()

        _flush()

    df = _flush()
    if verbose:
        n_ok = int(df["ok"].sum())
        print(f"\n=== sweep complete: {n_ok}/{len(df)} succeeded ===")
        counts = df["status"].value_counts().to_dict()
        if set(counts) - {"done", "skipped"}:
            print("  status breakdown: "
                  + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        print(f"results -> {results_path}")
        cols = [c for c in ("he_name", "status", "pct_nuclei_matched",
                            "pct_cells_hit", "pct_cells_1to1", "seconds")
                if c in df.columns]
        print(df[cols].to_string(index=False))
    return df


def _saved_matching_quality(out_dir: Path) -> Dict:
    """The ``matching_quality`` block of a finished run's manifest, or ``{}``."""
    try:
        with open(Path(out_dir) / "pipeline_manifest.json") as f:
            return json.load(f).get("matching_quality") or {}
    except Exception:
        return {}


def compare_variants(results: pd.DataFrame, baseline: Optional[str] = None) -> pd.DataFrame:
    """Rank variants by 1:1 match rate, optionally as a delta from a baseline.

    ``baseline`` is an ``he_name``; when given, a ``delta_vs_baseline`` column
    reports each variant's percentage-point difference from it, which is
    usually the number you actually want to report.
    """
    df = results[results["ok"]].copy()
    if "pct_cells_1to1" not in df.columns or df["pct_cells_1to1"].isna().all():
        raise ValueError("No 1:1 match rates present -- were these registration-only runs?")
    df = df.sort_values("pct_cells_1to1", ascending=False)
    if baseline is not None:
        match = df[df["he_name"] == baseline]
        if match.empty:
            raise ValueError(f"baseline {baseline!r} not found among successful runs")
        base_val = float(match["pct_cells_1to1"].iloc[0])
        df["delta_vs_baseline"] = (df["pct_cells_1to1"] - base_val).round(2)
    keep = [c for c in ("he_name", "pct_nuclei_matched", "pct_cells_hit",
                        "pct_cells_1to1", "delta_vs_baseline",
                        "pct_nuclei_1to1_in_footprint",
                        "pct_cells_reachable", "pct_of_ceiling",
                        "mean_nuclei_per_hit_cell", "he_full_mpp", "seconds")
            if c in df.columns]
    return df[keep].reset_index(drop=True)
