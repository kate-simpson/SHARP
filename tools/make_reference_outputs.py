"""Collect the reference outputs deposited on Zenodo from finished runs.

The protocol itself is the worked example: run its code, then point this at the
output directories it produced. For each one it copies what the protocol's key
resources describe --

    <destination>/pipeline_manifest.json
    <destination>/alignment_quality.json

-- plus reference_run.json, recording the package version and commit, the
library versions, the machine and the run time, so a reader knows what produced
the reference. It then prints the values the protocol text quotes (H&E pixel
sizes, workstation, nucleus density, warp recovery, and the Table 4 numbers),
taken from the same runs.

Run it from a clean checkout of the release tag:

    git checkout v1.0.0
    python tools/make_reference_outputs.py \
        sharp_out/xenium_1=data/xenium_derived/sample_1/reference_out \
        sharp_out/cosmx_S1=data/cosmx_example/reference_out

A destination may be omitted, in which case it defaults to
``<run directory>/reference_out``.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import sharp

REPO = Path(__file__).resolve().parents[1]
REFERENCE_FILES = ("pipeline_manifest.json", "alignment_quality.json")
PACKAGES = ("numpy", "pandas", "scipy", "scikit-image", "tifffile", "imagecodecs",
            "zarr", "antspyx", "matplotlib")


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #
def _ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    try:                                            # Linux
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    try:                                            # macOS
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                             text=True, check=True).stdout
        return round(int(out) / 2**30, 1)
    except Exception:
        pass
    try:                                            # Windows
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in (
                    "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                    "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

        ms = _MemStatus()
        ms.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            return round(ms.ullTotalPhys / 2**30, 1)
    except Exception:
        pass
    return None


def _git(*args):
    try:
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, ValueError):
        return None


def environment() -> dict:
    """What produced these outputs: code, libraries, machine."""
    import importlib.metadata as md

    def version(dist):
        try:
            return md.version(dist)
        except md.PackageNotFoundError:
            return None

    status = _git("status", "--porcelain")
    return {
        "sharp": sharp.__version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_tag": _git("describe", "--tags", "--exact-match"),
        "git_dirty": bool(status) if status is not None else None,
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "packages": {d: version(d) for d in PACKAGES},
    }


# --------------------------------------------------------------------------- #
# one run
# --------------------------------------------------------------------------- #
def collect_one(run_dir, dest=None, env: dict = None) -> dict:
    """Copy one finished run's reference files to ``dest`` and summarize it."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / "pipeline_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{run_dir} holds no pipeline_manifest.json; point this at a "
            "directory the pipeline wrote."
        )
    manifest = json.loads(manifest_path.read_text())
    mq = manifest.get("matching_quality") or {}
    ns = manifest.get("nuclei_summary") or {}
    summary = {
        "run_dir": str(run_dir),
        "platform": manifest.get("PLATFORM"),
        "run_minutes": (round(manifest["run_seconds"] / 60, 1)
                        if manifest.get("run_seconds") else None),
        "he_full_mpp": manifest.get("HE_FULL_MPP"),
        "he_pyramid_downsample": manifest.get("HE_PYRAMID_DOWNSAMPLE"),
        "affine_only": manifest.get("AFFINE_ONLY"),
        "tissue_coverage_ratio": manifest.get("tissue_coverage_ratio"),
        "n_nuclei": ns.get("n_detected"),
        "pct_recovered_of_in_bounds": ns.get("pct_recovered_of_in_bounds"),
        "nuclei_per_mm2_of_he_tissue": ns.get("nuclei_per_mm2_of_he_tissue"),
        "n_cells": mq.get("n_cells"),
        "pct_1to1_in_footprint": mq.get("pct_1to1"),
        "pct_cells_1to1": mq.get("pct_cells_1to1"),
        "pct_of_ceiling": mq.get("pct_of_ceiling"),
        "centroid_distance": mq.get("centroid_distance"),
        "induced_offset": mq.get("induced_offset"),
        "alignment_quality": manifest.get("alignment_quality"),
        "metadata_join": manifest.get("metadata_join"),
    }
    dest = Path(dest) if dest is not None else run_dir / "reference_out"
    dest.mkdir(parents=True, exist_ok=True)
    for name in REFERENCE_FILES:
        src = run_dir / name
        if not src.exists():
            raise FileNotFoundError(f"{run_dir} holds no {name}")
        shutil.copy2(src, dest / name)
    (dest / "reference_run.json").write_text(json.dumps(
        {"environment": env if env is not None else environment(), "run": summary},
        indent=2, default=str))
    return summary


def _report(env: dict, runs: list) -> None:
    """Print the values the protocol text quotes."""
    print("\nValues for the protocol text, from these runs:")
    for r in runs:
        nuclei = f"{r['n_nuclei']:,} nuclei" if r.get("n_nuclei") else "no nuclei source"
        minutes = f"{r['run_minutes']} min" if r.get("run_minutes") else "time not recorded"
        print(f"  {Path(r['run_dir']).name} ({r['platform']}): "
              f"he_full_mpp {r['he_full_mpp']}, {minutes}, {nuclei}")
    dens = [r["nuclei_per_mm2_of_he_tissue"] for r in runs if r.get("nuclei_per_mm2_of_he_tissue")]
    if dens:
        print(f"  nuclei per mm^2 of tissue : {min(dens):,.0f} to {max(dens):,.0f}"
              "  -> choose the step-30 range around these")
    rec = [r["pct_recovered_of_in_bounds"] for r in runs if r.get("pct_recovered_of_in_bounds")]
    if rec:
        print(f"  warp recovery             : {min(rec)}% to {max(rec)}% of in-bounds "
              "centroids -> set the step-34 floor below these")
    print(f"  workstation               : {env['cpu_cores']} CPU cores, "
          f"{env['ram_gb']} GB RAM")
    for r in runs:
        d = r["centroid_distance"] or {}
        print(f"  {Path(r['run_dir']).name}: 1:1 {r['pct_1to1_in_footprint']}% of nuclei in "
              f"footprint; cells {r['pct_cells_1to1']}% ({r['pct_of_ceiling']}% of ceiling); "
              f"distance median {d.get('median_um')} um to {d.get('reference')} centroids")
    if not env.get("git_tag") or env.get("git_dirty"):
        print("\nWARNING: not a clean checkout of a release tag "
              f"(tag={env.get('git_tag')}, dirty={env.get('git_dirty')}). "
              "Deposit only outputs made from the tagged release.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="RUN_DIR[=DEST_DIR]",
                    help="a finished run directory, optionally with where its "
                         "reference files should go")
    ap.add_argument("--summary", default=None,
                    help="also write the collected summaries to this JSON file")
    args = ap.parse_args(argv)

    env = environment()
    print(f"sharp {env['sharp']} (commit {env['git_commit']}, tag {env['git_tag']})")
    collected = []
    for item in args.runs:
        run_dir, _, dest = item.partition("=")
        summary = collect_one(run_dir, dest or None, env=env)
        print(f"  collected {run_dir} -> {dest or Path(run_dir) / 'reference_out'}")
        collected.append(summary)
    if args.summary:
        Path(args.summary).write_text(json.dumps(
            {"environment": env, "runs": collected}, indent=2, default=str))
    _report(env, collected)
    return 0


if __name__ == "__main__":
    sys.exit(main())
