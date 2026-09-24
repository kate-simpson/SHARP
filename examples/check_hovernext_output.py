"""Report what a Hover-Next output directory actually contains.

Run this after any Hover-Next run -- especially the first with a new checkpoint
-- to see the class vocabulary the weights produced, before wiring it into the
pipeline. Nothing here needs a GPU, a slide, or the inference environment.

Usage
-----
    python examples/check_hovernext_output.py hovernext_results/pannuke/slide01

    # compare two checkpoints side by side
    python examples/check_hovernext_output.py hovernext_results/lizard/slide01 \
                                              hovernext_results/pannuke/slide01
"""

import sys
from pathlib import Path

from sharp.hovernext import discover_class_files, identify_taxonomy
from sharp.config import KNOWN_HN_TAXONOMIES


def _count_rows(path: Path) -> str:
    """Row count excluding the header, or a short reason it could not be read."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            n = sum(1 for _ in f) - 1
        return f"{max(n, 0):,}"
    except OSError as e:
        return f"unreadable ({e.strerror})"


def describe(d: Path) -> dict:
    print(f"\n{'=' * 70}\n{d}\n{'=' * 70}")
    if not d.is_dir():
        print("  DIRECTORY DOES NOT EXIST")
        return {}

    found = discover_class_files(d)
    if not found:
        others = sorted(p.name for p in d.iterdir() if p.is_file())[:12]
        print("  No pred_*.tsv files here.")
        print(f"  Directory holds: {others or '(nothing)'}")
        print("  If inference is still running, wait for post-processing to finish.")
        return {}

    tax = identify_taxonomy(found)
    print(f"  taxonomy : {tax}")
    print(f"  classes  : {len(found)}\n")
    print(f"  {'class':<28} {'file':<34} {'nuclei':>10}")
    print(f"  {'-' * 28} {'-' * 34} {'-' * 10}")
    total = 0
    for cls, fname in sorted(found.items()):
        n = _count_rows(d / fname)
        if n.replace(",", "").isdigit():
            total += int(n.replace(",", ""))
        print(f"  {cls:<28} {fname:<34} {n:>10}")
    print(f"  {'-' * 28} {'-' * 34} {'-' * 10}")
    print(f"  {'TOTAL':<28} {'':<34} {total:>10,}")

    if tax == "unknown":
        print(
            "\n  NOTE: these names match no taxonomy this package knows.\n"
            "  Matching still works -- discovery is name agnostic -- but any QC\n"
            "  or downstream code keyed on class names needs a look."
        )
    else:
        expected = set(KNOWN_HN_TAXONOMIES[tax].values())
        missing = sorted(expected - set(found.values()))
        if missing:
            print(
                f"\n  Absent {tax} class file(s): {missing}\n"
                "  Normal when a class had zero detections on this slide."
            )

    print(
        "\n  To use this directory:\n"
        f"      RegistrationConfig(..., hovernext_dir=r\"{d}\")\n"
        "  Leave hn_class_files unset -- these classes are discovered."
    )
    return found


def main(argv) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    results = {Path(a): describe(Path(a)) for a in argv[1:]}

    if len(results) > 1:
        print(f"\n{'=' * 70}\nCOMPARISON\n{'=' * 70}")
        for d, found in results.items():
            print(f"  {d.name:<24} {identify_taxonomy(found):<10} "
                  f"{sorted(found) if found else '(none)'}")
        vocabs = [frozenset(f) for f in results.values() if f]
        if len(set(vocabs)) > 1:
            print(
                "\n  Vocabularies differ, as expected across checkpoints. Class\n"
                "  labels are NOT comparable between these runs -- e.g. Lizard's\n"
                "  'epithelial' means glandular epithelium, while PanNuke's\n"
                "  'epithelial' means non-neoplastic epithelium and its immune\n"
                "  cells collapse into a single 'inflammatory' class."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
