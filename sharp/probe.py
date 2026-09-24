"""Diagnose whether an H&E file can actually be read, and why not.

``OSError: [Errno 22] Invalid argument`` when reading the first bytes of a TIFF
is an OS-level failure, not a format problem. On Windows the usual causes are:

* **Cloud placeholder.** OneDrive / SharePoint "Files On-Demand" leaves a stub
  that appears in directory listings with a plausible size but has no local
  content. Reads fail if hydration can't be triggered.
* **Path length.** Paths over 260 characters fail unless long-path support is
  enabled -- easy to hit with a long OneDrive tenant folder plus a long filename.
* **Network/mapped drive hiccup**, or the file is genuinely zero-length or
  truncated.

:func:`probe_he_file` distinguishes these without loading pixel data, so a bad
variant is caught in milliseconds instead of after a multi-minute setup.
"""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence

# Windows file attributes that indicate cloud-placeholder / offline state
FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
FILE_ATTRIBUTE_OFFLINE = 0x00001000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x00040000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000

WINDOWS_MAX_PATH = 260


@dataclass
class HEProbe:
    """What we could learn about one H&E file without decoding it."""

    path: str
    name: str
    exists: bool
    size_bytes: Optional[int] = None
    path_length: Optional[int] = None
    long_path: bool = False
    cloud_placeholder: bool = False
    offline: bool = False
    raw_read_ok: bool = False
    tiff_ok: bool = False
    n_levels: Optional[int] = None
    shape: Optional[str] = None
    declared_mpp: Optional[float] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.tiff_ok

    def diagnosis(self) -> str:
        """One line explaining the most likely cause of failure."""
        if self.ok:
            return "readable"
        if not self.exists:
            return "file does not exist at this path"
        if self.cloud_placeholder or self.offline:
            return (
                "cloud placeholder (OneDrive Files On-Demand): the file is not "
                "stored locally. Right-click it in Explorer -> 'Always keep on "
                "this device', wait for it to download, then re-run."
            )
        if self.long_path:
            return (
                f"path is {self.path_length} characters (>{WINDOWS_MAX_PATH}); "
                "Windows rejects it unless long-path support is enabled. Move "
                "the files somewhere shallower, e.g. C:\\he_variants\\."
            )
        if self.size_bytes == 0:
            return "file is zero bytes"
        if not self.raw_read_ok:
            return f"OS refused to read the file: {self.error}"
        return f"opened, but not a readable TIFF: {self.error}"


def _windows_attributes(path: Path) -> int:
    """Return Windows file attribute flags, or 0 where unavailable."""
    if sys.platform != "win32":
        return 0
    try:
        import ctypes

        attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
        return 0 if attrs == 0xFFFFFFFF else int(attrs)
    except Exception:
        return 0


def probe_he_file(path: Path) -> HEProbe:
    """Check one H&E file for readability, cloud state, and declared pixel size.

    Never raises: every failure mode is reported in the returned
    :class:`HEProbe`. Reads at most a few bytes plus TIFF headers.
    """
    path = Path(path)
    probe = HEProbe(
        path=str(path),
        name=path.name,
        exists=path.exists(),
        path_length=len(str(path)),
    )
    probe.long_path = sys.platform == "win32" and probe.path_length > WINDOWS_MAX_PATH

    if not probe.exists:
        return probe

    try:
        probe.size_bytes = path.stat().st_size
    except OSError as e:
        probe.error = f"{type(e).__name__}: {e}"
        return probe

    attrs = _windows_attributes(path)
    probe.offline = bool(attrs & FILE_ATTRIBUTE_OFFLINE)
    probe.cloud_placeholder = bool(
        attrs & (FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS)
    )

    # 1. can the OS give us any bytes at all?
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
        probe.raw_read_ok = len(head) == 4
        if not probe.raw_read_ok:
            probe.error = f"only {len(head)} byte(s) readable"
            return probe
    except OSError as e:
        probe.error = f"{type(e).__name__}: {e}"
        return probe

    # 2. does tifffile accept it?
    try:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            probe.n_levels = len(series.levels)
            probe.shape = str(series.levels[0].shape)
        probe.tiff_ok = True
    except Exception as e:
        probe.error = f"{type(e).__name__}: {e}"
        return probe

    # 3. declared pixel size (None is legitimate, not an error)
    try:
        from .io_images import read_he_pixel_size

        probe.declared_mpp = read_he_pixel_size(path)
    except Exception:
        probe.declared_mpp = None

    return probe


def probe_he_files(paths: Sequence[Path]) -> List[HEProbe]:
    """Probe several files. Cheap enough to run before any long job."""
    return [probe_he_file(p) for p in paths]


def probe_report(probes: Sequence[HEProbe]) -> str:
    """Human-readable summary, grouped so the failures are impossible to miss."""
    lines = []
    good = [p for p in probes if p.ok]
    bad = [p for p in probes if not p.ok]

    lines.append(f"{len(good)}/{len(probes)} file(s) readable")

    if good:
        lines.append("\nREADABLE:")
        for p in good:
            mpp = f"{p.declared_mpp:.7f}" if p.declared_mpp else "NOT DECLARED"
            size = f"{p.size_bytes / 1e9:.2f} GB" if p.size_bytes else "?"
            lines.append(f"  {p.name}")
            lines.append(f"      {size}, {p.n_levels} level(s), shape {p.shape}, mpp {mpp}")
            if p.declared_mpp is None:
                lines.append("      WARNING: no pixel size in the file -- you must "
                             "set he_full_mpp explicitly for this one.")

    if bad:
        lines.append("\nNOT READABLE:")
        for p in bad:
            lines.append(f"  {p.name}")
            lines.append(f"      {p.diagnosis()}")

    return "\n".join(lines)


def probe_dataframe(probes: Sequence[HEProbe]):
    """Probe results as a DataFrame, with a ``diagnosis`` column."""
    import pandas as pd

    rows = []
    for p in probes:
        row = asdict(p)
        row["ok"] = p.ok
        row["diagnosis"] = p.diagnosis()
        rows.append(row)
    return pd.DataFrame(rows)
