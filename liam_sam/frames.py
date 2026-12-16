"""Shared JPEG ordering for numeric frame names and BDD video-prefixed names."""
from __future__ import annotations

from pathlib import Path
import re

_FRAME_STEM = re.compile(r"(?:(?P<prefix>.+)-)?(?P<number>[0-9]+)\Z")


def frame_number(path):
    """Read the numeric stem or final hyphen-separated frame number.

    Both ``0000001.jpg`` and ``video-id-0000001.jpg`` identify frame 1.
    This is the filename number, independent of zero-based model state indices.
    """
    match = _FRAME_STEM.fullmatch(Path(path).stem)
    if match is None:
        raise ValueError(f"Expected a numeric frame name or video-prefix-number JPEG: {Path(path).name}")
    return int(match.group("number"))


def ordered_frame_paths(directory):
    """Return JPEG paths in frame order, rejecting ambiguous sequence contents.

    A directory must use one filename prefix, or numeric names throughout.
    Duplicate frame numbers are rejected even when their zero-padding differs.
    Gaps are allowed here; benchmark runners enforce complete split coverage.
    """
    directory = Path(directory)
    paths = [path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}]
    entries, prefixes, numbers = [], set(), set()
    for path in paths:
        number = frame_number(path)
        match = _FRAME_STEM.fullmatch(path.stem)
        prefixes.add(match.group("prefix"))
        if number in numbers:
            raise ValueError(f"Duplicate frame number {number} in {directory}")
        numbers.add(number)
        entries.append((number, path))
    if len(prefixes) > 1:
        raise ValueError(f"Mixed sequence prefixes or numeric/prefixed filenames in {directory}")
    return [path for _, path in sorted(entries)]
