from __future__ import annotations

from dataclasses import dataclass
import pathlib
from typing import List, Tuple


@dataclass(frozen=True)
class LFWPair:
    img1_path: str
    img2_path: str
    label: int  # 1 = same person, 0 = different person


def _lfw_image_path(dataset_root: pathlib.Path, person: str, index: int) -> pathlib.Path:
    """
    Maps (person, index) from LFW pairs protocol into an image file path.

    Expected filename format:
        <dataset_root>/<person>/<person>_<index:04d>.jpg
    """
    return dataset_root / person / f"{person}_{index:04d}.jpg"


def parse_lfw_pairs_file(pairs_file_path: str, dataset_root: str) -> List[Tuple[str, str, int]]:
    """
    Parses LFW protocol pairs files (pairsDevTrain.txt / pairsDevTest.txt).

    File format:
        First line: N
        Next N lines: same-person pairs -> 3 columns: person  idx1  idx2
        Next N lines: different-person pairs -> 4 columns: person1 idx1 person2 idx2

    Returns:
        List of (img1_path, img2_path, label) where label 1=same, 0=different.
    """
    pairs_path = pathlib.Path(pairs_file_path)
    if not pairs_path.exists():
        raise FileNotFoundError(f"Pairs file not found: {pairs_path}")

    root = pathlib.Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    lines = [ln.strip() for ln in pairs_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Pairs file is empty: {pairs_path}")

    try:
        n = int(lines[0])
    except ValueError as e:
        raise ValueError(f"Invalid first line in pairs file (expected integer N): {pairs_path}") from e

    expected_total = 1 + 2 * n
    if len(lines) < expected_total:
        raise ValueError(
            f"Pairs file has too few lines. Expected at least {expected_total}, got {len(lines)}: {pairs_path}"
        )

    pairs: List[Tuple[str, str, int]] = []

    # Same-person pairs (label=1)
    for i in range(1, 1 + n):
        parts = lines[i].split()
        if len(parts) != 3:
            raise ValueError(f"Invalid same-person line (expected 3 columns): '{lines[i]}' in {pairs_path}")
        person, idx1_s, idx2_s = parts
        idx1, idx2 = int(idx1_s), int(idx2_s)
        p1 = _lfw_image_path(root, person, idx1)
        p2 = _lfw_image_path(root, person, idx2)
        if not p1.exists():
            raise FileNotFoundError(f"Missing image referenced by pairs file: {p1}")
        if not p2.exists():
            raise FileNotFoundError(f"Missing image referenced by pairs file: {p2}")
        pairs.append((str(p1), str(p2), 1))

    # Different-person pairs (label=0)
    for i in range(1 + n, 1 + 2 * n):
        parts = lines[i].split()
        if len(parts) != 4:
            raise ValueError(f"Invalid different-person line (expected 4 columns): '{lines[i]}' in {pairs_path}")
        person1, idx1_s, person2, idx2_s = parts
        idx1, idx2 = int(idx1_s), int(idx2_s)
        p1 = _lfw_image_path(root, person1, idx1)
        p2 = _lfw_image_path(root, person2, idx2)
        if not p1.exists():
            raise FileNotFoundError(f"Missing image referenced by pairs file: {p1}")
        if not p2.exists():
            raise FileNotFoundError(f"Missing image referenced by pairs file: {p2}")
        pairs.append((str(p1), str(p2), 0))

    return pairs


