"""Backup every *.pt file with its SHA-256 hash.

Run from the repository root.  Walks the entire results/ tree and produces
a JSON report mapping every .pt file path (relative to repo root) to its
SHA-256 digest.  This is intended for the Open Science / reproducibility
requirement that every trained checkpoint be backed up with its content hash.

Usage:
    python -m research.backup_pt_hashes > results/pt_hashes.json

The output can later be verified with:
    python -m scripts.milestone9.verify_pt_hashes results/pt_hashes.json
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PT_PATTERN = "**/*.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    report: dict[str, str] = {}
    for pt_path in REPO_ROOT.glob(PT_PATTERN):
        rel = pt_path.relative_to(REPO_ROOT)
        report[str(rel)] = sha256_file(pt_path)
    # Sort for deterministic output.
    report_sorted = dict(sorted(report.items()))
    output_path = REPO_ROOT / "results" / "pt_hashes.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report_sorted, indent=2), encoding="utf-8")
    print(f"Wrote {len(report_sorted)} .pt hashes to {output_path}")


if __name__ == "__main__":
    main()
