"""Integrity checks and the reproducibility manifest (M2.30). No CARLA.

``check-m224``  confirms that the historical M2.24 results have not changed.
``manifest``    hashes every file of the given result folders and records the
                protocol, code revision and package versions used with them.

Text hashes ignore CRLF/LF differences, because Git changes line endings on
Windows. Binary files are hashed exactly.
"""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Optional, Sequence

from scripts.milestone9.logging import atomic_write_json, utc_now_iso
from scripts.milestone9.protocol import (
    REPO_ROOT,
    ProtocolError,
    content_sha256,
    load_frozen_protocol,
    repo_path,
)

M224_ROOT = "results/carla_marl/m224"
M224_BASELINE = "docs/research/M224_BASELINE_SHA256.json"


def hash_tree(directory: Path, root: Path) -> dict[str, str]:
    """Hash every file below a folder.

    Paths are relative to ``root``. Files stored elsewhere, for example on
    another drive, keep their full path.
    """
    return {
        repo_path(path, root): content_sha256(path)
        for path in sorted(directory.rglob("*")) if path.is_file()
    }


def check_m224_baseline(*, repo_root: str | Path = REPO_ROOT) -> list[str]:
    """Return every change to the committed M2.24 files (empty means none).

    Extra files are allowed. The original checkpoints (``*.pt``) are not stored
    in git, so they exist only on the computer that produced them.
    """
    root = Path(repo_root)
    baseline = root / M224_BASELINE
    if not baseline.is_file():
        return [f"baseline hash list not found: {M224_BASELINE}"]
    expected = json.loads(baseline.read_text(encoding="utf-8"))["files"]
    current = hash_tree(root / M224_ROOT, root)
    return [
        f"{path}: {'missing' if path not in current else 'changed'}"
        for path, digest in expected.items() if current.get(path) != digest
    ]


def build_manifest(
    folders: Sequence[str | Path], frozen_path: str | Path, *, repo_root: str | Path = REPO_ROOT
) -> dict[str, Any]:
    """Describe everything needed to check or repeat the reported results."""
    root = Path(repo_root)
    changes = check_m224_baseline(repo_root=root)
    if changes:
        raise ProtocolError("the historical M2.24 results changed:\n- " + "\n- ".join(changes))
    frozen = load_frozen_protocol(frozen_path, check_runtime=False, repo_root=root)
    files: dict[str, str] = {}
    for folder in folders:
        directory = Path(folder) if Path(folder).is_absolute() else root / folder
        if not directory.is_dir():
            raise ProtocolError(f"result folder not found: {directory}")
        files.update(hash_tree(directory, root))
    packages = {}
    for name in ("numpy", "torch", "matplotlib", "carla"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {
        "created_utc": utc_now_iso(),
        "git_revision_now": revision,
        "git_revision_at_freeze": frozen["payload"]["git_revision"],
        "frozen_protocol_sha256": frozen["payload_sha256"],
        "protocol_approved_by": frozen["payload"]["approved_by"],
        "m224_results_unchanged": True,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": packages,
        "folders": [str(folder) for folder in folders],
        "files": files,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Integrity checks and the final manifest (no CARLA).")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-m224", help="Check that the M2.24 results are unchanged.")
    manifest = commands.add_parser("manifest", help="M2.30: hash the final results.")
    manifest.add_argument("--frozen", required=True)
    manifest.add_argument("--folders", nargs="+", required=True)
    manifest.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "check-m224":
        changes = check_m224_baseline()
        print(json.dumps({"unchanged": not changes, "changes": changes}, indent=2))
        return 0 if not changes else 1
    output = Path(args.output)
    if output.exists():
        print(f"Refusing to overwrite {output}")
        return 1
    try:
        result = build_manifest(args.folders, args.frozen)
    except ProtocolError as exc:
        print(f"Manifest not created: {exc}")
        return 1
    atomic_write_json(output, result)
    print(json.dumps({"manifest": str(output), "files": len(result["files"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
