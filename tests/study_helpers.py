"""Helpers that build a small frozen study for the tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import scripts.milestone9.protocol as protocol_module

PROTOCOL_PATH = Path("configs/m225_study_protocol.json")


def load_protocol() -> dict:
    return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))


def small_protocol() -> dict:
    """The real draft with one algorithm and the smallest allowed budgets."""
    protocol = load_protocol()
    protocol["policies"]["algorithms"] = ["vdn"]
    protocol["policies"]["training_configs"] = {"vdn": "configs/m224b_main_vdn.json"}
    protocol["selector_training"].update({
        "training_seeds": [2711], "validation_seeds": [2721],
        "generations": 1, "population_size": 2,
    })
    protocol["evaluation"].update({
        "development_seeds": [2811, 2812], "heldout_seeds": [2611, 2612],
    })
    protocol["analysis"]["bootstrap_resamples"] = 1000
    return protocol


def make_policy_run(directory: Path, algorithm: str, seeds, **changes) -> Path:
    """Write what a finished M2.24b training run leaves behind."""
    from marl.mappo import MAPPO
    from marl.qmix import QMIX
    from marl.vdn import VDN

    directory.mkdir(parents=True)
    selected = {}
    for seed in seeds:
        torch.manual_seed(seed)
        if algorithm == "vdn":
            learner = VDN(4, 56, 6, hidden=8, seed=seed)
        else:
            learner = {"qmix": QMIX, "mappo": MAPPO}[algorithm](4, 56, 224, 6, hidden_dim=8, seed=seed)
        path = directory / f"selected_{algorithm}_seed{seed}.pt"
        learner.save(path)
        selected[str(seed)] = {
            # Recorded on another computer: only the file name may be trusted.
            "path": f"results\\somewhere\\else\\{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "validation_mean": 1.0,
        }
    record = {
        "algorithm": algorithm, "status": "training_validation_evaluation_complete",
        "carla_reproduced": True, "heldout_evaluation": [],
        "config": json.loads(Path(f"configs/m224b_main_{algorithm}.json").read_text(encoding="utf-8")),
        "selected_checkpoints_by_training_seed": selected,
        "provenance": {"source_sha256": protocol_module._hash_sources(
            protocol_module.REPO_ROOT, protocol_module.RUNTIME_SOURCES)},
    }
    record.update(changes)
    (directory / "provenance.json").write_text(json.dumps(record), encoding="utf-8")
    return directory


def freeze_small_study(root: Path, monkeypatch, protocol=None) -> Path:
    """Freeze a small study against the current code, without needing a commit."""
    protocol = protocol or small_protocol()
    monkeypatch.setattr(
        protocol_module, "_git", lambda _root, *args: "" if args[0] == "status" else "f" * 40)
    runs = [make_policy_run(root / "policies" / name, name, protocol["policies"]["training_seeds"])
            for name in protocol["policies"]["algorithms"]]
    output = root / "frozen.json"
    protocol_module.freeze_protocol(
        protocol, approved_by="Test Approver", policy_runs=runs, output=output)
    return output
