"""Every command in the execution guide must match a real script and its options."""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import shlex

import pytest

GUIDE = Path("docs/research/FRIEND_EXECUTION_GUIDE.md")


def _powershell_lines() -> list[str]:
    blocks = re.findall(r"```powershell\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.DOTALL)
    return [line.strip() for block in blocks for line in block.splitlines() if line.strip()]


def _python_commands() -> list[list[str]]:
    commands = []
    for line in _powershell_lines():
        match = re.search(r"& \$py -m (.+?)(?: \| Out-Host \})?$", line)
        if match:
            commands.append(shlex.split(match.group(1)))
    return commands


SCRIPT_COMMANDS = [command for command in _python_commands() if command[0].startswith("scripts.")]


def test_the_guide_contains_commands_for_every_milestone():
    modules = {command[0] for command in SCRIPT_COMMANDS}
    assert modules == {
        "scripts.train_carla_marl", "scripts.carla_marl_results",
        *(f"scripts.milestone9.{name}" for name in (
            "preflight", "run_paired", "protocol", "study", "train_learned_selector",
            "analyze_grouping", "reproducibility")),
    }
    text = GUIDE.read_text(encoding="utf-8")
    for milestone in ("M2.24b", "M2.25", "M2.26", "M2.27", "M2.28", "M2.29", "M2.30"):
        assert milestone in text


@pytest.mark.parametrize("command", SCRIPT_COMMANDS, ids=" ".join)
def test_documented_options_exist(command, capsys):
    module, *arguments = command
    main = importlib.import_module(module).main
    # Commands with sub-commands list their options in the sub-command's help.
    subcommand = arguments[:1] if arguments and not arguments[0].startswith("-") else []
    with pytest.raises(SystemExit) as exit_info:
        main([*subcommand, "--help"])
    assert exit_info.value.code == 0
    help_text = capsys.readouterr().out
    for option in (argument for argument in arguments if argument.startswith("--")):
        assert re.search(rf"{re.escape(option)}(?![\w-])", help_text), f"{module} has no {option}"


def test_files_that_must_already_exist_are_in_the_repository():
    for command in _python_commands():
        for argument in command[1:]:
            path = re.sub(r"^--(ignore|deselect)=", "", argument).split("::")[0]
            if path.startswith(("configs/", "tests/", "tests")):
                assert Path(path).exists(), f"{path} does not exist"


def test_the_guide_uses_the_exact_paths_of_the_experiment_computer():
    text = GUIDE.read_text(encoding="utf-8")
    for path in (r"C:\Users\souro\Desktop\V2X-MARL",
                 r"C:\Users\souro\Downloads\CARLA_Latest\CarlaUE4.exe",
                 r"C:\Users\souro\venvs\v2x-carla312\Scripts\python.exe"):
        assert path in text
    assert "localhost -Port 2000" in text


def test_new_source_files_do_not_contain_machine_paths():
    for folder in ("controllers", "envs", "grouping", "marl", "scripts/milestone9"):
        for path in Path(folder).rglob("*.py"):
            assert "souro" not in path.read_text(encoding="utf-8"), path
    assert "souro" not in Path("scripts/train_carla_marl.py").read_text(encoding="utf-8")


def test_training_output_folders_match_the_guide():
    import json

    text = GUIDE.read_text(encoding="utf-8")
    for stage in ("pilot", "main"):
        for algorithm in ("vdn", "qmix", "mappo"):
            config = json.loads(
                Path(f"configs/m224b_{stage}_{algorithm}.json").read_text(encoding="utf-8"))
            assert config["output_dir"] in text


def test_powershell_blocks_have_valid_syntax(tmp_path):
    import shutil
    import subprocess

    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not available")
    script = tmp_path / "guide.ps1"
    script.write_text("\n".join(_powershell_lines()), encoding="utf-8-sig")
    command = (
        "$e=$null; [void][System.Management.Automation.Language.Parser]::ParseFile("
        f"'{script}',[ref]$null,[ref]$e); $e | ForEach-Object {{ $_.Message }}; exit $e.Count")
    result = subprocess.run(
        [powershell, "-NoProfile", "-Command", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout
