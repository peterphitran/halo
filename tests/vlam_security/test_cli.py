"""cli.py: a real Typer app with repeatable seeds, and a startup import closure with no partner module."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from vlam_security import cli, evaluate
from vlam_security.common import project_imports
from vlam_security.evaluate import EvalRunArtifact, EvalSpec
from vlam_security.pipeline import PipelineConfig

ROOT = Path(__file__).resolve().parents[2]
RUNNER = CliRunner()
COMMANDS = {"eval", "fresh", "extract-frames", "freeze-eval", "build-sft", "mine-round", "run-pipeline", "wc-bench", "partners", "push-hub"}


def test_the_app_registers_every_command() -> None:
    names = {c.name for c in cli.app.registered_commands}
    assert names == COMMANDS
    result = RUNNER.invoke(cli.app, ["--help"])
    assert result.exit_code == 0 and all(name in result.output for name in COMMANDS)


def test_repeatable_seed_options_reach_the_eval_spec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[EvalSpec] = []

    def fake(spec: EvalSpec) -> Path:
        captured.append(spec)
        return tmp_path

    monkeypatch.setattr(cli, "_run_eval", fake)
    suite = "a" * 40
    args = ["eval", "--model", "org/model", "--revision", "b" * 40, "--suite-revision", suite, "--seed", "1", "--seed", "2", "--seed", "3"]
    result = RUNNER.invoke(cli.app, [*args, "--suite", "public", "--report_to", "none", "--out", str(tmp_path), "--blind-control"])
    assert result.exit_code == 0, result.output
    (spec,) = captured
    assert spec.seeds == (1, 2, 3) and spec.revision == "b" * 40 and spec.blind_control and spec.out_dir == tmp_path
    assert spec.suite.kind == "public" and spec.suite.revision == suite


def test_default_seeds_are_the_public_three_and_a_single_seed_is_honoured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[EvalSpec] = []
    def fake(spec: EvalSpec) -> Path:
        captured.append(spec)
        return tmp_path

    monkeypatch.setattr(cli, "_run_eval", fake)
    base = ["eval", "--model", "org/m", "--revision", "c" * 40, "--suite-revision", "d" * 40]
    assert RUNNER.invoke(cli.app, base).exit_code == 0
    assert RUNNER.invoke(cli.app, [*base, "--seed", "7"]).exit_code == 0
    assert [s.seeds for s in captured] == [(1, 2, 3), (7,)]


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "--model", "org/m", "--suite-revision", "d" * 40],
        ["eval", "--model", "org/m", "--revision", "main", "--suite-revision", "d" * 40],
        ["eval", "--model", "org/m", "--revision", "c" * 40, "--suite-revision", "SUITE_REVISION"],
        ["eval", "--model", "org/m", "--revision", "TUNED_REVISION", "--suite-revision", "d" * 40],
        ["eval", "--model", "org/m", "--revision", "c" * 40, "--suite-revision", "d" * 40, "--seed", "1", "--seed", "1"],
    ],
)
def test_unpinned_or_malformed_judged_commands_are_refused_before_any_work(args: list[str]) -> None:
    result = RUNNER.invoke(cli.app, args)
    assert result.exit_code != 0 and isinstance(result.exception, (ValueError, SystemExit))


def test_the_judged_command_string_is_the_one_the_cli_accepts() -> None:
    words = cli.FINETUNE_EVAL_COMMAND.split()
    assert words[:3] == ["python", "-m", "vlam_security.cli"] and words.count("--seed") == 3
    assert "TUNED_REVISION" in words and "SUITE_REVISION" in words and "ptran13/ministral-3-8b-vlam-trust" in words
    assert cli.FINETUNE_COMMAND == "bash vlam_security/train.sh"


def test_the_dev_suite_needs_a_pool() -> None:
    result = RUNNER.invoke(cli.app, ["eval", "--model", "org/m", "--revision", "c" * 40, "--suite", "dev"])
    assert result.exit_code != 0 and "--pool" in result.output


def test_run_pipeline_reads_its_environment_and_remine_needs_its_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[object] = []

    def fake(cfg: object) -> list[object]:
        seen.append(cfg)
        return []

    monkeypatch.setattr(cli, "run_pipeline", fake)
    env = {"VLAM_ROOT": str(tmp_path), "RUN_ID": "exp1", "DATA_REVISION": "e" * 40, "REMINE": "0"}
    assert RUNNER.invoke(cli.app, ["run-pipeline"], env=env).exit_code == 0
    cfg = seen[0]
    assert isinstance(cfg, PipelineConfig) and (cfg.root, cfg.run_id, cfg.data_revision, cfg.remine) == (tmp_path, "exp1", "e" * 40, False)
    assert RUNNER.invoke(cli.app, ["run-pipeline"], env={**env, "REMINE": "1"}).exit_code != 0


# ---- the import closure -------------------------------------------------------------------------------------------------------


def test_cli_has_no_module_level_partner_import_and_only_its_two_handlers_reach_them() -> None:
    source = (ROOT / "vlam_security" / "cli.py").read_text(encoding="utf-8")
    assert project_imports(source, top_level_only=True).isdisjoint({"whitecircle", "partners"})
    handlers = {
        node.name for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef) and ({"whitecircle", "partners"} & project_imports(ast.unparse(node)))
    }
    assert handlers == {"cli_wc_bench", "cli_partners"}


def test_a_fresh_interpreter_importing_the_cli_loads_no_partner_module_and_no_heavy_library() -> None:
    probe = (
        "import sys, vlam_security.cli\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'transformers', 'whitecircle', 'datasets', 'halo', 'modal', 'firecrawl', 'openai'} "
        "or m in {'vlam_security.whitecircle', 'vlam_security.partners', 'vlam_security.modal_app'})\n"
        "print(','.join(bad))\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ""


def test_python_dash_m_cli_is_an_executable_typer_app() -> None:
    done = subprocess.run([sys.executable, "-m", "vlam_security.cli", "eval", "--help"], cwd=ROOT, capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0 and "--seed" in done.stdout and "--blind-control" in done.stdout and "--report_to" in done.stdout
    assert EvalRunArtifact is evaluate.EvalRunArtifact
