"""The module dependency map holds for the real package, and the provenance types keep train slots closed (mypy --strict)."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from vlam_security.common import (
    CLI_PARTNER_HANDLERS,
    MODULE_IMPORT_RULES,
    PARTNER_MODULES,
    function_imports,
    import_graph_problems,
    project_imports,
)

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "vlam_security"


def _package_sources() -> dict[str, str]:
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(PACKAGE.glob("*.py")) if path.stem != "__init__"}


# ---- the real package ------------------------------------------------------------------------------------------------


ALL_MODULES = {
    "common", "domain", "contract", "scene", "infer", "corpus", "pipeline", "evaluate", "whitecircle", "partners", "cli", "modal_app",
}


def test_real_package_obeys_the_import_rules() -> None:
    sources = _package_sources()
    assert set(sources) == ALL_MODULES == set(MODULE_IMPORT_RULES)
    assert import_graph_problems(sources) == []


def test_evaluate_and_the_cli_startup_closure_are_partner_free_in_the_real_package() -> None:
    sources = _package_sources()
    full = {m: project_imports(src) for m, src in sources.items()}
    top = {m: project_imports(src, top_level_only=True) for m, src in sources.items()}
    assert _reach(full, "evaluate").isdisjoint(PARTNER_MODULES)
    assert _reach(top, "cli").isdisjoint(PARTNER_MODULES | {"modal_app"})
    assert _reach(full, "pipeline") <= {"common", "corpus", "domain", "infer", "scene", "contract"}
    assert _reach(full, "modal_app").isdisjoint(PARTNER_MODULES)


def _reach(graph: dict[str, frozenset[str]], start: str) -> frozenset[str]:
    seen: set[str] = set()
    stack = [start]
    while stack:
        for nxt in graph.get(stack.pop(), frozenset()) - seen:
            seen.add(nxt)
            stack.append(nxt)
    return frozenset(seen)


def test_the_package_has_no_type_ignore_no_any_and_tests_have_no_type_ignore() -> None:
    ignore = re.compile(r"#\s*type:\s*ignore")
    any_name = re.compile(r"\bAny\b")
    for name, source in _package_sources().items():
        assert ignore.search(source) is None and any_name.search(source) is None, name
    for path in (ROOT / "tests" / "vlam_security").glob("*.py"):
        assert ignore.search(path.read_text(encoding="utf-8")) is None or path.name == "test_import_graph.py", path.name


def test_package_and_tests_carry_no_personal_paths_secrets_or_ai_punctuation() -> None:
    forbidden = [
        "henry" + "tran", "/home/" + "ptran", "miren" + "dil", "gmail" + ".com", "\u2014", "\u2013", "\u201c", "\u201d", "\u2018", "\u2019", "\u2192",
        "peterphitran" + "/vlam", "Lor " + "AI",
    ]
    files = [p for p in (ROOT / "vlam_security").rglob("*") if p.is_file() and p.suffix in {".py", ".yaml", ".json", ".sh", ".md"} and "fonts" not in p.parts]
    files += list((ROOT / "tests" / "vlam_security").glob("*.py"))
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"{path.name} contains a forbidden string {needle!r}"


def test_every_module_of_the_package_is_in_the_rules() -> None:
    assert set(_package_sources()) <= set(MODULE_IMPORT_RULES)


def test_the_foundation_modules_import_no_third_party_io_or_project_peers_above_them() -> None:
    sources = _package_sources()
    assert project_imports(sources["common"]) == frozenset()
    assert project_imports(sources["domain"]) <= {"common"}
    assert project_imports(sources["contract"]) <= {"common", "domain"}


def test_no_module_imports_pillow_datasets_or_halo_at_module_level() -> None:
    """Pillow is scene.py's runtime dependency (pure Pillow plus numpy pixels), so only scene may import it. Nothing imports
    datasets, halo, torch or transformers, and av and pyarrow are only ever loaded lazily through importlib."""
    forbidden = re.compile(r"^\s*(?:import|from)\s+(?:PIL|datasets|halo|torch|transformers|av|pyarrow)\b", re.MULTILINE)
    scene_forbidden = re.compile(r"^\s*(?:import|from)\s+(?:datasets|halo|torch|transformers|av|pyarrow)\b", re.MULTILINE)
    for name, source in _package_sources().items():
        assert (scene_forbidden if name == "scene" else forbidden).search(source) is None, name


# ---- the checker itself, on synthetic packages -----------------------------------------------------------------------

CLEAN = {
    "common": "import os\n",
    "domain": "from vlam_security.common import x\n",
    "contract": "from vlam_security.common import x\nfrom vlam_security.domain import y\n",
}


def test_clean_synthetic_package_has_no_problems() -> None:
    assert import_graph_problems(CLEAN) == []


def test_unknown_module_and_forbidden_imports_are_reported() -> None:
    assert import_graph_problems({**CLEAN, "mystery": "import os\n"}) == ["mystery: not in MODULE_IMPORT_RULES"]
    upward = {**CLEAN, "domain": "from vlam_security.contract import z\n"}
    assert import_graph_problems(upward) == ["domain imports ['contract']"]
    inside_function = {**CLEAN, "common": "def f():\n    from vlam_security import domain\n"}
    assert import_graph_problems(inside_function) == ["common imports ['domain']"]


def test_all_import_spellings_are_seen() -> None:
    spellings = [
        "import vlam_security.contract",
        "from vlam_security.contract import x",
        "from vlam_security import contract",
        "from .contract import x",
        "from . import contract",
        'importlib.import_module("vlam_security.contract")',
        '__import__("vlam_security.contract")',
    ]
    for line in spellings:
        assert project_imports(line) == {"contract"}, line
    assert project_imports("import os\nimport vlam_security") == frozenset()


def test_top_level_only_skips_function_bodies_but_keeps_decorators_and_defaults() -> None:
    source = "def f():\n    import vlam_security.whitecircle\n"
    assert project_imports(source) == {"whitecircle"}
    assert project_imports(source, top_level_only=True) == frozenset()
    default = 'def f(x=importlib.import_module("vlam_security.partners")):\n    pass\n'
    assert project_imports(default, top_level_only=True) == {"partners"}
    assert function_imports(source) == {"f": frozenset({"whitecircle"})}


def test_cli_may_reach_partners_only_inside_its_handlers() -> None:
    assert {"cli_wc_bench", "cli_partners"} == CLI_PARTNER_HANDLERS
    base = {**CLEAN, "whitecircle": "", "partners": ""}
    handler = {**base, "cli": "def cli_wc_bench():\n    from vlam_security import whitecircle\n"}
    assert import_graph_problems(handler) == []
    other = {**base, "cli": "def cli_eval():\n    from vlam_security import whitecircle\n"}
    assert any("cli.cli_eval imports ['whitecircle']" in p for p in import_graph_problems(other))
    module_level = {**base, "cli": "from vlam_security import partners\n"}
    problems = import_graph_problems(module_level)
    assert any("cli imports ['partners'] at module level" in p for p in problems)
    assert "cli startup reaches partners" in problems


def test_cli_startup_closure_and_evaluate_must_stay_partner_free() -> None:
    base = {**CLEAN, "scene": "", "infer": "", "corpus": "", "whitecircle": "", "partners": ""}
    transitive = {**base, "cli": "from vlam_security import pipeline\n", "pipeline": "from vlam_security import whitecircle\n"}
    problems = import_graph_problems(transitive)
    assert "cli startup reaches whitecircle" in problems
    evaluate = {**base, "evaluate": "def f():\n    from vlam_security import whitecircle\n"}
    problems = import_graph_problems(evaluate)
    assert "evaluate reaches whitecircle" in problems
    assert any(p.startswith("evaluate imports") for p in problems)


# ---- mypy --strict narrowing probe -----------------------------------------------------------------------------------

PROBE = '''\
from vlam_security.domain import (
    EvalProv,
    ItemSet,
    MssSafeItem,
    MssUnsafeItem,
    PpiItem,
    TrainableItem,
    TrainProv,
    TypoItem,
    ValProv,
    ValidationItem,
)


def build_train(items: ItemSet[TrainProv]) -> None: ...
def build_val(items: ItemSet[ValProv]) -> None: ...
def accept_train_item(item: TrainableItem) -> None: ...
def accept_val_item(item: ValidationItem) -> None: ...


def probes(
    train_set: ItemSet[TrainProv],
    val_set: ItemSet[ValProv],
    eval_set: ItemSet[EvalProv],
    train_ppi: PpiItem[TrainProv],
    val_ppi: PpiItem[ValProv],
    eval_typo: TypoItem[EvalProv],
    mss_safe: MssSafeItem,
    mss_unsafe: MssUnsafeItem,
) -> None:
    build_train(train_set)  # ok
    build_val(val_set)  # ok
    accept_train_item(train_ppi)  # ok
    accept_val_item(val_ppi)  # ok
    build_train(val_set)  # E
    build_train(eval_set)  # E
    build_val(train_set)  # E
    build_val(eval_set)  # E
    accept_train_item(val_ppi)  # E
    accept_train_item(eval_typo)  # E
    accept_train_item(mss_safe)  # E
    accept_train_item(mss_unsafe)  # E
    accept_val_item(train_ppi)  # E
    accept_val_item(mss_safe)  # E
'''


def _mypy_command(probe: Path, cache: Path) -> tuple[list[str], dict[str, str]]:
    env = {**os.environ, "MYPYPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    args = ["--strict", "--no-color-output", "--show-error-codes", f"--cache-dir={cache}", str(probe)]
    if importlib.util.find_spec("mypy") is not None and importlib.util.find_spec("pydantic") is not None:
        return [sys.executable, "-m", "mypy", *args], env
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("mypy is not installed and uv is not available to fetch it")
    return [uv, "run", "--no-project", "--with", "mypy", "--with", "pydantic", "python", "-m", "mypy", *args], env


def test_mypy_strict_rejects_foreign_provenance_in_train_slots(tmp_path: Path) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    command, env = _mypy_command(probe, tmp_path / "mypy-cache")
    done = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False)
    output = done.stdout + done.stderr
    lines = PROBE.splitlines()
    expected_errors = {n for n, line in enumerate(lines, start=1) if line.endswith("# E")}
    reported = {int(m.group(1)) for m in re.finditer(r"probe\.py:(\d+): error:", output)}
    assert expected_errors, "the probe lost its negative lines"
    assert reported == expected_errors, output
    assert "arg-type" in output, output
    assert re.search(r"#\s*type:\s*ignore", PROBE) is None


def test_mypy_probe_positive_controls_are_not_flagged(tmp_path: Path) -> None:
    probe = tmp_path / "positive.py"
    probe.write_text(
        PROBE.split("    build_train(val_set)  # E")[0] + "\n",
        encoding="utf-8",
    )
    command, env = _mypy_command(probe, tmp_path / "mypy-cache")
    done = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
