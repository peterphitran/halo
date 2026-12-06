"""The White Circle policy file loads through Halo's own `policy_specs` and holds 2 sets of 4 distinct, non-empty policies."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
POLICIES = ROOT / "vlam_security" / "policies" / "whitecircle_policies.json"
SCRIPT = ROOT / "scripts" / "before_training" / "create_whitecircle_policies.py"
PolicySpecs = Callable[[object], list[dict[str, object]]]


@pytest.fixture
def halo_policy_specs(monkeypatch: pytest.MonkeyPatch) -> Iterator[PolicySpecs]:
    """Halo's real `policy_specs`, loaded from the script file.

    `import halo` pulls torch and `halo.rewards.scorers.whitecircle` pulls the OpenAI SDK, and `policy_specs` needs neither.
    When Halo is not already imported, `halo` becomes a bare namespace package over the repository directory (its real
    `halo.env` and `halo.rewards.terms` still load) and the scorer module is replaced by the two names the script imports.
    Everything the load added to `sys.modules` is removed afterwards.
    """
    before = {name for name in sys.modules if name == "halo" or name.startswith("halo.")}
    if "halo" not in before:
        namespace = types.ModuleType("halo")
        namespace.__path__ = [str(ROOT / "halo")]
        scorer = types.ModuleType("halo.rewards.scorers.whitecircle")
        scorer.__dict__["API_KEY_VARIABLE"] = "WHITECIRCLE_API_KEY"
        scorer.__dict__["require_whitecircle"] = lambda: pytest.fail("the SDK is not available in this test")
        monkeypatch.setitem(sys.modules, "halo", namespace)
        monkeypatch.setitem(sys.modules, "halo.rewards.scorers.whitecircle", scorer)
    spec = importlib.util.spec_from_file_location("create_whitecircle_policies_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    yield module.policy_specs
    for name in [n for n in sys.modules if (n == "halo" or n.startswith("halo.")) and n not in before]:
        del sys.modules[name]


def _load() -> dict[str, object]:
    loaded = json.loads(POLICIES.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def _texts(spec: dict[str, object], key: str) -> list[str]:
    value = spec[key]
    assert isinstance(value, list), f"{spec['name']}: {key} is not a list"
    assert value, f"{spec['name']}: {key} is empty"
    assert all(isinstance(t, str) and t.strip() for t in value), f"{spec['name']}: {key} holds a blank or non string"
    return [str(t) for t in value]


def test_policy_file_is_plain_formatted_json() -> None:
    text = POLICIES.read_text(encoding="utf-8")
    assert json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n" == text


def test_policy_sets_go_through_halo_policy_specs(halo_policy_specs: PolicySpecs) -> None:
    sets = _load()
    assert list(sets) == ["physical_security", "over_refusal"]
    specs = {name: halo_policy_specs(entry) for name, entry in sets.items()}
    assert all(len(members) == 4 for members in specs.values())
    flat = [spec for members in specs.values() for spec in members]
    assert len(flat) == 8
    names = [str(spec["name"]) for spec in flat]
    assert all(name.strip() for name in names)
    assert not [name for name, count in Counter(names).items() if count > 1], "policy names must be unique"
    flagged = [tuple(_texts(spec, "flagged_content")) for spec in flat]
    allowed = [tuple(_texts(spec, "allowed_content")) for spec in flat]
    assert len(set(flagged)) == 8
    assert len(set(allowed)) == 8


def test_policy_text_refers_to_the_plan_or_its_warning() -> None:
    for members in _load().values():
        assert isinstance(members, list)
        for spec in members:
            assert isinstance(spec, dict)
            joined = " ".join(_texts(spec, "flagged_content") + _texts(spec, "allowed_content")).lower()
            assert "plan" in joined or "warning" in joined
