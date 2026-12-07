"""modal_app.py against a recording stand in for `modal`: the image, the mount that leaves .env out, and every function's limits."""

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


class Recorder:
    """Records every call made on it and returns itself, so a fluent Modal image definition can be read back."""

    def __init__(self, calls: list[tuple[str, tuple[object, ...], dict[str, object]]], path: str = "") -> None:
        self.calls, self.path = calls, path

    def __getattr__(self, name: str) -> Callable[..., Recorder]:
        def call(*args: object, **kwargs: object) -> Recorder:
            self.calls.append((f"{self.path}.{name}".lstrip("."), args, kwargs))
            return self

        return call


class FakeApp(Recorder):
    def function(self, **kwargs: object) -> Callable[[Callable[..., object]], Callable[..., object]]:
        self.calls.append(("App.function", (), kwargs))
        return lambda fn: fn

    def local_entrypoint(self) -> Callable[[Callable[..., object]], Callable[..., object]]:
        return lambda fn: fn


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> tuple[types.ModuleType, list[tuple[str, tuple[object, ...], dict[str, object]]]]:
    calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
    fake = types.ModuleType("modal")
    fake.__dict__.update(
        App=lambda name: make_app(calls, name),
        Image=Recorder(calls, "Image"), Volume=Recorder(calls, "Volume"), Secret=Recorder(calls, "Secret"),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.delitem(sys.modules, "vlam_security.modal_app", raising=False)
    module = importlib.import_module("vlam_security.modal_app")
    monkeypatch.delitem(sys.modules, "vlam_security.modal_app", raising=False)
    return module, calls


def make_app(calls: list[tuple[str, tuple[object, ...], dict[str, object]]], name: str) -> FakeApp:
    calls.append(("App", (name,), {}))
    return FakeApp(calls)


def names(calls: list[tuple[str, tuple[object, ...], dict[str, object]]]) -> list[str]:
    return [c[0] for c in calls]


def test_app_image_volume_and_secret_are_the_documented_ones(loaded: tuple[types.ModuleType, list[tuple[str, tuple[object, ...], dict[str, object]]]]) -> None:
    module, calls = loaded
    by_name = {c[0]: c for c in calls}
    assert by_name["App"][1] == ("vlam-security-halo",)
    assert by_name["Image.from_registry"][1] == ("public.ecr.aws/whitecircle/halo:hopper-1.3.0",)
    assert next(c for c in calls if c[0].endswith("entrypoint"))[1] == ([],)
    pip = next(c for c in calls if c[0].endswith("run_commands"))
    assert pip[1] == ("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'",)
    assert by_name["Volume.from_name"][1] == ("halo-runs",) and by_name["Volume.from_name"][2] == {"create_if_missing": True, "version": 2}
    assert by_name["Secret.from_name"][1] == ("huggingface-secret",)
    env = next(c for c in calls if c[0].endswith(".env"))[1][0]
    assert isinstance(env, dict) and env["HALO_IN_CONTAINER"] == "1" and env["PYTHONPATH"] == "/workspace" and env["HALO_DATA_ROOT"] == "/mnt/halo"
    assert module.MOUNT == "/mnt/halo"


def test_the_repository_is_mounted_at_workspace_without_env_files_git_or_checkpoints(loaded: tuple[types.ModuleType, list[tuple[str, tuple[object, ...], dict[str, object]]]]) -> None:
    module, calls = loaded
    mount = next(c for c in calls if c[0].endswith("add_local_dir"))
    assert mount[1] == (str(ROOT), "/workspace")
    ignore = mount[2]["ignore"]
    assert isinstance(ignore, list)
    for required in (".env", ".git", "__pycache__", "*.pyc", ".mypy_cache", ".pytest_cache", "checkpoints", "/tmp"):
        assert required in ignore
    assert "**/.env" in ignore and "**/.env.*" in ignore
    # the mount is the LAST image step, so nothing after it can bring a file back in
    image_steps = [n for n in names(calls) if n.startswith("Image.")]
    assert image_steps[-1].endswith("add_local_dir")


def test_every_function_has_one_container_no_retries_the_volume_and_the_secret(loaded: tuple[types.ModuleType, list[tuple[str, tuple[object, ...], dict[str, object]]]]) -> None:
    module, calls = loaded
    functions = [c[2] for c in calls if c[0] == "App.function"]
    assert len(functions) == 8
    for kwargs in functions:
        assert kwargs["max_containers"] == 1 and kwargs["retries"] == 0
        volumes, secrets = kwargs["volumes"], kwargs["secrets"]
        assert isinstance(volumes, dict) and list(volumes) == ["/mnt/halo"] and isinstance(secrets, list) and len(secrets) == 1
    gpu = [kwargs.get("gpu") for kwargs in functions]
    assert gpu == [None, None, "H100", "H100", "H100", "H100", "H100", "H100"]
    assert {"freeze_eval_on_modal", "smoke_on_modal", "train_on_modal", "eval_on_modal", "stress_on_modal"} <= set(vars(module))
    assert {"freeze", "smoke", "train", "evaluate", "stress"} <= set(vars(module))


def test_smoke_runs_twenty_steps_and_the_job_model_is_validated(loaded: tuple[types.ModuleType, list[tuple[str, tuple[object, ...], dict[str, object]]]]) -> None:
    module, _ = loaded
    assert dict(module.SMOKE_OVERRIDES) == {"max_steps": 20, "save_strategy": "steps", "save_steps": 20, "eval_steps": 20}
    with pytest.raises(ValueError):
        module.GpuJob(name="x", run_id="../up")
    kwargs = module.function_kwargs(module.GpuJob(name="t", timeout_hours=3), "img", "vol", "sec")
    assert kwargs["timeout"] == 3 * 3600 and kwargs["gpu"] == "H100" and kwargs["volumes"] == {"/mnt/halo": "vol"}
