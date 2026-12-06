"""pipeline.py: stage lifecycle, the four case recovery against Halo's real output_dir guard, adapter proofs, merge proofs,
run id isolation, lazy REMINE and the stage locks."""

from __future__ import annotations

import ast
import importlib
import json
import struct
import subprocess
import types
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pytest

from vlam_security import pipeline
from vlam_security.common import LockTimeout, file_lock, framed_sha256, tree_sha256
from vlam_security.corpus import CORPUS_REPO, RoundManifest, lineage_path
from vlam_security.domain import CorpusManifest, lineage_node
from vlam_security.pipeline import (
    BASE_MODEL_REVISION,
    AdapterInvalid,
    HaloCliLauncher,
    Method,
    Miner,
    ParentNotMerged,
    PinProblem,
    PipelineConfig,
    Scalar,
    StageCorrupt,
    StageFailed,
    WhiteHaloLauncher,
    _prove_adapter,
    _recover,
    _Resolved,
    run_pipeline,
    write_dataset_pins,
)

ROOT = Path(__file__).resolve().parents[2]
REVISION = "c" * 40
MANIFEST_ROOT = "d" * 64


# ---- Halo's real guard, read from its source ---------------------------------------------------------------------------


def _assigned(path: Path, names: set[str], namespace: dict[str, object]) -> None:
    """Run only the module level assignments of `path` that define `names` (Halo's constants), in file order."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            exec(compile(ast.Module([node], []), str(path), "exec"), namespace)


def halo_validate_output_dir() -> Callable[[str], None]:
    """`_validate_output_dir` of halo/entrypoints/run_setup.py, its own source text with its own constants."""
    namespace: dict[str, object] = {"os": importlib.import_module("os")}
    _assigned(ROOT / "halo" / "log.py", {"RUN_LOG_DIR_NAME", "KEY_PREVIEW_COUNT"}, namespace)
    _assigned(ROOT / "halo" / "checkpoint" / "format.py", {"RUN_INTERNAL_PREFIX", "RUN_PLAN_FILE", "REFERENCE_CACHE_DIR_NAME"}, namespace)
    _assigned(ROOT / "halo" / "runtime" / "filesystem.py", {"FS_PROBE_PREFIX"}, namespace)
    tree = ast.parse((ROOT / "halo" / "entrypoints" / "run_setup.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_validate_output_dir")
    function.returns = None
    exec(compile(ast.Module([function], []), "run_setup", "exec"), namespace)
    checker = namespace["_validate_output_dir"]
    assert callable(checker)
    return lambda path: checker(path)


def halo_trainer_state_name() -> str:
    namespace: dict[str, object] = {}
    _assigned(ROOT / "halo" / "checkpoint" / "format.py", {"TRAINER_STATE_FILE"}, namespace)
    return str(namespace["TRAINER_STATE_FILE"])


def halo_accepts(path: Path) -> bool:
    try:
        halo_validate_output_dir()(str(path))
    except ValueError:
        return False
    return True


# ---- fixtures: real safetensors bytes, a fake launcher and a fake hub ----------------------------------------------------


def write_safetensors(path: Path, tensors: Mapping[str, np.ndarray]) -> None:
    """The safetensors format by hand: 8 byte little endian header length, a JSON header, the raw tensor bytes."""
    header: dict[str, object] = {}
    body = b""
    for name, array in tensors.items():
        raw = np.ascontiguousarray(array, dtype=np.float32).tobytes()
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + body)


def write_adapter(directory: Path, *, lora: bool = True, peft_type: str | None = "LORA") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    config: dict[str, object] = {"r": 8}
    if peft_type is not None:
        config["peft_type"] = peft_type
    (directory / "adapter_config.json").write_text(json.dumps(config))
    name = "base_model.model.layers.0.lora_A.weight" if lora else "base_model.model.layers.0.weight"
    write_safetensors(directory / "adapter_model.safetensors", {name: np.ones((2, 3))})
    (directory / "training_provenance.json").write_text("{}")


class FakeHub:
    def __init__(self) -> None:
        self.snapshots: list[tuple[str, str]] = []

    def manifest_root(self, repo: str, config: str, revision: str) -> str:
        assert repo == CORPUS_REPO
        return MANIFEST_ROOT

    def snapshot(self, repo: str, config: str, revision: str, dest: Path) -> None:
        self.snapshots.append((config, revision))
        dest.mkdir(parents=True)
        (dest / "dataset_dict.json").write_text(json.dumps({"config": config}))
        (dest / "train.arrow").write_bytes(config.encode() * 10)


class FakeLauncher:
    def __init__(self, *, train_code: int = 0, merge_code: int = 0, write_adapter_files: bool = True) -> None:
        self.train_code, self.merge_code, self.write = train_code, merge_code, write_adapter_files
        self.trains: list[tuple[Method, Path, dict[str, Scalar]]] = []
        self.merges: list[tuple[Path, Path, str]] = []

    def train(self, method: Method, config: Path, overrides: Mapping[str, Scalar], repo_root: Path) -> int:
        self.trains.append((method, config, dict(overrides)))
        if self.train_code == 0 and self.write:
            write_adapter(Path(str(overrides["output_dir"])))
        return self.train_code

    def merge(self, adapter_dir: Path, merged_dir: Path, *, base_revision: str) -> int:
        self.merges.append((adapter_dir, merged_dir, base_revision))
        if self.merge_code == 0:
            merged_dir.mkdir(parents=True)
            (merged_dir / "config.json").write_text("{}")
            (merged_dir / "model.safetensors").write_bytes(b"merged" + adapter_dir.name.encode())
            (merged_dir / "tokenizer.json").write_text("{}")
        return self.merge_code


def config(
    tmp_path: Path, launcher: FakeLauncher, *, hub: FakeHub | None = None, miner: Miner | None = None, run_id: str = "default",
    data_revision: str | None = REVISION, remine: bool = False, lock_timeout_seconds: float | None = None,
    on_write: Callable[[], None] = lambda: None, extra_overrides: Mapping[str, Scalar] | None = None,
) -> PipelineConfig:
    return PipelineConfig(
        repo_root=ROOT, root=tmp_path / "vlam", hub=hub if hub is not None else FakeHub(), launcher=launcher, miner=miner,
        run_id=run_id, data_revision=data_revision, remine=remine, lock_timeout_seconds=lock_timeout_seconds, on_write=on_write,
        extra_overrides=extra_overrides if extra_overrides is not None else {},
    )


# ---- run_pipeline -------------------------------------------------------------------------------------------------------


def test_a_fresh_run_trains_merges_both_stages_and_a_rerun_skips_everything(tmp_path: Path) -> None:
    launcher = FakeLauncher()
    results = run_pipeline(config(tmp_path, launcher))
    assert [(r.name, r.status) for r in results] == [
        ("sft-ministral3-8b", "trained"), ("mine-r1", "mine_skipped"), ("smpo-ministral3-8b-r1", "trained"),
    ]
    assert [m for m, _, _ in launcher.trains] == ["sft", "preference/smpo"]
    sft_overrides, smpo_overrides = launcher.trains[0][2], launcher.trains[1][2]
    assert sft_overrides["resume_from_checkpoint"] == "true" and sft_overrides["report_to"] == "none"
    assert "model_name_or_path" not in sft_overrides
    sft_merged = Path(str(results[0].merged_dir))
    assert smpo_overrides["model_name_or_path"] == str(sft_merged)
    assert all(base == BASE_MODEL_REVISION for _, _, base in launcher.merges)
    for _, prepared, _ in launcher.trains:
        lines = [line for line in prepared.read_text().splitlines() if line.startswith("dataset:")]
        assert len(lines) == 1 and lines[0].startswith(f"dataset: {tmp_path / 'vlam' / 'default' / 'datasets'}")
    again = run_pipeline(config(tmp_path, FakeLauncher()))
    assert [r.status for r in again] == ["skipped", "mine_skipped", "skipped"]
    assert [r.digest for r in again] == [r.digest for r in results]


def test_every_mutable_directory_lives_under_root_run_id_and_two_run_ids_share_nothing(tmp_path: Path) -> None:
    run_pipeline(config(tmp_path, FakeLauncher(), run_id="alpha"))
    run_pipeline(config(tmp_path, FakeLauncher(), run_id="beta"))
    root = tmp_path / "vlam"
    assert sorted(p.name for p in root.iterdir()) == ["alpha", "beta"]
    for run in ("alpha", "beta"):
        assert {p.name for p in (root / run).iterdir()} <= {"checkpoints", "datasets", "rounds"}
        assert (root / run / "datasets").is_dir() and (root / run / "checkpoints").is_dir()
    a = {p.relative_to(root / "alpha") for p in (root / "alpha").rglob("*")}
    b = {p.relative_to(root / "beta") for p in (root / "beta").rglob("*")}
    assert a == b  # the same layout, in two disjoint trees
    cfg = config(tmp_path, FakeLauncher(), run_id="alpha")
    assert (cfg.checkpoints_dir, cfg.datasets_dir, cfg.rounds_dir) == (root / "alpha" / "checkpoints", root / "alpha" / "datasets", root / "alpha" / "rounds")


@pytest.mark.parametrize("bad", ["../escape", "a/b", "", "-lead", ".hidden", "x" * 65])
def test_run_id_cannot_climb_out_of_the_root(tmp_path: Path, bad: str) -> None:
    with pytest.raises(ValueError, match="run_id"):
        config(tmp_path, FakeLauncher(), run_id=bad)
    with pytest.raises(ValueError, match="40 hex"):
        config(tmp_path, FakeLauncher(), data_revision="main")


def test_training_failure_and_a_torn_export_write_no_marker_and_a_rerun_recovers(tmp_path: Path) -> None:
    with pytest.raises(StageFailed, match="exited 3"):
        run_pipeline(config(tmp_path, FakeLauncher(train_code=3)))
    with pytest.raises(StageFailed, match="not a finished export"):
        run_pipeline(config(tmp_path, FakeLauncher(write_adapter_files=False)))
    assert not list((tmp_path / "vlam").rglob("vlam_train_done.json"))
    results = run_pipeline(config(tmp_path, FakeLauncher()))
    assert results[0].status == "trained"


def test_a_failed_merge_never_retrains_it_merges_the_verified_adapter(tmp_path: Path) -> None:
    broken = FakeLauncher(merge_code=9)
    with pytest.raises(StageFailed, match="merge exited 9"):
        run_pipeline(config(tmp_path, broken))
    assert len(broken.trains) == 1
    healthy = FakeLauncher()
    results = run_pipeline(config(tmp_path, healthy))
    assert results[0].status == "merged_only" and [m for m, _, _ in healthy.trains] == ["preference/smpo"]


def test_a_merged_directory_is_proven_by_a_live_tree_hash_without_its_marker(tmp_path: Path) -> None:
    results = run_pipeline(config(tmp_path, FakeLauncher()))
    merged = Path(str(results[0].merged_dir))
    marker = json.loads((merged / "vlam_merge.json").read_text())
    assert marker["merged_tree_sha256"] == tree_sha256(merged, exclude={"vlam_merge.json"})
    assert marker["merged_tree_sha256"] != tree_sha256(merged)
    (merged / "tokenizer.json").write_text('{"changed": true}')
    with pytest.raises(StageCorrupt, match="does not match"):
        run_pipeline(config(tmp_path, FakeLauncher()))
    (merged / "tokenizer.json").write_text("{}")
    (merged / "stray.txt").write_text("extra file")
    with pytest.raises(StageCorrupt):
        run_pipeline(config(tmp_path, FakeLauncher()))


def test_a_changed_dataset_snapshot_is_a_corruption_never_silently_reused(tmp_path: Path) -> None:
    run_pipeline(config(tmp_path, FakeLauncher()))
    snapshot = next(p for p in (tmp_path / "vlam" / "default" / "datasets").iterdir() if p.is_dir())
    (snapshot / "train.arrow").write_bytes(b"tampered")
    with pytest.raises(StageCorrupt, match="differs from its record"):
        run_pipeline(config(tmp_path, FakeLauncher()))


def test_on_write_runs_at_every_durable_boundary(tmp_path: Path) -> None:
    calls: list[int] = []
    run_pipeline(config(tmp_path, FakeLauncher(), on_write=lambda: calls.append(1)))
    assert len(calls) == 2 * 3  # per stage: dataset snapshot, training done marker, merged directory


def test_extra_overrides_reach_the_launcher_and_change_the_stage_identity(tmp_path: Path) -> None:
    plain, smoke = FakeLauncher(), FakeLauncher()
    run_pipeline(config(tmp_path, plain, run_id="plain"))
    run_pipeline(config(tmp_path, smoke, run_id="smoke", extra_overrides={"max_steps": 20}))
    assert smoke.trains[0][2]["max_steps"] == 20 and "max_steps" not in plain.trains[0][2]
    assert smoke.trains[0][1].name != plain.trains[0][1].name


# ---- recovery: the four cases, checked against Halo's own guard ---------------------------------------------------------


def resolved_for(tmp_path: Path, stage_index: int = 0) -> tuple[_Resolved, str, PipelineConfig]:
    cfg = config(tmp_path, FakeLauncher())
    stage = [s for s in pipeline._PIPELINE if isinstance(s, pipeline._TrainStage)][stage_index]
    binding = pipeline._bind_hub(stage.dataset_config, cfg)
    resolved = pipeline._resolve(stage, cfg, binding, {})
    resolved.run_dir.parent.mkdir(parents=True, exist_ok=True)
    return resolved, "t" * 64, cfg


def mark_done(resolved: _Resolved, tree: str) -> None:
    proof = _prove_adapter(resolved.run_dir)
    done = pipeline._TrainDone(
        stage_digest=resolved.inputs.digest(), adapter_subdir=".", adapter_files=proof.files, adapter_sha256=proof.sha256,
        adapter_tensors=proof.tensors, dataset_tree_sha256=tree,
    )
    (resolved.run_dir / "vlam_train_done.json").write_text(done.model_dump_json())


def test_recover_case_fresh_for_absent_empty_and_halo_ignored_directories(tmp_path: Path) -> None:
    resolved, tree, _ = resolved_for(tmp_path)
    assert halo_accepts(resolved.run_dir) and _recover(resolved, tree) == "fresh"
    resolved.run_dir.mkdir()
    assert halo_accepts(resolved.run_dir) and _recover(resolved, tree) == "fresh"
    (resolved.run_dir / "log").mkdir()
    (resolved.run_dir / "log" / "run.log").write_text("tee")
    (resolved.run_dir / "_halo_run_plan.json").write_text("{}")
    (resolved.run_dir / ".halo_fs_probe_abc").write_text("")
    assert halo_accepts(resolved.run_dir) and _recover(resolved, tree) == "fresh"
    assert resolved.run_dir.exists()  # nothing was moved


def test_recover_case_verified_marker_returns_the_adapter_to_merge_not_a_relaunch(tmp_path: Path) -> None:
    resolved, tree, _ = resolved_for(tmp_path)
    write_adapter(resolved.run_dir)
    assert not halo_accepts(resolved.run_dir)  # Halo would refuse this directory: a bare export is not a fresh start
    mark_done(resolved, tree)
    verified = _recover(resolved, tree)
    assert isinstance(verified, pipeline._VerifiedAdapter) and verified.directory == resolved.run_dir
    assert verified.proof.tensors == 1 and verified.proof.files == ("adapter_config.json", "adapter_model.safetensors", "training_provenance.json")
    assert _recover(resolved, "other" * 12 + "tree") == "fresh"  # a marker for another dataset tree proves nothing
    assert not resolved.run_dir.exists()


def test_recover_case_resume_when_a_step_directory_is_complete(tmp_path: Path) -> None:
    resolved, tree, _ = resolved_for(tmp_path)
    step = resolved.run_dir / "checkpoint-50"
    step.mkdir(parents=True)
    (step / halo_trainer_state_name()).write_text("{}")
    (resolved.run_dir / "checkpoint-100").mkdir()  # newer and incomplete: Halo moves it aside itself
    assert not halo_accepts(resolved.run_dir)
    assert _recover(resolved, tree) == "resume"
    assert (resolved.run_dir / "checkpoint-100").exists()


@pytest.mark.parametrize("debris", ["torn_step", "bare_root_export", "stray_file", "tampered_marker"])
def test_recover_case_quarantine_moves_the_whole_directory_to_a_sibling_outside_output_dir(tmp_path: Path, debris: str) -> None:
    resolved, tree, _ = resolved_for(tmp_path)
    run_dir = resolved.run_dir
    run_dir.mkdir()
    if debris == "torn_step":
        (run_dir / "checkpoint-5").mkdir()
        (run_dir / "checkpoint-5" / "optimizer.pt").write_bytes(b"x")
    elif debris == "bare_root_export":
        write_adapter(run_dir)
    elif debris == "stray_file":
        (run_dir / "notes.txt").write_text("x")
    else:
        write_adapter(run_dir)
        mark_done(resolved, tree)
        (run_dir / "adapter_model.safetensors").write_bytes(b"corrupted after the marker")
    assert not halo_accepts(run_dir)
    assert _recover(resolved, tree) == "fresh"
    assert not run_dir.exists() and halo_accepts(run_dir)
    (moved,) = list(run_dir.parent.glob(f"{run_dir.name}.quarantine-*"))
    assert moved.is_dir() and any(moved.iterdir())
    assert moved.parent == run_dir.parent and run_dir not in moved.parents


# ---- adapter proofs ----------------------------------------------------------------------------------------------------


def test_prove_adapter_accepts_a_real_lora_export_with_the_real_reader(tmp_path: Path) -> None:
    write_adapter(tmp_path)
    proof = _prove_adapter(tmp_path)
    assert proof.tensors == 1 and len(proof.sha256) == 64
    assert proof.sha256 == framed_sha256({n: tmp_path / n for n in proof.files})
    changed = tmp_path / "training_provenance.json"
    changed.write_text('{"x": 1}')
    assert _prove_adapter(tmp_path).sha256 != proof.sha256


def test_safetensors_names_come_from_the_installed_reader_when_present(tmp_path: Path) -> None:
    write_adapter(tmp_path)
    if importlib.util.find_spec("safetensors") is None:
        pytest.skip("safetensors is not installed")
    assert pipeline._safetensors_names(tmp_path / "adapter_model.safetensors") == ("base_model.model.layers.0.lora_A.weight",)
    saver = importlib.import_module("safetensors.numpy")
    saver.save_file({"lora_B.weight": np.zeros((2, 2), dtype=np.float32)}, str(tmp_path / "real.safetensors"))
    assert pipeline._safetensors_names(tmp_path / "real.safetensors") == ("lora_B.weight",)


@pytest.mark.parametrize(
    "case", ["no_config", "no_weights", "config_not_object", "no_peft_type", "no_lora_tensor", "truncated", "bad_header", "hole", "not_json"]
)
def test_prove_adapter_rejects_every_unfinished_export(tmp_path: Path, case: str) -> None:
    write_adapter(tmp_path, lora=case != "no_lora_tensor", peft_type=None if case == "no_peft_type" else "LORA")
    config_file, weights = tmp_path / "adapter_config.json", tmp_path / "adapter_model.safetensors"
    if case == "no_config":
        config_file.unlink()
    elif case == "no_weights":
        weights.unlink()
    elif case == "config_not_object":
        config_file.write_text("[1]")
    elif case == "not_json":
        config_file.write_text("{not json")
    elif case == "truncated":
        weights.write_bytes(weights.read_bytes()[:-3])
    elif case == "bad_header":
        weights.write_bytes(b"\xff" * 64)
    elif case == "hole":
        raw = weights.read_bytes()
        weights.write_bytes(raw + b"\x00" * 8)
    with pytest.raises(AdapterInvalid):
        _prove_adapter(tmp_path)


def test_the_pure_fallback_reader_enforces_the_same_format(tmp_path: Path) -> None:
    write_adapter(tmp_path)
    weights = tmp_path / "adapter_model.safetensors"
    assert pipeline._exact_safetensors_names(weights) == ("base_model.model.layers.0.lora_A.weight",)
    weights.write_bytes(weights.read_bytes() + b"\x00")
    with pytest.raises(AdapterInvalid, match="end of the file"):
        pipeline._exact_safetensors_names(weights)
    write_safetensors(weights, {"a": np.ones(3)})
    raw = bytearray(weights.read_bytes())
    weights.write_bytes(bytes(raw[:-4]))
    with pytest.raises(AdapterInvalid):
        pipeline._exact_safetensors_names(weights)


def test_train_done_refuses_an_adapter_directory_that_climbs_out_of_the_run(tmp_path: Path) -> None:
    for bad in ("../x", "/abs", "a/../b", "a\\b"):
        with pytest.raises(ValueError, match="adapter_subdir"):
            pipeline._TrainDone(stage_digest="s", adapter_subdir=bad, adapter_files=("a",), adapter_sha256="x", adapter_tensors=1, dataset_tree_sha256="t")


# ---- lazy REMINE ---------------------------------------------------------------------------------------------------------


def _round(tmp_path: Path, tag: str) -> RoundManifest:
    rounds = tmp_path / "vlam" / "default" / "rounds" / "r"
    (rounds / "dataset").mkdir(parents=True, exist_ok=True)
    (rounds / "dataset" / "mined.arrow").write_bytes(tag.encode())
    leaf = lineage_node("phrase_bank", f"bank://{tag}", payload_sha256="0" * 64)
    root = lineage_node("round", f"round://{tag}", parents=[leaf], payload_sha256=tree_sha256(rounds / "dataset"))
    return RoundManifest(
        spec_digest="r", n_items=1, n_pairs_before_filters=1, n_over_length=0, n_pairs=1, n_validation_pairs=1,
        dataset_tree_sha256=tree_sha256(rounds / "dataset"), lineage=CorpusManifest(root_id=root.node_id, nodes=(leaf, root)),
    )


def test_remine_is_lazy_and_trains_smpo_on_exactly_the_mined_round(tmp_path: Path) -> None:
    hub, launcher = FakeHub(), FakeLauncher()
    seen: list[tuple[int, Path, Path]] = []

    def miner(round_no: int, model_dir: Path, rounds_root: Path) -> RoundManifest:
        seen.append((round_no, model_dir, rounds_root))
        assert (model_dir / "vlam_merge.json").is_file()  # the SFT merge was published before mining started
        assert [c for c, _ in hub.snapshots] == ["sft"]  # smpo_r1 was never read from the Hub, and not before mining
        return _round(tmp_path, "mined")

    results = run_pipeline(config(tmp_path, launcher, hub=hub, miner=miner, remine=True))
    assert [r.status for r in results] == ["trained", "mined", "trained"]
    assert [c for c, _ in hub.snapshots] == ["sft"]
    assert seen[0][0] == 1 and seen[0][2] == tmp_path / "vlam" / "default" / "rounds"
    smpo_config = launcher.trains[1][1].read_text()
    assert "dataset: " + str(tmp_path / "vlam" / "default" / "rounds" / "r" / "dataset") in smpo_config
    assert results[1].dataset_revision is not None and len(results[1].dataset_revision) == 64


def test_without_remine_the_miner_is_never_called_and_remine_needs_one(tmp_path: Path) -> None:
    def miner(round_no: int, model_dir: Path, rounds_root: Path) -> RoundManifest:
        raise AssertionError("mining must not run without REMINE")

    results = run_pipeline(config(tmp_path, FakeLauncher(), miner=miner))
    assert results[1].status == "mine_skipped"
    with pytest.raises(ValueError, match="needs a Miner"):
        run_pipeline(config(tmp_path / "other", FakeLauncher(), remine=True))


def test_a_mined_dataset_that_changed_on_disk_is_refused(tmp_path: Path) -> None:
    def miner(round_no: int, model_dir: Path, rounds_root: Path) -> RoundManifest:
        manifest = _round(tmp_path, "mined")
        (rounds_root / "r" / "dataset" / "mined.arrow").write_bytes(b"swapped after the manifest")
        return manifest

    with pytest.raises(StageCorrupt, match="mined dataset"):
        run_pipeline(config(tmp_path, FakeLauncher(), miner=miner, remine=True))


def test_a_smpo_stage_without_its_parent_is_refused(tmp_path: Path) -> None:
    cfg = config(tmp_path, FakeLauncher())
    smpo = [s for s in pipeline._PIPELINE if isinstance(s, pipeline._TrainStage)][1]
    with pytest.raises(ParentNotMerged):
        pipeline._resolve(smpo, cfg, pipeline._bind_hub(smpo.dataset_config, cfg), {})


# ---- pins ----------------------------------------------------------------------------------------------------------------


def test_pins_must_exist_and_cover_the_configs_a_run_binds(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "vlam_security").mkdir(parents=True)
    cfg = PipelineConfig(repo_root=repo, root=tmp_path / "r", hub=FakeHub(), launcher=FakeLauncher())
    with pytest.raises(PinProblem, match="does not exist"):
        run_pipeline(cfg)
    write_dataset_pins(repo, REVISION, {"sft": MANIFEST_ROOT})
    with pytest.raises(PinProblem, match="smpo_r1"):
        run_pipeline(cfg)
    pins = write_dataset_pins(repo, "e" * 40, {"smpo_r1": "f" * 64})
    assert pins.revision == "e" * 40 and dict(pins.manifests) == {"sft": MANIFEST_ROOT, "smpo_r1": "f" * 64}


def test_a_hub_manifest_root_that_differs_from_the_pin_is_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "vlam_security").mkdir(parents=True)
    write_dataset_pins(repo, REVISION, {"sft": "0" * 64, "smpo_r1": MANIFEST_ROOT})
    cfg = PipelineConfig(repo_root=repo, root=tmp_path / "r", hub=FakeHub(), launcher=FakeLauncher())
    with pytest.raises(PinProblem, match="differs from the pinned one"):
        pipeline._bind_hub("sft", cfg)
    assert lineage_path("sft") == "lineage/sft.json"


# ---- locks and launchers --------------------------------------------------------------------------------------------------


def test_a_stage_holds_an_flock_so_a_second_run_waits_or_times_out(tmp_path: Path) -> None:
    run_pipeline(config(tmp_path, FakeLauncher()))
    (lock,) = list((tmp_path / "vlam" / "default" / "checkpoints").glob("sft-ministral3-8b-*.lock"))
    with file_lock(lock):
        with pytest.raises(LockTimeout):
            run_pipeline(config(tmp_path, FakeLauncher(), lock_timeout_seconds=0.2))
    assert run_pipeline(config(tmp_path, FakeLauncher(), lock_timeout_seconds=0.2))[0].status == "skipped"


def test_halo_cli_launcher_builds_absolute_halo_commands(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_run(command: list[str], check: bool) -> subprocess.CompletedProcess[str]:
        commands.append(command)
        return subprocess.CompletedProcess(command, 7)

    monkeypatch.setattr(subprocess, "run", fake_run)
    launcher = HaloCliLauncher()
    assert launcher.train("sft", tmp_path / "c.yaml", {"output_dir": "/x", "report_to": "none"}, tmp_path) == 7
    assert commands[0] == ["halo", "launch", "sft", str(tmp_path / "c.yaml"), "-n", "1", "--root", str(tmp_path), "--output_dir=/x", "--report_to=none"]
    assert launcher.merge(tmp_path / "a", tmp_path / "m", base_revision=REVISION) == 7
    assert commands[1] == ["halo", "run", "merge-peft-adapters", "--adapter_dir", str(tmp_path / "a"), "--output_dir", str(tmp_path / "m"), "--base_revision", REVISION]


def test_white_halo_launcher_uses_the_whitehalo_api() -> None:
    calls: list[tuple[str, object]] = []
    wh = types.ModuleType("whitehalo")

    def result(code: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(returncode=code)

    def sft(config_file: object, *, nproc: int, overrides: list[object], dry_run: bool) -> types.SimpleNamespace:
        calls.append(("sft", (config_file, nproc, overrides, dry_run)))
        return result(0)

    def smpo(config_file: object, *, nproc: int, overrides: list[object], dry_run: bool) -> types.SimpleNamespace:
        calls.append(("smpo", config_file))
        return result(4)

    def run_tool(request: object) -> types.SimpleNamespace:
        calls.append(("run", request))
        return result(5)

    wh.__dict__.update(
        sft=sft, smpo=smpo, config_file=lambda p: ("file", str(p)), override=lambda k, v: (k, v), tool=lambda n: ("tool", n),
        RunRequest=lambda **kw: kw, run=run_tool,
    )
    launcher = WhiteHaloLauncher(wh)
    assert launcher.train("sft", Path("/c.yaml"), {"output_dir": "/o"}, Path("/r")) == 0
    assert calls[0] == ("sft", (("file", "/c.yaml"), 1, [("output_dir", "/o")], False))
    assert launcher.train("preference/smpo", Path("/c.yaml"), {}, Path("/r")) == 4
    assert launcher.merge(Path("/a"), Path("/m"), base_revision=REVISION) == 5
    request = calls[-1][1]
    assert isinstance(request, dict) and request["tool"] == ("tool", "merge-peft-adapters")
    assert request["args"] == ("--adapter_dir", "/a", "--output_dir", "/m", "--base_revision", REVISION)


def test_train_sh_is_the_four_line_wrapper_that_render_train_sh_returns() -> None:
    text = (ROOT / "vlam_security" / "train.sh").read_text(encoding="utf-8")
    assert text == pipeline.render_train_sh() and len(text.splitlines()) == 4
    assert "python -m vlam_security.cli run-pipeline" in text and pipeline.TRAIN_SH_PATH == "vlam_security/train.sh"
