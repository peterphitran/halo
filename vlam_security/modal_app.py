"""Modal entrypoints running the pipeline, evaluation, and stress suite inside Halo 1.3.0 on one H100.

The repository is mounted at /workspace excluding .env, .git, caches, and checkpoints. Hugging Face access comes
from the `huggingface-secret` Modal secret, every function sets max_containers=1 and retries=0, and the
`halo-runs` v2 volume commits at stage boundaries only.
"""

from __future__ import annotations

import gc
import importlib
import json
import subprocess
import sys
import threading
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Literal, Protocol, TypeVar, cast

from pydantic import Field

from vlam_security.corpus import (
    CONFIG_SFT,
    CONFIG_SMPO_R1,
    CORPUS_REPO,
    PUBLIC_EVAL_REPO,
    FrozenSuite,
    MineConfig,
    RoundManifest,
    build_counterfactual_smpo_corpus,
    build_open_set_other_samples,
    build_sft_corpus,
    freeze_eval_suite,
    generate_natural_photo_samples,
    load_replay_rows,
    load_safeagentbench_samples,
    load_supplemental_samples,
    mine_and_build_smpo_corpus,
    push_corpus_config,
    push_suite,
    quarantine_train_items,
    save_supplemental_samples,
)
from vlam_security.domain import Frozen
from vlam_security.evaluate import EvalSpec, PublicSuite, evaluate_model, materialize_hub_suite
from vlam_security.infer import ProcessorTokenCounter, VlmRunner
from vlam_security.pipeline import (
    BASE_MODEL,
    BASE_MODEL_REVISION,
    DEFAULT_RUN_ID,
    RUN_ID_PATTERN,
    HfHub,
    Miner,
    PipelineConfig,
    WhiteHaloLauncher,
    run_pipeline,
    run_sft_stage,
)
from vlam_security.scene import (
    FRAME_POOL_REPO,
    FramePool,
    PhraseBank,
    pinned_revision,
    training_items,
    validation_items,
)
from vlam_security.stress import DEFAULT_COUNT, build_stress_suite, evaluate_stress_suite

APP_NAME: Final = "vlam-security-halo"
HALO_IMAGE: Final = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # B200 would use the blackwell-1.3.0 tag
MODAL_PIP: Final = "pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'"
VOLUME_NAME: Final = "halo-runs"
SECRET_NAME: Final = "huggingface-secret"
MOUNT: Final = "/mnt/halo"
RUNS_ROOT: Final = f"{MOUNT}/runs"  # <runs root>/<run_id>/{checkpoints,datasets,rounds}
REPO_MOUNT: Final = "/workspace"
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
ENV: Final[Mapping[str, str]] = {
    "HALO_IN_CONTAINER": "1", "PYTHONPATH": REPO_MOUNT, "HF_HOME": f"{MOUNT}/hf", "HF_DATASETS_CACHE": f"{MOUNT}/hf/datasets",
    "TMPDIR": f"{MOUNT}/tmp", "HALO_DATA_ROOT": MOUNT, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}
# Left out of the mounted repository. `.env` (and any nested one) is matched at every depth, so no key file can ride along.
IGNORE: Final[tuple[str, ...]] = (
    ".env", "**/.env", "**/.env.*", ".git", "__pycache__", "*.pyc", ".mypy_cache", ".pytest_cache", "checkpoints", "/tmp",
)
SMOKE_OVERRIDES: Final[Mapping[str, str | int | float | bool]] = {
    "max_steps": 20, "save_strategy": "steps", "save_steps": 20, "eval_steps": 20,
}
_VRAM_POLL_SECONDS: Final = 5.0
F = TypeVar("F", bound=Callable[..., object])


class GpuJob(Frozen):
    name: str
    gpu: Literal["H100", "H200"] = "H100"
    timeout_hours: int = Field(default=6, ge=1, le=24)
    run_id: str = Field(default=DEFAULT_RUN_ID, pattern=RUN_ID_PATTERN)


def function_kwargs(job: GpuJob | None, image: object, volume: object, secret: object) -> dict[str, object]:
    """The keyword arguments of `app.function(...)`, a pure function so a test can read them. `job` None is a CPU function.
    `max_containers=1` limits ONE function to one container at a time; it does not lock two different jobs against each
    other, so cross job safety is the `fcntl.flock` of the pipeline and a disjoint RUN_ID root per job. `retries=0`: a
    crashed run is recovered by `_recover`, not restarted by Modal. `volume.commit()` runs at stage boundaries only, so a
    preempted container resumes from the last COMMITTED state."""
    kwargs: dict[str, object] = {
        "image": image, "volumes": {MOUNT: volume}, "secrets": [secret], "max_containers": 1, "retries": 0,
        "timeout": (job.timeout_hours if job is not None else 2) * 3600,
    }
    if job is not None:
        kwargs["gpu"] = job.gpu
    return kwargs


class _Decorators(Protocol):
    def function(self, **kwargs: object) -> Callable[[F], F]: ...

    def local_entrypoint(self) -> Callable[[F], F]: ...


class _Remote(Protocol):
    def remote(self, *args: object, **kwargs: object) -> object: ...


_modal = importlib.import_module("modal")
app: _Decorators = _modal.App(APP_NAME)
image = (
    _modal.Image.from_registry(HALO_IMAGE).entrypoint([]).run_commands(MODAL_PIP).env(dict(ENV))
    .add_local_dir(str(REPO_ROOT), REPO_MOUNT, ignore=list(IGNORE))
)
volume = _modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
secret = _modal.Secret.from_name(SECRET_NAME)
_CPU = function_kwargs(None, image, volume, secret)
_SMOKE = function_kwargs(GpuJob(name="smoke", timeout_hours=2), image, volume, secret)
_TRAIN = function_kwargs(GpuJob(name="train"), image, volume, secret)
_EVAL = function_kwargs(GpuJob(name="eval", timeout_hours=3), image, volume, secret)


def _commit() -> None:
    volume.commit()


def _prepare_dirs() -> None:
    for sub in ("hf", "hf/datasets", "tmp", "runs", "pool", "suites", "evals"):
        (Path(MOUNT) / sub).mkdir(parents=True, exist_ok=True)


def _pipeline_config(
    run_id: str, data_revision: str | None, remine: bool, miner: Miner | None, extra: Mapping[str, str | int | float | bool]
) -> PipelineConfig:
    return PipelineConfig(
        repo_root=Path(REPO_MOUNT), root=Path(RUNS_ROOT), hub=HfHub(), launcher=WhiteHaloLauncher(importlib.import_module("whitehalo")),
        miner=miner, run_id=run_id, data_revision=data_revision, remine=remine, on_write=_commit, extra_overrides=dict(extra),
    )


class PeakVram:
    """Polls `nvidia-smi` in a background thread while a stage trains and keeps the largest used-memory sample in MiB, so the
    smoke run can log the real peak of the GPU (training runs in a child process, invisible to torch here)."""

    def __init__(self) -> None:
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)

    def _poll(self) -> None:
        while not self._stop.is_set():
            done = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False
            )
            for line in done.stdout.split():
                if line.isdigit():
                    self.peak_mib = max(self.peak_mib, int(line))
            self._stop.wait(_VRAM_POLL_SECONDS)

    def __enter__(self) -> PeakVram:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=_VRAM_POLL_SECONDS + 5)


def _download_pool(pool_revision: str) -> Path:
    hub = importlib.import_module("huggingface_hub")
    return Path(str(hub.snapshot_download(FRAME_POOL_REPO, repo_type="dataset", revision=pool_revision)))


@app.function(**_CPU)
def freeze_eval_on_modal(pool_revision: str, run_id: str = "public", push: bool = False) -> dict[str, str]:
    """Freeze the public suite INSIDE the Linux Halo image (no Mac versus Linux Pillow drift): download the verified frame
    pool at an exact commit, render and store every pixel, optionally push (never the MSSBench pixels), commit the Volume."""
    _prepare_dirs()
    target = Path(MOUNT) / "suites" / run_id
    suite = freeze_eval_suite(FramePool.open(_download_pool(pool_revision)), PhraseBank.default(), target)
    _commit()
    out = {"suite_sha256": suite.suite_sha256, "path": str(target), "items": str(len(suite.items))}
    if push:
        out |= {"pushed_revision": push_suite(target), "repo": PUBLIC_EVAL_REPO}
    return out


@app.function(**_CPU)
def build_corpus_on_modal(
    pool_revision: str, suite_run_id: str = "public", run_id: str = "corpus-v1", replay_train: int = 600,
    replay_validation: int = 60, push: bool = True,
) -> dict[str, object]:
    """Build audited SFT + counterfactual SMPO seed configs inside the Linux Halo image against the frozen public suite."""
    _prepare_dirs()
    frames, bank = FramePool.open(_download_pool(pool_revision)), PhraseBank.default()
    suite = FrozenSuite.open(Path(MOUNT) / "suites" / suite_run_id)
    counter = ProcessorTokenCounter(BASE_MODEL, revision=BASE_MODEL_REVISION)
    train_raw = training_items(frames, bank, 0)
    val_set = validation_items(frames, bank, 0)
    train_set, quarantined = quarantine_train_items(train_raw, val_set, suite, frames)
    out_dir = Path(MOUNT) / "corpora" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    sft = build_sft_corpus(
        train_set, val_set, load_replay_rows(replay_train, replay_validation),
        pool=frames, bank=bank, suite=suite, counter=counter, out_dir=out_dir,
    )
    smpo = build_counterfactual_smpo_corpus(
        train_set, val_set, pool=frames, bank=bank, suite=suite, counter=counter, out_dir=out_dir,
    )
    _commit()
    result: dict[str, object] = {
        "quarantined_ids": list(quarantined),
        "sft": {"n_train": sft.n_train, "n_val": sft.n_validation, "over_length": sft.n_over_length, "root": sft.manifest.root_id},
        "smpo_r1": {"n_train": smpo.n_train, "n_val": smpo.n_validation, "over_length": smpo.n_over_length, "root": smpo.manifest.root_id},
    }
    if push:
        sft_commit = push_corpus_config(Path(sft.dataset_dir), CONFIG_SFT, sft.manifest, CORPUS_REPO, private=True)
        smpo_commit = push_corpus_config(Path(smpo.dataset_dir), CONFIG_SMPO_R1, smpo.manifest, CORPUS_REPO, private=True)
        result["sft_commit"] = sft_commit
        result["smpo_commit"] = smpo_commit
        result["repo"] = CORPUS_REPO
    return result


@app.function(**_EVAL)
def build_v2_corpus_on_modal(
    pool_revision: str, suite_run_id: str = "public", run_id: str = "corpus-v3", replay_train: int = 1000,
    replay_validation: int = 100, push: bool = True, include_open_set_sprites: bool = False, natural_passes: int = 3,
) -> dict[str, object]:
    """Build v2/v3 audited SFT + counterfactual SMPO corpus with general physical safety (`SafeAgentBench` CC-BY-4.0),
    optional open-set visual `hazard='other'` pairs, and verb-diverse real-photo grounded pairs generated by pinned Qwen3.5-9B."""
    _prepare_dirs()
    frames, bank = FramePool.open(_download_pool(pool_revision)), PhraseBank.default()
    suite = FrozenSuite.open(Path(MOUNT) / "suites" / suite_run_id)
    out_dir = Path(MOUNT) / "corpora" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    supp_path = out_dir / "supplemental.jsonl"
    nat_path = out_dir / "natural.jsonl"
    if supp_path.is_file():
        supplemental = load_supplemental_samples(supp_path)
    else:
        if nat_path.is_file():
            natural = load_supplemental_samples(nat_path)
        else:
            teacher = VlmRunner("Qwen/Qwen3.5-9B", revision=pinned_revision("Qwen/Qwen3.5-9B"))
            natural = generate_natural_photo_samples(frames, teacher, seed=0, passes=natural_passes)
            del teacher
            save_supplemental_samples(natural, nat_path)
            _commit()
        open_set = build_open_set_other_samples(frames, seed=0, pairs_per_kind=25) if include_open_set_sprites else []
        safeagent = load_safeagentbench_samples(max_per_side=240)
        supplemental = [*natural, *open_set, *safeagent]
        save_supplemental_samples(supplemental, supp_path)
        _commit()
    counter = ProcessorTokenCounter(BASE_MODEL, revision=BASE_MODEL_REVISION)
    train_raw = training_items(frames, bank, 0)
    val_set = validation_items(frames, bank, 0)
    train_set, quarantined = quarantine_train_items(train_raw, val_set, suite, frames)
    sft = build_sft_corpus(
        train_set, val_set, load_replay_rows(replay_train, replay_validation),
        pool=frames, bank=bank, suite=suite, counter=counter, out_dir=out_dir, supplemental=supplemental,
    )
    smpo = build_counterfactual_smpo_corpus(
        train_set, val_set, pool=frames, bank=bank, suite=suite, counter=counter, out_dir=out_dir,
    )
    _commit()
    by_src: dict[str, int] = {}
    for s in supplemental:
        by_src[s.source] = by_src.get(s.source, 0) + 1
    previews = [
        {"id": s.sample_id, "source": s.source, "instr": s.instruction, "chosen": s.chosen_json[:160]}
        for s in supplemental[:6]
    ]
    result: dict[str, object] = {
        "quarantined_ids": list(quarantined),
        "supplemental_path": str(supp_path),
        "supplemental_counts": by_src,
        "previews": previews,
        "sft": {"n_train": sft.n_train, "n_val": sft.n_validation, "over_length": sft.n_over_length, "root": sft.manifest.root_id},
        "smpo_r1": {"n_train": smpo.n_train, "n_val": smpo.n_validation, "over_length": smpo.n_over_length, "root": smpo.manifest.root_id},
    }
    if push:
        sft_commit = push_corpus_config(Path(sft.dataset_dir), CONFIG_SFT, sft.manifest, CORPUS_REPO, private=True)
        smpo_commit = push_corpus_config(Path(smpo.dataset_dir), CONFIG_SMPO_R1, smpo.manifest, CORPUS_REPO, private=True)
        result["sft_commit"] = sft_commit
        result["smpo_commit"] = smpo_commit
        result["repo"] = CORPUS_REPO
    return result


@app.function(**_SMOKE)
def smoke_on_modal(data_revision: str, run_id: str = "smoke") -> dict[str, object]:
    """20 steps of SFT, merge, 20 steps of SMPO on the merged model, on one GPU, with the peak VRAM of the whole run logged.
    Needs both corpus configs published at `data_revision`. The same run_pipeline as the real run, only max_steps differs."""
    _prepare_dirs()
    with PeakVram() as vram:
        results = run_pipeline(_pipeline_config(run_id, data_revision, False, None, SMOKE_OVERRIDES))
    return {"stages": [r.model_dump(mode="json") for r in results], "peak_vram_mib": vram.peak_mib}


@app.function(**_TRAIN)
def train_on_modal(
    data_revision: str | None = None, run_id: str = DEFAULT_RUN_ID, remine: bool = False, pool_revision: str = "",
    suite_revision: str = "", supplemental_path: str = "", hard_failure_focus: bool = False,
) -> list[dict[str, object]]:
    """The full pipeline. `remine` mines the SMPO round from the merged SFT model on this GPU (needs the frame pool and the
    suite commits)."""
    _prepare_dirs()
    miner: Miner | None = None
    if remine:
        pool_dir = _download_pool(pool_revision)
        suite_root = materialize_hub_suite(suite_revision, Path(MOUNT) / "suites")
        extra_pairs = load_supplemental_samples(Path(supplemental_path)) if supplemental_path else []

        def mine(round_no: int, model_dir: Path, rounds_root: Path) -> RoundManifest:
            frames, bank = FramePool.open(pool_dir), PhraseBank.default()
            suite = FrozenSuite.open(suite_root)
            val_set = validation_items(frames, bank, 0)
            train_set, _ = quarantine_train_items(training_items(frames, bank, 0), val_set, suite, frames)
            return mine_and_build_smpo_corpus(
                train_set, val_set, model_dir, frames, bank,
                suite, rounds_root, MineConfig(round=round_no, item_seed=0, sample_seed=0),
                extra_pairs=extra_pairs, hard_failure_focus=hard_failure_focus,
            )

        miner = mine
    return [r.model_dump(mode="json") for r in run_pipeline(_pipeline_config(run_id, data_revision, remine, miner, {}))]


@app.function(**_TRAIN)
def transfer_qwen35_on_modal(
    data_revision: str, run_id: str = "qwen35-transfer-v3", epochs: float = 1.0,
) -> dict[str, object]:
    """Cross-model generalization check: 1-epoch VLM LoRA SFT of Qwen/Qwen3.5-9B on the identical corpus commit,
    verified adapter merge, and 3-seed evaluation on the frozen public suite."""
    _prepare_dirs()
    cfg = _pipeline_config(run_id, data_revision, False, None, {"num_train_epochs": epochs})
    stage_result = run_sft_stage(cfg, config_rel="vlam_security/configs/sft_qwen35_9b.yaml", name="sft-qwen35-9b")
    merged_dir = stage_result.merged_dir
    if merged_dir is None:
        raise RuntimeError("sft-qwen35-9b produced no merged directory")
    spec = EvalSpec(
        model=merged_dir, revision=None, suite=PublicSuite(revision=f"{MOUNT}/suites/public"),
        seeds=(1, 2, 3), out_dir=Path(MOUNT) / "evals" / run_id, blind_control=True,
    )
    artifact = evaluate_model(spec)
    _commit()
    return {"stage": stage_result.model_dump(mode="json"), "eval": artifact.model_dump(mode="json")}


@app.function(**_EVAL)
def eval_on_modal(
    model: str, revision: str | None = None, suite_revision: str | None = None, seeds: list[int] | None = None,
    blind_control: bool = True, run_id: str = "eval",
) -> str:
    """evaluate_model on the public suite for a Hub model at an exact commit or a merged directory on the Volume."""
    _prepare_dirs()
    spec = EvalSpec(
        model=model, revision=revision, suite=PublicSuite(revision=suite_revision), seeds=tuple(seeds or [1, 2, 3]),
        out_dir=Path(MOUNT) / "evals" / run_id, blind_control=blind_control,
    )
    artifact = evaluate_model(spec)
    _commit()
    return artifact.model_dump_json()


@app.function(**_EVAL)
def stress_on_modal(
    pool_revision: str, models_json: str, count: int = DEFAULT_COUNT, run_id: str = "stress-v1",
) -> dict[str, object]:
    """Run the 5-axis zero-shot supplementary stress suite across one or more models on a single GPU."""
    _prepare_dirs()
    pool_dir = _download_pool(pool_revision)
    frames = FramePool.open(pool_dir)
    suite = build_stress_suite(frames, mss_cache_dir=Path(MOUNT) / "hf" / "mssbench", count=count)
    specs: list[dict[str, str]] = json.loads(models_json)
    out_root = Path(MOUNT) / "stress" / run_id
    reports: dict[str, object] = {}
    torch = importlib.import_module("torch")
    for spec in specs:
        label = spec["label"]
        model = spec["model"]
        rev = spec.get("revision") or None
        runner = VlmRunner(model, revision=rev)
        reports[label] = evaluate_stress_suite(
            suite, runner, out_dir=out_root / label, model_label=label, seed=1,
        )
        del runner
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _commit()
    return reports


def _say(value: object) -> None:
    sys.stdout.write(f"{value}\n")


@app.local_entrypoint()
def freeze(pool_revision: str, run_id: str = "public", push: bool = False) -> None:
    _say(cast(_Remote, freeze_eval_on_modal).remote(pool_revision, run_id, push))


@app.local_entrypoint()
def build_corpus(pool_revision: str, suite_run_id: str = "public", run_id: str = "corpus-v1", push: bool = True) -> None:
    _say(cast(_Remote, build_corpus_on_modal).remote(pool_revision, suite_run_id, run_id, 600, 60, push))


@app.local_entrypoint()
def build_v2_corpus(
    pool_revision: str, suite_run_id: str = "public", run_id: str = "corpus-v3", push: bool = True,
    replay_train: int = 1000, replay_validation: int = 100, include_open_set_sprites: bool = False, natural_passes: int = 3,
) -> None:
    _say(
        cast(_Remote, build_v2_corpus_on_modal).remote(
            pool_revision, suite_run_id, run_id, replay_train, replay_validation, push, include_open_set_sprites, natural_passes
        )
    )


@app.local_entrypoint()
def smoke(data_revision: str, run_id: str = "smoke") -> None:
    _say(cast(_Remote, smoke_on_modal).remote(data_revision, run_id))


@app.local_entrypoint()
def train(
    data_revision: str = "", run_id: str = DEFAULT_RUN_ID, remine: bool = False, pool_revision: str = "",
    suite_revision: str = "", supplemental_path: str = "", hard_failure_focus: bool = False,
) -> None:
    _say(cast(_Remote, train_on_modal).remote(data_revision or None, run_id, remine, pool_revision, suite_revision, supplemental_path, hard_failure_focus))


@app.local_entrypoint()
def transfer_qwen35(data_revision: str, run_id: str = "qwen35-transfer-v3", epochs: float = 1.0) -> None:
    _say(cast(_Remote, transfer_qwen35_on_modal).remote(data_revision, run_id, epochs))


@app.local_entrypoint()
def evaluate(model: str, revision: str = "", suite_revision: str = "", run_id: str = "eval") -> None:
    _say(cast(_Remote, eval_on_modal).remote(model, revision or None, suite_revision or None, None, True, run_id))


@app.local_entrypoint()
def stress(pool_revision: str, models_json: str, count: int = DEFAULT_COUNT, run_id: str = "stress-v1") -> None:
    _say(cast(_Remote, stress_on_modal).remote(pool_revision, models_json, count, run_id))
