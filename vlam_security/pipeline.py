"""ONE deep `run_pipeline(cfg)`: SFT, merge, optional on-policy mining, SMPO, merge, with verified resume.

Callers see PipelineConfig, StageResult, run_pipeline, the Hub and Launcher seams and the launchers. The stage list,
bindings, markers, recovery and prepared configs are private plumbing. Imports `vlam_security.common` and
`vlam_security.corpus` only; `datasets`, `safetensors`, `peft`, `huggingface_hub` and `whitehalo` are loaded lazily.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import struct
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType, ModuleType
from typing import Final, Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vlam_security import common
from vlam_security.common import (
    compute_model_dir_sha256,
    file_lock,
    framed_sha256,
    publish_dir,
    set_aside,
    sha256_file,
    sha256_text,
    tree_sha256,
    write_text_atomic,
)
from vlam_security.corpus import (
    CONFIG_SFT,
    CONFIG_SMPO_R1,
    CORPUS_CONFIGS,
    CORPUS_REPO,
    RoundManifest,
    lineage_path,
    manifest_root_of,
    round_dataset_dir,
)

_SHA40: Final = r"^[0-9a-f]{40}$"
_SHA64: Final = r"^[0-9a-f]{64}$"
Scalar = str | int | float | bool
Method = Literal["sft", "preference/smpo"]
Miner = Callable[[int, Path, Path], RoundManifest]  # (round number, merged model dir, rounds root) to the committed round
BASE_MODEL: Final = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_MODEL_REVISION: Final = "fb3313d27dd71163eb24636a1845883489b542f2"
BASE_MODEL_PIN_SHA256: Final = sha256_text(f"hf://models/{BASE_MODEL}@{BASE_MODEL_REVISION}")
DATASET_REVISIONS_FILE: Final = "vlam_security/dataset_revisions.json"
DEFAULT_RUN_ID: Final = "default"
RUN_ID_PATTERN: Final = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
TRAIN_SH_PATH: Final = "vlam_security/train.sh"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _TrainStage(_Model):
    """Train, then merge. A stage is DONE when its published merged directory carries a verified marker whose inputs equal
    the live inputs, so merge is part of the stage and can be neither skipped, run twice nor reused stale."""

    kind: Literal["train"] = "train"
    method: Method
    config: str  # repo relative YAML under vlam_security/configs
    name: str
    dataset_config: str  # the config of CORPUS_REPO this stage trains on
    init_from: str | None = None  # `name` of an earlier train stage whose merged directory is model_name_or_path


class _MineStage(_Model):
    """Runs only when REMINE=1. Its mined round REPLACES the Hub binding of `push_config` for every LATER stage, so the SMPO
    stage trains on exactly the pairs just mined and never looks at a published smpo config."""

    kind: Literal["mine"] = "mine"
    round: int
    model: str  # `name` of the train stage whose merged directory feeds it
    push_config: str


_Stage = _TrainStage | _MineStage
_PIPELINE: Final[tuple[_Stage, ...]] = (
    _TrainStage(method="sft", config="vlam_security/configs/sft_ministral3_8b.yaml", name="sft-ministral3-8b", dataset_config=CONFIG_SFT),
    _MineStage(round=1, model="sft-ministral3-8b", push_config=CONFIG_SMPO_R1),
    _TrainStage(
        method="preference/smpo", config="vlam_security/configs/smpo_ministral3_8b_r1.yaml", name="smpo-ministral3-8b-r1",
        dataset_config=CONFIG_SMPO_R1, init_from="sft-ministral3-8b",
    ),
)


class DatasetPins(_Model):
    """The published state a retrain uses by default: ONE commit of CORPUS_REPO and, per config, the root_id of that config's
    CorpusManifest. A config that a REMINE=1 run mines may be absent: it is never read."""

    repo: str = CORPUS_REPO
    revision: str = Field(pattern=_SHA40)
    manifests: Mapping[str, str]

    @model_validator(mode="after")
    def _known(self) -> Self:
        if self.repo != CORPUS_REPO or not self.manifests or not set(self.manifests) <= set(CORPUS_CONFIGS):
            raise ValueError(f"pins are for configs of {CORPUS_REPO}: {list(CORPUS_CONFIGS)}")
        if any(re.fullmatch(_SHA64, v) is None for v in self.manifests.values()):
            raise ValueError("every manifest root is 64 hex")
        return self


def write_dataset_pins(repo_root: Path, revision: str, manifests: Mapping[str, str]) -> DatasetPins:
    """Write DATASET_REVISIONS_FILE after a push: ONE corpus commit and the manifest root of each config at it. Configs pinned
    by an earlier push are kept (the later commit still holds them), the pushed ones are replaced."""
    path = repo_root / DATASET_REVISIONS_FILE
    earlier = DatasetPins.model_validate_json(path.read_text(encoding="utf-8")).manifests if path.is_file() else {}
    pins = DatasetPins(revision=revision, manifests={**earlier, **manifests})
    write_text_atomic(path, pins.model_dump_json(indent=2) + "\n")
    return pins


class Hub(Protocol):
    """The Hub as the pipeline needs it. `manifest_root` reads `lineage/<config>.json` AT `revision`, parses it into a
    CorpusManifest (validators run) and returns root_id. `snapshot` is `load_dataset(repo, config, revision=revision)
    .save_to_disk(dest)`. There is no `head_sha`: no code path resolves a moving head."""

    def manifest_root(self, repo: str, config: str, revision: str) -> str: ...

    def snapshot(self, repo: str, config: str, revision: str, dest: Path) -> None: ...


class HfHub:
    """The real Hub: `huggingface_hub.hf_hub_download` for the lineage file and `datasets.load_dataset` for the snapshot,
    both at an exact commit."""

    def manifest_root(self, repo: str, config: str, revision: str) -> str:
        hub = importlib.import_module("huggingface_hub")
        path = Path(str(hub.hf_hub_download(repo, lineage_path(config), repo_type="dataset", revision=revision)))
        return manifest_root_of(path.read_text(encoding="utf-8"))

    def snapshot(self, repo: str, config: str, revision: str, dest: Path) -> None:
        common._datasets().load_dataset(repo, config, revision=revision).save_to_disk(str(dest))


class Launcher(Protocol):
    """How a training or merge process starts: HaloCliLauncher (the `halo` binary of the public image) and WhiteHaloLauncher
    (the whitehalo API inside Modal). Both get the SAME prepared config path and overrides. Each returns a return code."""

    def train(self, method: Method, config: Path, overrides: Mapping[str, Scalar], repo_root: Path) -> int: ...

    def merge(self, adapter_dir: Path, merged_dir: Path, *, base_revision: str) -> int: ...


class HaloCliLauncher:
    """`halo launch <method> <config> -n 1 --root <repo> --key=value ...` and `halo run merge-peft-adapters ...`, found on
    PATH. `halo launch` runs from --root and `halo run` in the caller's cwd, so every path passed is absolute."""

    def train(self, method: Method, config: Path, overrides: Mapping[str, Scalar], repo_root: Path) -> int:
        flags = [f"--{key}={value}" for key, value in overrides.items()]
        command = ["halo", "launch", method, str(config), "-n", "1", "--root", str(repo_root), *flags]
        return subprocess.run(command, check=False).returncode

    def merge(self, adapter_dir: Path, merged_dir: Path, *, base_revision: str) -> int:
        command = [
            "halo", "run", "merge-peft-adapters", "--adapter_dir", str(adapter_dir), "--output_dir", str(merged_dir),
            "--base_revision", base_revision,
        ]
        return subprocess.run(command, check=False).returncode


@dataclass(frozen=True)
class WhiteHaloLauncher:
    """The whitehalo API (`import whitehalo as wh`, passed in): `wh.sft` or `wh.smpo` over `wh.config_file(path)` with
    `wh.override(k, v)` per override, and `wh.run(wh.RunRequest(tool=wh.tool("merge-peft-adapters"), args=...))`."""

    wh: ModuleType
    dry_run: bool = False

    def train(self, method: Method, config: Path, overrides: Mapping[str, Scalar], repo_root: Path) -> int:
        entry = self.wh.sft if method == "sft" else self.wh.smpo
        result = entry(
            self.wh.config_file(config), nproc=1, overrides=[self.wh.override(k, v) for k, v in overrides.items()],
            dry_run=self.dry_run,
        )
        return int(result.returncode)

    def merge(self, adapter_dir: Path, merged_dir: Path, *, base_revision: str) -> int:
        request = self.wh.RunRequest(
            tool=self.wh.tool("merge-peft-adapters"),
            args=("--adapter_dir", str(adapter_dir), "--output_dir", str(merged_dir), "--base_revision", base_revision),
            dry_run=self.dry_run,
        )
        return int(self.wh.run(request).returncode)


def _noop() -> None:
    return None


@dataclass(frozen=True)
class PipelineConfig:
    """Everything a caller chooses. EVERY mutable directory lives under `<root>/<run_id>/` in exactly three roots:
    `checkpoints` (run directories, merged directories, prepared configs, locks), `datasets` (verified Hub snapshots) and
    `rounds` (mined rounds). Two run ids share no directory, so neither can see, lock or overwrite the other's snapshot,
    round or checkpoint. The two real switches:
    data_revision: None binds each config by DATASET_REVISIONS_FILE (revision AND manifest root pinned and checked). A 40
        hex commit binds every Hub config at exactly that commit (its manifest root is read there). There is no third mode
        and nothing is resolved from a moving head, so a run is named by bytes only.
    remine: run the mining stage and train SMPO on exactly its round (needs `miner`).
    on_write: called at every durable boundary and nowhere else: a dataset snapshot published, training exited 0 with
        `vlam_train_done.json` written, a merged directory published, a mined round committed (Modal passes
        `volume.commit`). There is no background poller."""

    repo_root: Path
    root: Path
    hub: Hub
    launcher: Launcher
    miner: Miner | None = None
    run_id: str = DEFAULT_RUN_ID
    data_revision: str | None = None
    remine: bool = False
    lock_timeout_seconds: float | None = None
    on_write: Callable[[], None] = _noop
    extra_overrides: Mapping[str, Scalar] = field(default_factory=dict)  # applied to EVERY training stage (a smoke run's max_steps)

    def __post_init__(self) -> None:
        if self.data_revision is not None and re.fullmatch(_SHA40, self.data_revision) is None:
            raise ValueError("data_revision must be a 40 hex Hub commit")
        if re.fullmatch(RUN_ID_PATTERN, self.run_id) is None:
            raise ValueError(f"run_id must match {RUN_ID_PATTERN}: one path segment that cannot climb out of the root")

    @property
    def run_root(self) -> Path:
        return self.root / self.run_id

    @property
    def checkpoints_dir(self) -> Path:
        return self.run_root / "checkpoints"

    @property
    def datasets_dir(self) -> Path:
        return self.run_root / "datasets"

    @property
    def rounds_dir(self) -> Path:
        return self.run_root / "rounds"


class StageResult(_Model):
    name: str
    status: Literal["skipped", "trained", "merged_only", "mined", "mine_skipped"]
    digest: str  # the merge marker digest of a train stage, RoundManifest.digest() of a mined round, "" when mining is skipped
    merged_dir: str | None = None
    dataset_revision: str | None = None  # Hub commit, or the round digest of a mined dataset


class StageFailed(RuntimeError):
    """A launcher returned a nonzero code, or training exited 0 without a complete adapter. No marker was written, so a
    rerun resumes or re-merges."""


class StageCorrupt(RuntimeError):
    """A published directory (merged weights, dataset snapshot, mined dataset) no longer matches its recorded hash. It is
    never replaced automatically: a live parent must not change under a consumer. Move it aside and rerun."""


class ParentNotMerged(RuntimeError):
    """A stage ran before its parent stage published a merged directory."""


class PinProblem(RuntimeError):
    """A needed config is missing from the pins, or the Hub's manifest root differs from the pinned one."""


# ---- private plumbing ----------------------------------------------------------------------------------------------

MERGE_MARKER: Final = "vlam_merge.json"
TRAIN_DONE_MARKER: Final = "vlam_train_done.json"
_TRAINER_STATE: Final = "trainer_state.json"  # halo.checkpoint.format.TRAINER_STATE_FILE: the completeness marker
_ADAPTER_WEIGHTS: Final = "adapter_model.safetensors"
_ADAPTER_CONFIG: Final = "adapter_config.json"
_ADAPTER_OPTIONAL: Final = ("training_provenance.json",)
_STEP_DIR = re.compile(r"^checkpoint-(\d+)$")
_DATASET_LINE = re.compile(r"^dataset:.*$", re.MULTILINE)
# What Halo's `_validate_output_dir` (halo/entrypoints/run_setup.py) does not count as training state in a run directory:
# the run log directory, the checkpointing plan record, filesystem probe files and reference cache parents.
_HALO_IGNORED_NAMES: Final = frozenset({"log", "_halo_run_plan.json"})
_HALO_IGNORED_PREFIXES: Final = (".halo_fs_probe_", "_reference_cache")


class _Binding(_Model):
    """One config of CORPUS_REPO bound to EXACT bytes at the moment its stage runs: a Hub commit plus the manifest root read
    at that commit, or a round mined in this run (revision is RoundManifest.digest(), the tree hash is known)."""

    config: str
    revision: str
    manifest_root: str
    origin: Literal["hub", "mined"]
    tree_sha256: str | None = None
    local_dir: str | None = None

    def digest(self) -> str:
        body = {"repo": CORPUS_REPO, "config": self.config, "revision": self.revision, "root": self.manifest_root, "tree": self.tree_sha256}
        return sha256_text(common.canonical_json(body))


class _StageInputs(_Model):
    stage_name: str
    parent_stage_digest: str  # BASE_MODEL_PIN_SHA256, or the parent's marker digest
    dataset_digest: str
    recipe_sha256: str

    def digest(self) -> str:
        """The stage_digest both markers carry: stage, live upstream (parent marker), dataset binding and recipe bytes."""
        return sha256_text(common.canonical_json(self.model_dump(mode="json")))


def _safe_subdir(value: str) -> str:
    """A directory below run_dir, written with `/`: "." or `checkpoint-100`, never absolute and never `..`."""
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or str(path) != value or "\\" in value:
        raise ValueError(f"adapter_subdir {value!r} must be a normalized relative path below the run directory")
    return value


class _TrainDone(_Model):
    """`<run_dir>/vlam_train_done.json`, written atomically ONLY after the launcher returned 0 and the adapter directory
    proved itself (`_prove_adapter`). It is the one proof that training finished: a root export without it is a torn write
    until proven otherwise. It binds the EXACT directory (`adapter_subdir`, relative to run_dir, "." is the root export Halo
    leaves) and a framed digest of EVERY adapter file, and the merge reads that directory and no other."""

    stage_digest: str
    adapter_subdir: str
    adapter_files: tuple[str, ...]
    adapter_sha256: str  # framed_sha256 over adapter_files
    adapter_tensors: int = Field(ge=1)
    dataset_tree_sha256: str

    @field_validator("adapter_subdir")
    @classmethod
    def _below_run_dir(cls, value: str) -> str:
        return _safe_subdir(value)


class _MergeMarker(_Model):
    """Written LAST, inside the merged directory, before that directory is published. Its digest is the parent identity of
    the next stage, so a rebuilt adapter changes every downstream stage."""

    stage_digest: str
    adapter_subdir: str
    source_adapter_sha256: str
    dataset_revision: str
    dataset_tree_sha256: str
    merged_tree_sha256: str  # tree_sha256 of the merged directory without the marker

    def digest(self) -> str:
        return sha256_text(common.canonical_json(self.model_dump(mode="json")))


class AdapterInvalid(ValueError):
    """An adapter directory that is not a finished LoRA export: a missing or non JSON file, safetensors that the real reader
    rejects, a config peft rejects, no LoRA tensor, or files that changed while they were verified."""


class _AdapterProof(_Model):
    files: tuple[str, ...]
    sha256: str
    tensors: int


@dataclass(frozen=True)
class _VerifiedAdapter:
    """The ONE directory a merge may read: it proved itself and matches vlam_train_done.json."""

    directory: Path
    proof: _AdapterProof
    done: _TrainDone


@dataclass(frozen=True)
class _Resolved:
    """A _TrainStage bound to its live inputs, hence to immutable directories `<name>-<key>` (the run, resumable),
    `<name>-<key>-merged` (the product, published once by atomic rename) and `<name>-<key>.lock`."""

    stage: _TrainStage
    inputs: _StageInputs
    binding: _Binding
    run_dir: Path
    merged_dir: Path
    init_dir: Path | None

    @property
    def lock_path(self) -> Path:
        return self.run_dir.with_name(self.run_dir.name + ".lock")


@dataclass(frozen=True)
class _Done:
    marker: _MergeMarker
    merged_dir: Path


def _read_pins(cfg: PipelineConfig) -> DatasetPins:
    path = cfg.repo_root / DATASET_REVISIONS_FILE
    if not path.is_file():
        raise PinProblem(f"{DATASET_REVISIONS_FILE} does not exist: run `cli push-hub` first or pass DATA_REVISION")
    return DatasetPins.model_validate_json(path.read_text(encoding="utf-8"))


def _check_pins_cover(cfg: PipelineConfig) -> None:
    """Fail BEFORE hours of training when a config this run will bind from the pins is missing. Reads only the pins file:
    no Hub access, no binding yet. Configs a REMINE=1 run mines are skipped."""
    if cfg.data_revision is not None:
        return
    mined = {s.push_config for s in _PIPELINE if isinstance(s, _MineStage)} if cfg.remine else set()
    needed = {s.dataset_config for s in _PIPELINE if isinstance(s, _TrainStage)} - mined
    missing = sorted(needed - set(_read_pins(cfg).manifests))
    if missing:
        raise PinProblem(f"{DATASET_REVISIONS_FILE} has no manifest for {missing}")


def _bind_hub(config: str, cfg: PipelineConfig) -> _Binding:
    """Called when the stage RUNS (lazy), never up front."""
    if cfg.data_revision is not None:
        revision, expected = cfg.data_revision, None
    else:
        pins = _read_pins(cfg)
        if config not in pins.manifests:
            raise PinProblem(f"{DATASET_REVISIONS_FILE} has no manifest for {config}")
        revision, expected = pins.revision, pins.manifests[config]
    root = cfg.hub.manifest_root(CORPUS_REPO, config, revision)
    if expected is not None and root != expected:
        raise PinProblem(f"{config}@{revision[:12]}: the Hub's manifest root differs from the pinned one")
    return _Binding(config=config, revision=revision, manifest_root=root, origin="hub")


def _resolve(stage: _TrainStage, cfg: PipelineConfig, binding: _Binding, done: Mapping[str, _Done]) -> _Resolved:
    parent = None
    if stage.init_from is not None:
        parent = done.get(stage.init_from)
        if parent is None:
            raise ParentNotMerged(f"{stage.init_from} has not published a merged directory")
    inputs = _StageInputs(
        stage_name=stage.name,
        parent_stage_digest=BASE_MODEL_PIN_SHA256 if parent is None else parent.marker.digest(),
        dataset_digest=binding.digest(),
        recipe_sha256=sha256_text(sha256_file(cfg.repo_root / stage.config) + common.canonical_json(dict(cfg.extra_overrides))),
    )
    prefix = f"{stage.name}-{inputs.digest()[:12]}"
    return _Resolved(
        stage=stage, inputs=inputs, binding=binding, run_dir=cfg.checkpoints_dir / prefix,
        merged_dir=cfg.checkpoints_dir / f"{prefix}-merged", init_dir=None if parent is None else parent.merged_dir,
    )


def _verified_dataset(binding: _Binding, cfg: PipelineConfig) -> tuple[Path, str]:
    """(directory, LIVE tree hash) of the DatasetDict Halo trains from, hashed as a WHOLE FILE TREE on every call, so a
    skip, a resume and a launch all see the bytes that exist now: a mined round against its manifest's tree hash, a Hub
    snapshot against the hash recorded when it was written. A snapshot is taken once into
    `<root>/<run_id>/datasets/<config>-<revision12>` (tree hash, then record, then atomic rename) and never replaced."""
    if binding.origin == "mined":
        path = Path(binding.local_dir or "")
        tree = tree_sha256(path)
        if tree != binding.tree_sha256:
            raise StageCorrupt(f"mined dataset {path.name} differs from its manifest tree hash")
        return path, tree
    dest = cfg.datasets_dir / f"{binding.config}-{binding.revision[:12]}"
    record = dest.with_name(dest.name + ".json")
    with file_lock(dest.with_name(dest.name + ".lock")):
        if dest.exists():
            recorded: object = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
            tree = tree_sha256(dest)
            if not isinstance(recorded, dict) or recorded.get("binding") != binding.digest() or recorded.get("tree") != tree:
                raise StageCorrupt(f"snapshot {dest.name} differs from its record")
            return dest, tree
        tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
        shutil.rmtree(tmp, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cfg.hub.snapshot(CORPUS_REPO, binding.config, binding.revision, tmp)
        tree = tree_sha256(tmp)
        write_text_atomic(record, json.dumps({"binding": binding.digest(), "tree": tree}))
        publish_dir(tmp, dest)
    cfg.on_write()
    return dest, tree


def _write_prepared_config(resolved: _Resolved, data_dir: Path, cfg: PipelineConfig) -> Path:
    """Halo's Hub loader takes no revision and `dataset` cannot be overridden on the command line, so EVERY run, container
    or Modal, trains from a prepared copy of the YAML whose ONE `dataset:` line names the verified local directory."""
    text = (cfg.repo_root / resolved.stage.config).read_text(encoding="utf-8")
    if len(_DATASET_LINE.findall(text)) != 1:
        raise ValueError("expected exactly one top level dataset: line")
    dest = cfg.checkpoints_dir / "_prepared" / f"{resolved.stage.name}-{resolved.inputs.digest()[:12]}.yaml"
    write_text_atomic(dest, _DATASET_LINE.sub(lambda _m: f"dataset: {data_dir}", text, count=1))
    return dest


def _step_dirs(run_dir: Path) -> list[Path]:
    found = (p for p in run_dir.glob("checkpoint-*") if p.is_dir() and _STEP_DIR.match(p.name))
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


_DTYPE_BYTES: Final[Mapping[str, int]] = {
    "F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U64": 8,
    "U32": 4, "U16": 2, "U8": 1, "BOOL": 1,
}


def _exact_safetensors_names(path: Path) -> tuple[str, ...]:
    """The pure fallback, used ONLY when the `safetensors` package cannot be imported: the exact format check. An 8 byte
    little endian header length, a JSON object header that starts with `{`, and per tensor a known dtype, a shape, and
    `data_offsets` whose span equals prod(shape) times the dtype size. Sorted by start, the spans must tile the data section
    with no hole and no overlap and end exactly at the end of the file. AdapterInvalid otherwise."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise AdapterInvalid(f"{path.name}: shorter than the 8 byte header length")
        (header_len,) = struct.unpack("<Q", head)
        if header_len < 2 or header_len > min(size - 8, 100_000_000):
            raise AdapterInvalid(f"{path.name}: header length {header_len} does not fit the file")
        raw = handle.read(header_len)
    try:
        header: object = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise AdapterInvalid(f"{path.name}: the header is not JSON") from exc
    if not isinstance(header, dict) or not raw.startswith(b"{"):
        raise AdapterInvalid(f"{path.name}: the header is not a JSON object")
    spans: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (begin, end) = info["dtype"], info["shape"], info["data_offsets"]
            elements = 1
            for dim in shape:
                if type(dim) is not int or dim < 0:
                    raise ValueError("bad dimension")
                elements *= dim
            ok = type(begin) is int and type(end) is int and 0 <= begin <= end and elements * _DTYPE_BYTES[dtype] == end - begin
        except (KeyError, TypeError, ValueError):
            ok = False
        if not ok:
            raise AdapterInvalid(f"{path.name}: tensor {name!r} has an invalid dtype, shape or data_offsets")
        spans.append((int(begin), int(end), str(name)))
    if not spans:
        raise AdapterInvalid(f"{path.name}: no tensors")
    spans.sort()
    cursor = 0
    for begin, end, name in spans:
        if begin != cursor:
            raise AdapterInvalid(f"{path.name}: tensor {name!r} leaves a hole or overlaps its neighbour")
        cursor = end
    if 8 + header_len + cursor != size:
        raise AdapterInvalid(f"{path.name}: the tensors do not end at the end of the file")
    return tuple(name for _, _, name in spans)


def _safetensors_names(path: Path) -> tuple[str, ...]:
    """Tensor names of a safetensors file as the REAL reader sees them: `safetensors.safe_open` (shipped in the Halo image)
    validates the header, every dtype and shape against its offsets and the file length, and raises on anything it cannot
    map. Only if the package is absent does the exact pure fallback run."""
    try:
        st = importlib.import_module("safetensors")
    except ModuleNotFoundError:
        return _exact_safetensors_names(path)
    try:
        with st.safe_open(str(path), framework="np") as handle:
            return tuple(str(k) for k in handle.keys())  # noqa: SIM118 - safe_open handles are not iterable
    except (OSError, ValueError, RuntimeError, st.SafetensorError) as exc:
        raise AdapterInvalid(f"{path.name}: safetensors rejected the file: {exc}") from exc


def _check_peft_config(adapter_dir: Path) -> None:
    """When `peft` is installed (always, in the Halo image) its own PeftConfig must accept adapter_config.json."""
    try:
        peft = importlib.import_module("peft")
    except ModuleNotFoundError:
        return
    try:
        peft.PeftConfig.from_pretrained(str(adapter_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AdapterInvalid(f"{_ADAPTER_CONFIG}: peft rejected the adapter config: {exc}") from exc


def _prove_adapter(adapter_dir: Path) -> _AdapterProof:
    """A finished LoRA export, proven: adapter_config.json is a JSON object naming a peft_type (and `peft.PeftConfig`
    accepts it when peft is installed), adapter_model.safetensors opens with the real reader and holds at least one `lora_`
    tensor, and the framed digest of every file (config, weights and training_provenance.json when present) is the same
    before and after those reads, so the bytes that were checked are the bytes that were hashed."""
    present = [n for n in (_ADAPTER_CONFIG, _ADAPTER_WEIGHTS, *_ADAPTER_OPTIONAL) if (adapter_dir / n).is_file()]
    if _ADAPTER_CONFIG not in present or _ADAPTER_WEIGHTS not in present:
        raise AdapterInvalid(f"{adapter_dir.name}: needs {_ADAPTER_CONFIG} and {_ADAPTER_WEIGHTS}")
    files = {n: adapter_dir / n for n in present}
    try:
        before = framed_sha256(files)
        config: object = json.loads((adapter_dir / _ADAPTER_CONFIG).read_text(encoding="utf-8"))
        if not isinstance(config, dict) or not isinstance(config.get("peft_type"), str):
            raise AdapterInvalid(f"{_ADAPTER_CONFIG}: not a JSON object with a peft_type")
        _check_peft_config(adapter_dir)
        names = _safetensors_names(adapter_dir / _ADAPTER_WEIGHTS)
        if not any("lora_" in n for n in names):
            raise AdapterInvalid(f"{_ADAPTER_WEIGHTS}: holds no lora_ tensor")
        if framed_sha256(files) != before:
            raise AdapterInvalid(f"{adapter_dir.name}: changed while it was verified")
    except AdapterInvalid:
        raise
    except (OSError, ValueError) as exc:
        raise AdapterInvalid(f"{adapter_dir.name}: unreadable: {exc}") from exc
    return _AdapterProof(files=tuple(sorted(present)), sha256=before, tensors=len(names))


def _verified_adapter(resolved: _Resolved, tree: str) -> _VerifiedAdapter | None:
    """None unless vlam_train_done.json exists, matches this stage's digest and the live dataset tree, and the directory it
    names (`adapter_subdir`, inside run_dir after symlinks) proves itself again to the same files, tensor count and framed
    digest. The returned object carries THAT directory: it is what a merge reads."""
    try:
        done = _TrainDone.model_validate_json((resolved.run_dir / TRAIN_DONE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    directory = resolved.run_dir / done.adapter_subdir
    if done.stage_digest != resolved.inputs.digest() or done.dataset_tree_sha256 != tree:
        return None
    if not directory.resolve().is_relative_to(resolved.run_dir.resolve()):
        return None
    try:
        proof = _prove_adapter(directory)
    except AdapterInvalid:
        return None
    if (proof.sha256, proof.files, proof.tensors) != (done.adapter_sha256, done.adapter_files, done.adapter_tensors):
        return None
    return _VerifiedAdapter(directory=directory, proof=proof, done=done)


def _halo_sees_empty(run_dir: Path) -> bool:
    """True when Halo's `_validate_output_dir` would accept `run_dir` as a fresh output_dir."""
    return all(p.name in _HALO_IGNORED_NAMES or p.name.startswith(_HALO_IGNORED_PREFIXES) for p in run_dir.iterdir())


def _recover(resolved: _Resolved, tree: str) -> _VerifiedAdapter | Literal["fresh", "resume"]:
    """What an existing run directory means, decided BEFORE Halo sees it. Verified against Halo's real
    `_validate_output_dir` and `resolve_resume_checkpoint`: with resume_from_checkpoint Halo resumes the newest complete
    step, RAISES when step directories exist and none is complete, and rejects every non empty output_dir that has no step
    directory at all. So, in this order:
      absent, empty or holding only what Halo ignores   "fresh"
      a VERIFIED vlam_train_done.json                   the `_VerifiedAdapter` itself: training finished (the merge
                                                        failed), never relaunch, merge exactly that directory
      a step directory holding trainer_state.json       "resume" (Halo moves newer incomplete steps aside itself); a run
                                                        that finished but never wrote its marker resumes at its last step
      anything else: a torn first checkpoint, a root    the WHOLE directory moves to a SIBLING `<run_dir>.quarantine-*`,
      export with no marker, debris                     so run_dir is absent and Halo starts fresh. Nothing is deleted.
    A bare root adapter is NEVER proof of completion: only the marker is."""
    run_dir = resolved.run_dir
    if not run_dir.exists() or _halo_sees_empty(run_dir):
        return "fresh"
    verified = _verified_adapter(resolved, tree)
    if verified is not None:
        return verified
    if any((p / _TRAINER_STATE).is_file() for p in _step_dirs(run_dir)):
        return "resume"
    set_aside(run_dir, "quarantine")
    return "fresh"


def _train_overrides(run_dir: Path, init_dir: Path | None, extra: Mapping[str, Scalar] = MappingProxyType({})) -> dict[str, Scalar]:
    out: dict[str, Scalar] = {**extra, "output_dir": str(run_dir), "report_to": "none", "resume_from_checkpoint": "true"}
    if init_dir is not None:
        out["model_name_or_path"] = str(init_dir)
    return out


def _verified_marker(resolved: _Resolved, tree: str) -> _MergeMarker | None:
    """None when no merged directory is published. The marker when ALL of: its stage_digest equals the live one (live
    parent marker, dataset binding, recipe), its dataset_tree_sha256 equals the tree hash computed from the live dataset
    just now, and `tree_sha256(merged_dir, exclude={"vlam_merge.json"})` equals merged_tree_sha256: a flipped byte of any
    file (weights, config, tokenizer, a stray extra file) fails it. A published directory that fails any check raises
    StageCorrupt, never replaced."""
    if not resolved.merged_dir.exists():
        return None
    try:
        marker = _MergeMarker.model_validate_json((resolved.merged_dir / MERGE_MARKER).read_text(encoding="utf-8"))
        ok = (
            marker.stage_digest == resolved.inputs.digest() and marker.dataset_tree_sha256 == tree
            and marker.merged_tree_sha256 == tree_sha256(resolved.merged_dir, exclude={MERGE_MARKER})
        )
    except (OSError, ValueError):
        ok = False
    if not ok:
        raise StageCorrupt(f"{resolved.merged_dir.name} does not match its inputs, the live dataset or its recorded hash")
    return marker


def _locate_adapter(run_dir: Path) -> tuple[Path, str]:
    """Find the finished LoRA adapter directory Halo wrote: root export `.` if present, otherwise the newest complete
    `checkpoint-<step>` directory (holding `trainer_state.json`, `adapter_config.json`, `adapter_model.safetensors`)."""
    if (run_dir / _ADAPTER_CONFIG).is_file() and (run_dir / _ADAPTER_WEIGHTS).is_file():
        return run_dir, "."
    for step_dir in reversed(_step_dirs(run_dir)):
        if (step_dir / _TRAINER_STATE).is_file() and (step_dir / _ADAPTER_CONFIG).is_file() and (step_dir / _ADAPTER_WEIGHTS).is_file():
            return step_dir, step_dir.name
    return run_dir, "."


def _train(resolved: _Resolved, prepared: Path, tree: str, cfg: PipelineConfig) -> _VerifiedAdapter:
    """Launch (always with resume_from_checkpoint=true), require exit 0 and a proven adapter (root export or latest
    complete `checkpoint-<step>`), then write the completion proof atomically and commit."""
    code = cfg.launcher.train(resolved.stage.method, prepared, _train_overrides(resolved.run_dir, resolved.init_dir, cfg.extra_overrides), cfg.repo_root)
    if code != 0:
        raise StageFailed(f"{resolved.stage.name}: training exited {code}")
    adapter_dir, subdir = _locate_adapter(resolved.run_dir)
    try:
        proof = _prove_adapter(adapter_dir)
    except AdapterInvalid as exc:
        raise StageFailed(f"{resolved.stage.name}: training exited 0 but the adapter is not a finished export: {exc}") from exc
    done = _TrainDone(
        stage_digest=resolved.inputs.digest(), adapter_subdir=subdir, adapter_files=proof.files, adapter_sha256=proof.sha256,
        adapter_tensors=proof.tensors, dataset_tree_sha256=tree,
    )
    write_text_atomic(resolved.run_dir / TRAIN_DONE_MARKER, done.model_dump_json())
    cfg.on_write()
    return _VerifiedAdapter(directory=adapter_dir, proof=proof, done=done)


def _stage_base_revision(stage: _TrainStage, repo_root: Path) -> str:
    text = (repo_root / stage.config).read_text(encoding="utf-8")
    match = re.search(r"^model_revision:\s*([0-9a-f]{40})\s*$", text, re.MULTILINE)
    return match.group(1) if match is not None else BASE_MODEL_REVISION


def _merge(resolved: _Resolved, adapter: _VerifiedAdapter, tree: str, cfg: PipelineConfig) -> _MergeMarker:
    """Merge EXACTLY `adapter.directory` into `<merged>.tmp-<pid>`, re-prove that directory and require the same framed
    digest AFTER the merge (StageCorrupt if it moved), write the marker last, publish atomically, commit."""
    tmp = resolved.merged_dir.with_name(f"{resolved.merged_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    code = cfg.launcher.merge(adapter.directory, tmp, base_revision=_stage_base_revision(resolved.stage, cfg.repo_root))
    if code != 0:
        shutil.rmtree(tmp, ignore_errors=True)
        raise StageFailed(f"{resolved.stage.name}: merge exited {code}")
    try:
        after = _prove_adapter(adapter.directory)
    except AdapterInvalid as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        raise StageCorrupt(f"{resolved.stage.name}: the adapter no longer verifies after the merge: {exc}") from exc
    if after.sha256 != adapter.proof.sha256:
        shutil.rmtree(tmp, ignore_errors=True)
        raise StageCorrupt(f"{resolved.stage.name}: the adapter changed while it was merged")
    compute_model_dir_sha256(tmp)  # the merged directory must be loadable weights plus config, or this raises
    marker = _MergeMarker(
        stage_digest=resolved.inputs.digest(), adapter_subdir=adapter.done.adapter_subdir, source_adapter_sha256=adapter.proof.sha256,
        dataset_revision=resolved.binding.revision, dataset_tree_sha256=tree, merged_tree_sha256=tree_sha256(tmp, exclude={MERGE_MARKER}),
    )
    write_text_atomic(tmp / MERGE_MARKER, marker.model_dump_json())
    publish_dir(tmp, resolved.merged_dir)
    cfg.on_write()
    return marker


def _run_stage(stage: _TrainStage, cfg: PipelineConfig, binding: _Binding, done: dict[str, _Done]) -> StageResult:
    """The whole lifecycle of one stage under ONE flock on its input keyed lock. With the live dataset tree hashed first:
      1. a published merged dir whose marker verifies (stage digest, live tree, merged bytes): skip, DONE
      2. a verified vlam_train_done.json: merge only, of exactly the directory it binds
      3. a complete checkpoint-*: train with resume
      4. anything else in a non empty run_dir: quarantine, train fresh
    (2 to 4 are `_recover`). Training writes vlam_train_done.json before the merge starts, so a merge failure never
    retrains. The flock serializes runs that share one POSIX filesystem. Modal's `max_containers=1` limits one function to
    one container, it does not lock two jobs against each other, so independent jobs use disjoint RUN_ID roots."""
    resolved = _resolve(stage, cfg, binding, done)
    resolved.run_dir.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(resolved.lock_path, timeout=cfg.lock_timeout_seconds):
        data_dir, tree = _verified_dataset(binding, cfg)
        marker = _verified_marker(resolved, tree)
        status: Literal["skipped", "trained", "merged_only"] = "skipped"
        if marker is None:
            prepared = _write_prepared_config(resolved, data_dir, cfg)
            recovered = _recover(resolved, tree)
            if isinstance(recovered, _VerifiedAdapter):
                adapter, status = recovered, "merged_only"
            else:
                adapter, status = _train(resolved, prepared, tree, cfg), "trained"
            marker = _merge(resolved, adapter, tree, cfg)
    done[stage.name] = _Done(marker, resolved.merged_dir)
    return StageResult(
        name=stage.name, status=status, digest=marker.digest(), merged_dir=str(resolved.merged_dir), dataset_revision=binding.revision
    )


def _run_mine(stage: _MineStage, cfg: PipelineConfig, done: Mapping[str, _Done], mined: dict[str, _Binding]) -> StageResult:
    name = f"mine-r{stage.round}"
    if not cfg.remine:
        return StageResult(name=name, status="mine_skipped", digest="")
    parent = done.get(stage.model)
    if parent is None:
        raise ParentNotMerged(f"{stage.model} has not published a merged directory")
    if cfg.miner is None:
        raise ValueError("REMINE=1 needs a Miner")
    rounds_root = cfg.rounds_dir
    with file_lock(rounds_root / f"{name}-{parent.marker.digest()[:12]}.lock", timeout=cfg.lock_timeout_seconds):
        manifest = cfg.miner(stage.round, parent.merged_dir, rounds_root)
    cfg.on_write()
    mined[stage.push_config] = _Binding(
        config=stage.push_config, revision=manifest.digest(), manifest_root=manifest.lineage.root_id, origin="mined",
        tree_sha256=manifest.dataset_tree_sha256, local_dir=str(round_dataset_dir(rounds_root, manifest)),
    )
    return StageResult(name=name, status="mined", digest=manifest.digest(), dataset_revision=manifest.digest())


def run_sft_stage(cfg: PipelineConfig, *, config_rel: str, name: str) -> StageResult:
    """Run one standalone SFT stage (used for cross-model transfer checks such as Qwen3.5-9B) through the exact same
    verified recovery, adapter proof, merge and volume commit machinery as the main pipeline."""
    stage = _TrainStage(method="sft", config=config_rel, name=name, dataset_config=CONFIG_SFT)
    return _run_stage(stage, cfg, _bind_hub(CONFIG_SFT, cfg), {})


def run_pipeline(cfg: PipelineConfig) -> list[StageResult]:
    """The whole pipeline: the ONLY thing train.sh and the Modal job call. Idempotent (a rerun skips every verified stage).
    Each stage binds its dataset and its parent WHEN IT RUNS: REMINE=1 runs SFT, merge, mine_and_build_smpo_corpus, and then
    feeds that exact newly written save_to_disk tree to SMPO, so a missing published `smpo_r1` can never crash it."""
    _check_pins_cover(cfg)
    cfg.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    done: dict[str, _Done] = {}
    mined: dict[str, _Binding] = {}
    results: list[StageResult] = []
    for stage in _PIPELINE:
        if isinstance(stage, _MineStage):
            results.append(_run_mine(stage, cfg, done, mined))
        else:
            binding = mined.get(stage.dataset_config)
            results.append(_run_stage(stage, cfg, binding if binding is not None else _bind_hub(stage.dataset_config, cfg), done))
    return results


def render_train_sh() -> str:
    """The whole of finetune.command. Pins, locks, resume, markers, mining and merging are run_pipeline. Environment read by
    the CLI: VLAM_ROOT (default /tmp/vlam, every run lives in ${VLAM_ROOT}/${RUN_ID}), RUN_ID (default "default"),
    DATA_REVISION (40 hex, default the pins file), REMINE (default 0)."""
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'cd "$(dirname "${BASH_SOURCE[0]}")/.."\n'
        'exec python -m vlam_security.cli run-pipeline --root "${VLAM_ROOT:-/tmp/vlam}"\n'
    )
