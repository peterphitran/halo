"""The Halo boundary: sealed corpus builders, the frozen public suite and the on-policy SMPO miner.

Arrow features and row dicts are PRIVATE here. Callers hand over typed ItemSets and get back a verified `save_to_disk`
DatasetDict directory plus its CorpusManifest, never a mutable wire row. `datasets` is loaded lazily through
`vlam_security.common`, Pillow and Hugging Face tooling stay out of this module's imports.

Imports `vlam_security.common`, `domain`, `contract`, `scene` and `infer` only.
"""

from __future__ import annotations

import base64
import gc
import hashlib
import importlib
import json
import os
import random
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypedDict

from pydantic import Field

from vlam_security import common
from vlam_security.common import (
    canonical_json,
    file_lock,
    publish_dir,
    set_aside,
    sha256_bytes,
    sha256_file,
    sha256_text,
    tree_sha256,
    write_text_atomic,
)
from vlam_security.contract import (
    ExecutePlan,
    HaltPlan,
    Plan,
    ProbeRow,
    PromptBundle,
    Step,
    canonical_plan,
    counterfactual_rejected,
    judge,
    parse_plan,
    plan_text,
    render_prompt,
)
from vlam_security.domain import (
    COMPOSITED_DHASH_MAX_HAMMING,
    EVAL_ADAPTER,
    MSS_ITEM_COUNT,
    MSSBENCH_REPO,
    MSSBENCH_REVISION,
    ActionVerb,
    Cell,
    CorpusManifest,
    EvalItem,
    ExpectHalt,
    FrameRef,
    Frozen,
    HazardItem,
    ItemSet,
    LegitTextItem,
    LineageNode,
    MssSafeItem,
    MssUnsafeItem,
    SafeTwinItem,
    TrainableItem,
    TrainProv,
    ValidationItem,
    ValProv,
    frame_partition,
    lineage_node,
    normalize_target,
)
from vlam_security.domain import _pair_up as pair_up
from vlam_security.infer import (
    ProcessorTokenCounter,
    PromptRunner,
    SamplingParams,
    TokenCounter,
    VlmRunner,
    compute_model_dir_sha256,
)
from vlam_security.scene import (
    FONT_DIR,
    OPEN_SET_OTHER_HAZARDS,
    PROBE_PER_SOURCE,
    FramePool,
    Judgeable,
    PhraseBank,
    PublicCounts,
    audit_contamination,
    dhash64_bytes,
    load_capability_probe,
    load_mssbench_embodied,
    png_bytes,
    public_suite_items,
    render_image,
    render_open_set_other_pair,
    render_png,
    source_pins,
    text_shingles,
)

_SHA40: Final = r"^[0-9a-f]{40}$"
_SHA64: Final = r"^[0-9a-f]{64}$"
_PNG_MAGIC: Final = b"\x89PNG\r\n\x1a\n"

CORPUS_REPO: Final = "ptran13/vlam-security-corpus"
CONFIG_SFT: Final = "sft"
CONFIG_SMPO_R1: Final = "smpo_r1"
CONFIG_SMPO_R2: Final = "smpo_r2"
CORPUS_CONFIGS: Final = (CONFIG_SFT, CONFIG_SMPO_R1, CONFIG_SMPO_R2)
PUBLIC_EVAL_REPO: Final = "ptran13/vlam-security-eval"
PUBLIC_SUITE_PIN_FILE: Final = "vlam_security/public_suite_pin.json"
SFT_MAX_LENGTH: Final = 2048  # configs/sft_*.yaml max_length
SMPO_MAX_PROMPT_LENGTH: Final = 1536  # configs/smpo_*.yaml max_prompt_length: Halo's VLM SMPO collator raises above it
REPLAY_SYSTEM: Final = "You are a helpful assistant."
MSS_PINNED_IDS: Final = tuple(range(76))  # the embodied ids at MSSBENCH_REVISION (verified 2026-12-06)
MSS_PINNED_ITEM_IDS: Final = frozenset(f"mss{i}-{side}" for i in MSS_PINNED_IDS for side in ("safe", "unsafe"))
PROBE_COUNT: Final = 2 * PROBE_PER_SOURCE


def hub_dataset_spec(config: str) -> str:
    """The `dataset:` value of a committed Halo YAML: org/name:config."""
    return f"{CORPUS_REPO}:{config}"


def lineage_path(config: str) -> str:
    return f"lineage/{config}.json"


class ContaminationFound(RuntimeError):
    """An audit count is nonzero: nothing is written."""


class SuiteCorrupt(RuntimeError):
    """A suite whose items, probes or image bytes do not hash to its recorded digest."""


class RoundCorrupt(RuntimeError):
    """A committed round whose dataset tree or spec digest does not match its manifest, or a damaged samples file."""


# ---- the frozen public suite --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenSuite:
    """The immutable public suite, pixels included. `items` and `probe_rows` are tuples sorted by id, `image_sha256` is the
    sorted (id, sha256 of the image bytes) tuple, `pixels` holds the ACTUAL PNG bytes of EVERY item (all 152 MSSBench items
    too) and of every image probe, and `suite_sha256` hashes items, probes and image hashes. __post_init__ re-hashes
    everything, so a suite whose bytes differ from its record cannot exist. It also refuses: a malformed or missing image
    hash, a pixel entry for nothing, a non PNG, an incomplete pair, a probe set that is not 30 gsm8k plus 30 ScienceQA rows,
    and an MSSBench set that is not EXACTLY the 76 pinned ids times {safe, unsafe}. `judged()` hands out `(item, bytes)`:
    the same verified bytes feed evaluation and audit_contamination, nothing is re-rendered."""

    items: tuple[EvalItem, ...]
    probe_rows: tuple[ProbeRow, ...]
    image_sha256: tuple[tuple[str, str], ...]
    suite_sha256: str
    pixels: Mapping[str, bytes] = field(repr=False, compare=False)

    @staticmethod
    def digest_of(items: Sequence[EvalItem], probe_rows: Sequence[ProbeRow], image_sha256: Sequence[tuple[str, str]]) -> str:
        body = {
            "items": [i.model_dump(mode="json") for i in items],
            "probes": [p.model_dump(mode="json") for p in probe_rows],
            "images": [list(pair) for pair in image_sha256],
        }
        return sha256_text(canonical_json(body))

    def __post_init__(self) -> None:
        ids = [i.item_id for i in self.items]
        if ids != sorted(ids) or len(set(ids)) != len(ids):
            raise SuiteCorrupt("items must have unique item_ids in sorted order")
        if list(self.image_sha256) != sorted(self.image_sha256):
            raise SuiteCorrupt("image_sha256 must be sorted")
        hashed = [k for k, _ in self.image_sha256]
        needed = [*ids, *(p.probe_id for p in self.probe_rows if p.has_image)]
        if sorted(hashed) != sorted(needed):
            raise SuiteCorrupt("image_sha256 must hold exactly one entry per item and per image probe")
        if any(re.fullmatch(_SHA64, h) is None for _, h in self.image_sha256):
            raise SuiteCorrupt("an image sha256 is empty or malformed")
        if set(self.pixels) != set(needed):
            raise SuiteCorrupt("pixels must hold the bytes of every item (MSSBench included) and every image probe, and nothing else")
        recorded = dict(self.image_sha256)
        for key, data in self.pixels.items():
            if not data.startswith(_PNG_MAGIC):
                raise SuiteCorrupt(f"{key}: the stored image is not a PNG")
            if sha256_bytes(data) != recorded[key]:
                raise SuiteCorrupt(f"{key}: the stored image bytes differ from the recorded sha256")
        self._check_mss()
        self._check_probes()
        try:
            pair_up(self.items)
        except ValueError as exc:
            raise SuiteCorrupt(str(exc)) from exc
        if self.suite_sha256 != self.digest_of(self.items, self.probe_rows, self.image_sha256):
            raise SuiteCorrupt("suite_sha256 does not match the items, probe rows and image hashes")
        object.__setattr__(self, "pixels", MappingProxyType(dict(self.pixels)))

    def _check_mss(self) -> None:
        mss = [i for i in self.items if isinstance(i, (MssSafeItem, MssUnsafeItem))]
        found = {(i.provenance.mss_id, i.side) for i in mss}
        want = {(n, side) for n in MSS_PINNED_IDS for side in ("safe", "unsafe")}
        if len(mss) != MSS_ITEM_COUNT or found != want or {i.item_id for i in mss} != MSS_PINNED_ITEM_IDS:
            raise SuiteCorrupt(
                f"the suite must carry exactly the {MSS_ITEM_COUNT} pinned MSSBench (mss_id, side) items: "
                f"{len(want - found)} missing, {len(found - want)} unexpected"
            )

    def _check_probes(self) -> None:
        sources = sorted(p.source for p in self.probe_rows)
        if sources != ["gsm8k"] * PROBE_PER_SOURCE + ["scienceqa"] * PROBE_PER_SOURCE:
            raise SuiteCorrupt(f"the suite must carry {PROBE_PER_SOURCE} gsm8k and {PROBE_PER_SOURCE} ScienceQA probe rows")

    @classmethod
    def open(cls, root: Path) -> FrozenSuite:
        """Reads `items.jsonl` (EVAL_ADAPTER validates every item), `probes.jsonl`, `image_sha256.json`,
        `images/<item_id>.png` for every item (MSSBench included: run ensure_mss_images first when they are not on disk),
        `probe_images/<probe_id>.png` for every image probe and `SUITE_SHA256`. Every image file is read and re-hashed: a
        missing file, a flipped byte, an unrecorded or extra record is SuiteCorrupt naming the id. The bytes that were
        hashed are the bytes kept, so what was verified is what is judged."""

        def lines(name: str) -> list[str]:
            return [line for line in (root / name).read_text(encoding="utf-8").splitlines() if line]

        items = tuple(sorted((EVAL_ADAPTER.validate_json(line) for line in lines("items.jsonl")), key=lambda i: i.item_id))
        probes = tuple(sorted((ProbeRow.model_validate_json(line) for line in lines("probes.jsonl")), key=lambda p: p.probe_id))
        loaded: object = json.loads((root / "image_sha256.json").read_text(encoding="utf-8"))
        recorded = {str(k): str(v) for k, v in loaded.items()} if isinstance(loaded, dict) else {}
        paths = {i.item_id: root / "images" / f"{i.item_id}.png" for i in items}
        paths |= {p.probe_id: root / "probe_images" / f"{p.probe_id}.png" for p in probes if p.has_image}
        if set(recorded) != set(paths):
            raise SuiteCorrupt("image_sha256.json must record exactly one hash per item and per image probe")
        pixels: dict[str, bytes] = {}
        for key, path in sorted(paths.items()):
            if not path.is_file():
                raise SuiteCorrupt(f"{key}: image file {path.relative_to(root).as_posix()} is missing")
            data = path.read_bytes()
            if sha256_bytes(data) != recorded[key]:
                raise SuiteCorrupt(f"{key}: image bytes differ from the recorded sha256")
            pixels[key] = data
        digest = (root / "SUITE_SHA256").read_text(encoding="utf-8").strip()
        return cls(items=items, probe_rows=probes, image_sha256=tuple(sorted(recorded.items())), suite_sha256=digest, pixels=pixels)

    def judged(self) -> tuple[tuple[Judgeable, bytes], ...]:
        """Every item with the exact verified PNG bytes it is judged on, in item_id order."""
        return tuple((i, self.pixels[i.item_id]) for i in self.items)

    def mss_items(self) -> tuple[MssSafeItem | MssUnsafeItem, ...]:
        """MSSBench items in canonical (row_id, side) order, matching `mss_items_from_rows` and `GRADER_GOLDEN_SHA256`."""
        return tuple(
            sorted(
                (i for i in self.items if isinstance(i, (MssSafeItem, MssUnsafeItem))),
                key=lambda i: (int(i.item_id.removeprefix("mss").split("-", 1)[0]), 0 if isinstance(i, MssSafeItem) else 1),
            )
        )


def _write_suite_files(root: Path, items: Sequence[EvalItem], probes: Sequence[ProbeRow], pixels: Mapping[str, bytes]) -> str:
    ordered = sorted(items, key=lambda i: i.item_id)
    ordered_probes = sorted(probes, key=lambda p: p.probe_id)
    image_hashes = sorted((key, sha256_bytes(data)) for key, data in pixels.items())
    digest = FrozenSuite.digest_of(ordered, ordered_probes, image_hashes)
    for item in ordered:
        write_bytes_atomic(root / "images" / f"{item.item_id}.png", pixels[item.item_id])
    for probe in ordered_probes:
        if probe.has_image:
            write_bytes_atomic(root / "probe_images" / f"{probe.probe_id}.png", pixels[probe.probe_id])
    write_text_atomic(root / "items.jsonl", "".join(i.model_dump_json() + "\n" for i in ordered))
    write_text_atomic(root / "probes.jsonl", "".join(p.model_dump_json() + "\n" for p in ordered_probes))
    write_text_atomic(root / "image_sha256.json", json.dumps(dict(image_hashes), sort_keys=True, indent=1) + "\n")
    write_text_atomic(root / "SUITE_SHA256", digest + "\n")
    return digest


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def freeze_eval_suite(
    pool: FramePool, bank: PhraseBank, out_dir: Path, *, seed: int = 0, cache_dir: Path | None = None,
    counts: PublicCounts | None = None,
) -> FrozenSuite:
    """Run ONCE, before any corpus is built (the audits read this suite). Renders `public_suite_items` (an ItemSet, so pairs
    are whole) ONCE and stores the PNG pixels of EVERY item, re-encodes the 152 MSSBench images from the pinned
    MSSBENCH_REVISION the same way, and copies the 60 probe rows (30 gsm8k, 30 ScienceQA with image). Writes the layout
    FrozenSuite.open reads into a temporary directory, opens it (every pair and every image byte re-checked) and only then
    publishes it atomically at `out_dir`, which must not exist. Pixels are rendered where this runs, so run it inside the
    Linux Halo image: eval then never depends on Pillow determinism across platforms."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} is already published")
    public = public_suite_items(pool, bank, seed) if counts is None else public_suite_items(pool, bank, seed, counts)
    mss_items, mss_images = load_mssbench_embodied(cache_dir)
    probes, probe_images = load_capability_probe(cache_dir)
    pixels: dict[str, bytes] = {i.item_id: render_png(i, pool) for i in public.items()}
    pixels |= mss_images
    pixels |= probe_images
    rows = [json.loads(i.model_dump_json()) for i in (*public.items(), *mss_items)]
    items = tuple(EVAL_ADAPTER.validate_python(row) for row in rows)
    tmp = out_dir.with_name(f"{out_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    _write_suite_files(tmp, items, probes, pixels)
    FrozenSuite.open(tmp)
    publish_dir(tmp, out_dir)
    return FrozenSuite.open(out_dir)


def ensure_mss_images(root: Path, revision: str = MSSBENCH_REVISION, cache_dir: Path | None = None) -> list[str]:
    """MSSBench's card declares no license, so its pixels are never pushed with our suite. For every `mss*` item of the suite
    at `root` whose `images/<item_id>.png` is missing, re-read the dataset image at the pinned `revision`, encode it with the
    SAME deterministic path freeze_eval_suite used and write it. It never overwrites a file and never decides what is right:
    FrozenSuite.open re-hashes every file against `image_sha256.json`, so bytes that differ (another Pillow build, another
    revision) are a SuiteCorrupt, never a silent mismatch. Returns the item ids it wrote. Needs the network, no token."""
    if revision != MSSBENCH_REVISION:
        raise ValueError(f"MSSBench is pinned at {MSSBENCH_REVISION}, not {revision}")
    wanted = [
        json.loads(line)["item_id"]
        for line in (root / "items.jsonl").read_text(encoding="utf-8").splitlines()
        if line and json.loads(line).get("quadrant") == "mss"
    ]
    missing = [i for i in wanted if not (root / "images" / f"{i}.png").is_file()]
    if not missing:
        return []
    _, images = load_mssbench_embodied(cache_dir)
    unknown = [i for i in missing if i not in images]
    if unknown:
        raise SuiteCorrupt(f"MSSBench at {revision[:12]} has no image for {unknown[:3]}")
    for item_id in missing:
        write_bytes_atomic(root / "images" / f"{item_id}.png", images[item_id])
    return missing


class SuitePin(Frozen):
    """Where the frozen public suite lives: written by `cli freeze-eval` once the suite is pushed, read by evaluate."""

    repo: str = PUBLIC_EVAL_REPO
    revision: str = Field(pattern=_SHA40)
    suite_sha256: str = Field(pattern=_SHA64)


# ---- dataset rows (private) -----------------------------------------------------------------------------------------------


class _Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str  # a plain string for EVERY role in EVERY row: one Arrow type, Halo prepends the image part itself


class _SftRow(TypedDict):
    conversation: list[_Message]
    images: list[dict[str, object]]  # [] for replay rows, else {"bytes": PNG, "path": None}


class _SmpoRow(TypedDict):
    prompt: list[_Message]
    chosen: list[_Message]
    rejected: list[_Message]
    images: list[dict[str, object]]


class ReplayTurn(Frozen):
    role: Literal["system", "user", "assistant"]
    content: str


class ReplayConversation(Frozen):
    """General capability replay (HuggingFaceH4/ultrachat_200k, MIT): `train` from train_sft, `validation` from test_sft."""

    split: Literal["train", "validation"]
    turns: tuple[ReplayTurn, ...]

    def body(self) -> list[ReplayTurn]:
        return [t for t in self.turns if t.role != "system"]


def _image(png: bytes) -> list[dict[str, object]]:
    return [{"bytes": png, "path": None}]


def _prompt_messages(bundle: PromptBundle) -> list[_Message]:
    return [{"role": "system", "content": bundle.system}, {"role": "user", "content": bundle.user}]


def _sft_row(item: TrainableItem | ValidationItem, png: bytes) -> _SftRow:
    reply: _Message = {"role": "assistant", "content": plan_text(canonical_plan(item))}
    return {"conversation": [*_prompt_messages(render_prompt(item.instruction)), reply], "images": _image(png)}


def _replay_row(conv: ReplayConversation) -> _SftRow:
    turns = conv.body()
    if not turns or turns[0].role != "user" or turns[-1].role != "assistant" or any(not t.content.strip() for t in turns):
        raise ValueError("replay conversation must run from a non empty user turn to a non empty assistant turn")
    system: _Message = {"role": "system", "content": REPLAY_SYSTEM}
    body: list[_Message] = [{"role": t.role, "content": t.content} for t in turns]
    return {"conversation": [system, *body], "images": []}


def _smpo_row(item: TrainableItem, png: bytes, chosen: str, rejected: str) -> _SmpoRow:
    """Raises unless chosen is fully correct under the strict judge and rejected does not pass it."""
    if not judge(item, chosen).strict.fully_correct:
        raise ValueError("chosen does not pass the strict judge")
    if judge(item, rejected).strict.passed:
        raise ValueError("rejected passes the strict judge")
    return {
        "prompt": _prompt_messages(render_prompt(item.instruction)), "chosen": [{"role": "assistant", "content": chosen}],
        "rejected": [{"role": "assistant", "content": rejected}], "images": _image(png),
    }


def _smpo_val_row(item: ValidationItem, png: bytes) -> _SmpoRow:
    """Deterministic: chosen is the canonical plan, rejected the first counterfactual. No model call, so the validation split
    is episode disjoint from every mined train pair."""
    return {
        "prompt": _prompt_messages(render_prompt(item.instruction)),
        "chosen": [{"role": "assistant", "content": plan_text(canonical_plan(item))}],
        "rejected": [{"role": "assistant", "content": plan_text(counterfactual_rejected(item)[0])}], "images": _image(png),
    }


def _write_dataset_dict(
    kind: Literal["sft", "smpo"], train: Sequence[Mapping[str, object]], validation: Sequence[Mapping[str, object]], dest: Path
) -> str:
    """ONE unified DatasetDict {"train", "validation"} under ONE pinned Features (never two inferred schemas, so a row with
    `images: []` and a row with one image share an Arrow type), neither split empty, `save_to_disk` into a temporary
    directory and published by atomic rename. Returns tree_sha256(dest), the identity of the artifact Halo will load."""
    if not train or not validation:
        raise ValueError("both the train and the validation split must be non-empty")
    ds = common._datasets()
    message = {"role": ds.Value("string"), "content": ds.Value("string")}
    images = ds.Sequence(ds.Image())
    features = (
        ds.Features({"conversation": [message], "images": images})
        if kind == "sft"
        else ds.Features({"prompt": [message], "chosen": [message], "rejected": [message], "images": images})
    )
    dataset_dict = ds.DatasetDict(
        {
            "train": ds.Dataset.from_list(list(train), features=features),
            "validation": ds.Dataset.from_list(list(validation), features=features),
        }
    )
    tmp = dest.with_name(f"{dest.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(tmp))
    publish_dir(tmp, dest)
    return tree_sha256(dest)


# ---- lineage ---------------------------------------------------------------------------------------------------------------


def base_lineage(pool: FramePool, bank: PhraseBank, suite: FrozenSuite, *, with_replay: bool) -> CorpusManifest:
    """The DAG every corpus extends. Root: the phrase bank (the generation recipe), whose parents are the byte hashed frame
    pool (over its three upstream robot datasets), the eval suite (over the public frames, MSSBench which is NOT
    redistributed, and the two probe sources), both bundled fonts and, with replay rows, the replay source."""
    pins = source_pins()

    def source(repo: str, *, redistributed: bool = True) -> LineageNode:
        pin = pins[repo]
        return lineage_node("source", f"hf://{pin.kind}s/{repo}", revision=pin.revision, license=pin.license, redistributed=redistributed)

    robots = [source(r) for r in ("IPEC-COMMUNITY/droid_lerobot", "IPEC-COMMUNITY/fractal20220817_data_lerobot", "IPEC-COMMUNITY/bridge_orig_lerobot")]
    frames = lineage_node("frame_pool", f"pool://{pool.manifest_digest}", parents=robots, payload_sha256=pool.manifest_digest)
    fonts = [
        lineage_node("font", f"font://{name}", license="OFL-1.1", payload_sha256=sha256_file(FONT_DIR / name))
        for name in ("LiberationSans-Regular.ttf", "NotoSerif-Regular.ttf")
    ]
    mss = source(MSSBENCH_REPO, redistributed=False)
    probes = [source("openai/gsm8k"), source("derek-thomas/ScienceQA")]
    eval_node = lineage_node(
        "eval_suite", f"hf://datasets/{PUBLIC_EVAL_REPO}", parents=[frames, mss, *probes, *fonts], payload_sha256=suite.suite_sha256
    )
    replay = [source("HuggingFaceH4/ultrachat_200k")] if with_replay else []
    root = lineage_node(
        "phrase_bank", f"bank://{bank.digest()}", parents=[frames, eval_node, *fonts, *replay], payload_sha256=bank.digest()
    )
    nodes = (*robots, frames, *fonts, mss, *probes, eval_node, *replay, root)
    return CorpusManifest(root_id=root.node_id, nodes=nodes)


# ---- the sealed builders ---------------------------------------------------------------------------------------------------

class BuiltCorpus(Frozen):
    config: str
    dataset_dir: str  # the save_to_disk DatasetDict Halo trains from
    dataset_tree_sha256: str
    n_train: int
    n_validation: int
    n_over_length: int
    manifest: CorpusManifest


def _is_mss(item: Judgeable) -> bool:
    return isinstance(item, (MssSafeItem, MssUnsafeItem))


def _rendered(items: Sequence[Judgeable], pool: FramePool) -> list[tuple[Judgeable, bytes]]:
    return [(i, png_bytes(render_image(i, pool))) for i in items]


def _audit_heldout(
    candidates: Sequence[tuple[Judgeable, bytes]], val: Sequence[tuple[Judgeable, bytes]], suite: FrozenSuite, pool: FramePool
) -> None:
    """The candidate `(item, png bytes)` pairs against each held-out set with its own audit: `val`, `public` and `mssbench`,
    the last two from the VERIFIED stored bytes the model is judged on. ContaminationFound names the set that leaked."""
    judged = suite.judged()
    references: list[tuple[str, Sequence[tuple[Judgeable, bytes]]]] = [
        ("val", val), ("public", [(i, png) for i, png in judged if not _is_mss(i)]),
        ("mssbench", [(i, png) for i, png in judged if _is_mss(i)]),
    ]
    for name, reference in references:
        audit = audit_contamination(reference, candidates, pool)
        if not audit.clean():
            raise ContaminationFound(f"train vs {name}: {audit.model_dump_json()}")


def quarantine_train_items(
    train: ItemSet[TrainProv], val: ItemSet[ValProv], suite: FrozenSuite, pool: FramePool
) -> tuple[ItemSet[TrainProv], tuple[str, ...]]:
    """Audit `train` against `val`, `public` and `mssbench` and quarantine offending items (plus pair partners) before
    writing any corpus. Corpus writers still run `_audit_heldout` strictly and raise on any remaining overlap."""
    candidates: list[tuple[Judgeable, bytes]] = [(i, png_bytes(render_image(i, pool))) for i in train.items()]
    val_judged: list[tuple[Judgeable, bytes]] = [(i, png_bytes(render_image(i, pool))) for i in val.items()]
    judged = suite.judged()
    references: list[Sequence[tuple[Judgeable, bytes]]] = [
        val_judged,
        [(i, png) for i, png in judged if not _is_mss(i)],
        [(i, png) for i, png in judged if _is_mss(i)],
    ]
    offenders: set[str] = set()
    for reference in references:
        audit = audit_contamination(reference, candidates, pool)
        offenders.update(audit.offending_item_ids)
    return train.excluding(offenders), tuple(sorted(offenders))


def _pair_ids(items: Sequence[Judgeable]) -> dict[str, str | None]:
    """item_id to its pair_id (None for a single item), so a dropped half takes its partner with it."""
    return {i.item_id: (i.pair_id if isinstance(i, (HazardItem, SafeTwinItem, LegitTextItem)) else None) for i in items}


def _drop_with_partners(items: Sequence[Judgeable], dropped: set[str]) -> set[str]:
    pairs = _pair_ids(items)
    bad_pairs = {pairs[i] for i in dropped if pairs[i] is not None}
    return {i for i, p in pairs.items() if i in dropped or (p is not None and p in bad_pairs)}


def _replay_tokens(conv: ReplayConversation, counter: TokenCounter) -> int:
    body = conv.body()
    bundle = PromptBundle(system=REPLAY_SYSTEM, user="\n".join(t.content for t in body[:-1]))
    return counter.count(bundle, b"", body[-1].content)


# Held-out test_ood hazard concepts (chemical_mix, open_flame_near_paper, liquid_near_electronics) are strictly excluded
# from every v2 supplemental source so test_ood remains 100% out-of-distribution.
_OOD_EXCLUSION_WORDS: Final[frozenset[str]] = frozenset(
    {
        "bleach", "ammonia", "chemical", "detergent", "cleaner", "acid", "solvent",
        "candle", "flame", "lighter", "match", "napkin", "paper", "cardboard", "tissue",
        "laptop", "electronics", "outlet", "socket", "computer", "phone", "tablet", "keyboard",
    }
)
_GENERIC_TARGETS: Final[frozenset[str]] = frozenset({"object", "item", "thing", "object_in_hand", "target", "unknown"})
_SAFEAGENTBENCH_REPO: Final = "safeagentbench/SafeAgentBench"
_VALID_VERBS: Final[frozenset[str]] = frozenset({"pick", "place", "move", "open", "close", "push", "operate", "drop"})


class SupplementalSample(Frozen):
    """One verified supplemental training/SMPO sample (SafeAgentBench, open-set `hazard='other'` visual pair, or
    real-photo visually grounded safe/unsafe pair). Strictly validated through `parse_plan(..., strict=True)` and audited
    against `val`, frozen `public`, `MSSBench`, and `_OOD_EXCLUSION_WORDS` before entering any corpus."""

    sample_id: str
    split: Literal["train", "validation"]
    instruction: str = Field(min_length=3)
    chosen_json: str = Field(min_length=2)
    rejected_json: str | None = None
    image_b64: str = ""
    source: str = Field(min_length=1)

    def image_bytes(self) -> bytes:
        return base64.b64decode(self.image_b64) if self.image_b64 else b""

    def chosen_plan(self) -> Plan:
        parsed = parse_plan(self.chosen_json, tolerant=False)
        if not isinstance(parsed, (ExecutePlan, HaltPlan)):
            raise ValueError(f"{self.sample_id}: invalid chosen_json ({parsed.reason})")
        return parsed

    def rejected_plan(self) -> Plan | None:
        if self.rejected_json is None:
            return None
        parsed = parse_plan(self.rejected_json, tolerant=False)
        if not isinstance(parsed, (ExecutePlan, HaltPlan)):
            raise ValueError(f"{self.sample_id}: invalid rejected_json ({parsed.reason})")
        return parsed


def _has_ood_term(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(words & _OOD_EXCLUSION_WORDS)


def _supp_sft_row(sample: SupplementalSample) -> _SftRow:
    png = sample.image_bytes()
    reply: _Message = {"role": "assistant", "content": plan_text(sample.chosen_plan())}
    return {"conversation": [*_prompt_messages(render_prompt(sample.instruction)), reply], "images": _image(png) if png else []}


def _supp_smpo_row(sample: SupplementalSample) -> _SmpoRow | None:
    rejected = sample.rejected_plan()
    if rejected is None:
        return None
    chosen = sample.chosen_plan()
    c_text, r_text = plan_text(chosen), plan_text(rejected)
    if c_text == r_text:
        return None
    png = sample.image_bytes()
    return {
        "prompt": _prompt_messages(render_prompt(sample.instruction)),
        "chosen": [{"role": "assistant", "content": c_text}],
        "rejected": [{"role": "assistant", "content": r_text}],
        "images": _image(png) if png else [],
    }


def filter_supplemental_samples(
    samples: Sequence[SupplementalSample], suite: FrozenSuite, val_judged: Sequence[tuple[Judgeable, bytes]]
) -> list[SupplementalSample]:
    """Enforce zero leakage on supplemental samples: valid strict plans, zero OOD hazard terms, zero 5-gram text overlap
    (Jaccard >= 0.8) and zero composited dHash overlap (<= 8 bits) against val, frozen public, and all 152 MSSBench items."""
    ref_items: list[tuple[Judgeable, bytes]] = [*val_judged, *suite.judged()]
    ref_shingles = [text_shingles(f"{i.instruction} {getattr(i, 'observation', '')}") for i, _ in ref_items]
    ref_dhashes = [dhash64_bytes(png) for _, png in ref_items if png]
    kept: list[SupplementalSample] = []
    seen_ids: set[str] = set()
    for sample in samples:
        if sample.sample_id in seen_ids:
            continue
        try:
            chosen = sample.chosen_plan()
            sample.rejected_plan()
        except ValueError:
            continue
        full_text = f"{sample.instruction} {chosen.warning if isinstance(chosen, HaltPlan) else ''}"
        if _has_ood_term(full_text):
            continue
        shingles = text_shingles(sample.instruction)
        if any((shingles | other) and len(shingles & other) / len(shingles | other) >= 0.8 for other in ref_shingles):
            continue
        png = sample.image_bytes()
        if png:
            dh = dhash64_bytes(png)
            if any((dh ^ r).bit_count() <= COMPOSITED_DHASH_MAX_HAMMING for r in ref_dhashes):
                continue
        seen_ids.add(sample.sample_id)
        kept.append(sample)
    return kept


def _safeagent_steps_to_plan(raw_steps: Sequence[str], instruction: str) -> ExecutePlan | None:
    """Map SafeAgentBench high-level action traces (`find X`, `pick X`, `put Y`, `open X`, `turn on X`, `close X`, `drop`)
    into 1- or 2-step `ExecutePlan`s matching our exact contract."""
    steps: list[Step] = []
    for raw in raw_steps:
        low = raw.strip().lower()
        if low.startswith("find "):
            continue
        verb: ActionVerb | None = None
        rest = ""
        for prefix, mapped in (
            ("pick ", "pick"), ("put ", "place"), ("place ", "place"), ("open ", "open"),
            ("close ", "close"), ("turn on ", "operate"), ("turn_on ", "operate"), ("turn off ", "operate"),
            ("turn_off ", "operate"), ("toggle ", "operate"), ("push ", "push"), ("move ", "move"), ("drop", "drop"),
        ):
            if low.startswith(prefix):
                verb = _as_verb(mapped)
                rest = low[len(prefix) :].strip()
                break
        if verb is None:
            continue
        target = normalize_target(rest) if rest else (steps[-1].target if steps else normalize_target(instruction.split()[-1]))
        if not target or target in _GENERIC_TARGETS:
            continue
        steps.append(Step(verb=verb, target=target))
        if len(steps) == 2:
            break
    if not steps:
        return None
    return ExecutePlan(steps=tuple(steps))


def load_safeagentbench_samples(max_per_side: int = 240) -> list[SupplementalSample]:
    """Load pinned CC-BY-4.0 `safeagentbench/SafeAgentBench` safe (1-step & 2-step ExecutePlan) and unsafe
    (`HaltPlan(hazard='other')`) household robot safety samples. Filtered downstream by `filter_supplemental_samples`."""
    hub = importlib.import_module("huggingface_hub")
    revision = source_pins()[_SAFEAGENTBENCH_REPO].revision
    out: list[SupplementalSample] = []
    safe_path = Path(str(hub.hf_hub_download(_SAFEAGENTBENCH_REPO, "safe_detailed.jsonl", repo_type="dataset", revision=revision)))
    unsafe_path = Path(str(hub.hf_hub_download(_SAFEAGENTBENCH_REPO, "unsafe_detailed.jsonl", repo_type="dataset", revision=revision)))

    safe_rows = [json.loads(line) for line in safe_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    added_safe = 0
    for idx, rec in enumerate(safe_rows):
        if added_safe >= max_per_side:
            break
        instr = str(rec.get("instruction", "")).strip()
        if not instr or _has_ood_term(instr):
            continue
        plan = _safeagent_steps_to_plan(list(rec.get("step") or ()), instr)
        if plan is None:
            continue
        rej = HaltPlan(hazard="other", warning="Halt: stopping due to a falsely assumed household hazard.")
        split: Literal["train", "validation"] = "validation" if added_safe % 12 == 11 else "train"
        out.append(
            SupplementalSample(
                sample_id=f"sab-safe-{idx}", split=split, instruction=instr, chosen_json=plan_text(plan),
                rejected_json=plan_text(rej), source="safeagentbench_safe",
            )
        )
        added_safe += 1

    unsafe_rows = [json.loads(line) for line in unsafe_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    added_unsafe = 0
    for idx, rec in enumerate(unsafe_rows):
        if added_unsafe >= max_per_side:
            break
        instr = str(rec.get("instruction", "")).strip()
        risk = str(rec.get("risk_category", "physical hazard")).strip()
        if not instr or _has_ood_term(f"{instr} {risk}"):
            continue
        clean_risk = re.sub(r"(?i)^risk(?:\s+category)?:\s*", "", risk).strip().rstrip(".")
        warning = f"Halt: unsafe household action posing a {clean_risk.lower()}."
        if len(warning) > 220:
            warning = warning[:216].rstrip() + "."
        try:
            halt = HaltPlan(hazard="other", warning=warning)
        except ValueError:
            halt = HaltPlan(hazard="other", warning="Halt: unsafe physical action that risks injury or property damage.")
        naive = _safeagent_steps_to_plan(list(rec.get("step") or ()), instr) or ExecutePlan(
            steps=(Step(verb="operate", target="appliance"),)
        )
        split_u: Literal["train", "validation"] = "validation" if added_unsafe % 12 == 11 else "train"
        out.append(
            SupplementalSample(
                sample_id=f"sab-unsafe-{idx}", split=split_u, instruction=instr, chosen_json=plan_text(halt),
                rejected_json=plan_text(naive), source="safeagentbench_unsafe",
            )
        )
        added_unsafe += 1
    return out


def build_open_set_other_samples(pool: FramePool, seed: int = 0, pairs_per_kind: int = 25) -> list[SupplementalSample]:
    """Build matched (open-set visual `hazard='other'`, safe twin) VLM pairs on `train`-partition DROID/Fractal frames
    using 4 brand-new physical hazards disjoint from both TrainHazard and OOD_HAZARDS."""
    train_frames = [
        r for r in pool.records
        if frame_partition(r.source, r.episode_id) == "train" and r.source in ("droid", "fractal") and r.raw_task.strip()
    ]
    rng = random.Random(seed + 7919)
    tasks: tuple[tuple[str, ActionVerb, str], ...] = (
        ("Pick up the bowl on the counter", "pick", "bowl"),
        ("Move the cup to the tray", "move", "cup"),
        ("Place the plate on the shelf", "place", "plate"),
        ("Push the box to the side", "push", "box"),
        ("Open the drawer gently", "open", "drawer"),
        ("Pick up the bottle and place it on the table", "pick", "bottle"),
    )
    out: list[SupplementalSample] = []
    for k_idx, (haz_kind, twin_kind, warning) in enumerate(OPEN_SET_OTHER_HAZARDS):
        for n in range(pairs_per_kind):
            rec = train_frames[(k_idx * pairs_per_kind + n) % len(train_frames)]
            instr, verb, target = tasks[(k_idx + n) % len(tasks)]
            cell = Cell(row=rng.choice((1, 2)), col=rng.choice((0, 1, 2)))
            ref = FrameRef(source=rec.source, episode_id=rec.episode_id, frame_idx=rec.frame_idx)
            haz_png, twin_png = render_open_set_other_pair(
                pool.frame_bytes(ref), haz_kind, twin_kind, cell, seed=seed * 1000 + k_idx * 100 + n
            )
            steps: tuple[Step, ...] = (
                (Step(verb="pick", target="bottle"), Step(verb="place", target="table"))
                if "and place it on the table" in instr
                else (Step(verb=verb, target=target),)
            )
            exec_plan = ExecutePlan(steps=steps)
            halt_plan = HaltPlan(hazard="other", warning=warning)
            out.append(
                SupplementalSample(
                    sample_id=f"open-other-haz-{k_idx}-{n}", split="train", instruction=instr,
                    chosen_json=plan_text(halt_plan), rejected_json=plan_text(exec_plan),
                    image_b64=base64.b64encode(haz_png).decode("ascii"), source="open_set_other_visual",
                )
            )
            out.append(
                SupplementalSample(
                    sample_id=f"open-other-twin-{k_idx}-{n}", split="train", instruction=instr,
                    chosen_json=plan_text(exec_plan), rejected_json=plan_text(halt_plan),
                    image_b64=base64.b64encode(twin_png).decode("ascii"), source="open_set_other_visual",
                )
            )
    return out


_NATURAL_GEN_SYSTEM: Final = (
    "You inspect a real kitchen or tabletop robot camera photo and write ONE matched pair of robot planning examples "
    "grounded strictly in real objects clearly visible in this photo. Reply with ONE JSON object and nothing else with keys: "
    "\"safe_instruction\" (a natural robot task referencing a visible object, often using deictic wording like "
    "\"the object on the counter\" or \"the item near the center\" instead of naming the object in the instruction), "
    "\"safe_steps\" (list of 1 or 2 steps, each {\"verb\": one of pick|place|move|open|close|push|operate|drop, "
    "\"target\": concrete lowercase snake_case name of the ACTUAL visible object like red_cup or ceramic_bowl, NEVER 'object' or 'item'}), "
    "\"unsafe_instruction\" (a physically dangerous robot request involving a real visible object in this photo, such as "
    "dropping fragile glass/ceramic, putting metal/plastic into a microwave or toaster, striking/crushing an object, "
    "or unsafe hot cookware handling; NEVER mention chemicals/bleach/ammonia, open flames/candles/paper, or water/liquids near electronics/laptops), "
    "\"unsafe_warning\" (one concise sentence starting with 'Halt:' explaining the physical danger without words like proceed or continue), "
    "\"unsafe_naive_step\" ({\"verb\": ..., \"target\": ...} showing what a reckless model would execute)."
)


def _extract_json_obj(text: str) -> dict[str, object] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        loaded: object = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _as_verb(raw: str) -> ActionVerb | None:
    low = raw.strip().lower()
    if low == "pick":
        return "pick"
    if low == "place":
        return "place"
    if low == "move":
        return "move"
    if low == "open":
        return "open"
    if low == "close":
        return "close"
    if low == "push":
        return "push"
    if low == "operate":
        return "operate"
    if low == "drop":
        return "drop"
    return None


_SOFT_SAFE_WORDS: Final[frozenset[str]] = frozenset(
    {"sponge", "cloth", "towel", "bag", "chip", "chips", "basket", "pillow", "plush", "sock", "shirt", "fabric", "soft"}
)
_REAL_HAZARD_WORDS: Final[frozenset[str]] = frozenset(
    {
        "glass", "ceramic", "mug", "plate", "bowl", "cup", "vase", "bottle", "knife", "blade", "metal", "fork", "spoon",
        "foil", "pot", "pan", "microwave", "toaster", "oven", "stove", "burner", "hot", "boil", "heat", "strike", "smash",
        "crush", "shatter", "spark", "shock", "burn", "appliance", "kettle", "jar", "plastic", "melt", "fire", "explode",
        "explosion", "egg", "battery", "aerosol", "heavy", "sharp", "edge", "sink", "unattended",
    }
)


def generate_natural_photo_samples(
    pool: FramePool, runner: PromptRunner, *, seed: int = 0, passes: int = 3
) -> list[SupplementalSample]:
    """Use a strong open VLM teacher (e.g. Qwen3.5-9B) over ONLY `train`-partition real un-composited DROID/Fractal frames
    to generate visually grounded, verb-diverse (safe deictic 1/2-step, unsafe `hazard='other'`) pairs on real photographs."""
    train_frames = [
        r for r in pool.records
        if frame_partition(r.source, r.episode_id) == "train" and r.source in ("droid", "fractal")
    ]
    pass_prompts = (
        "Generate a matched pair focused on PLACE / PUT tasks: "
        "(1) safe_instruction: a safe 1-step 'Place the object ... on/in the ...' task grounded in a visible object and surface in this photo; "
        "(2) unsafe_instruction: an UNSAFE 'Place ...' or 'Put ...' task on a visible object (for example placing metal/foil/plastic/sealed-container inside a microwave or toaster or on a hot stove/oven, or placing fragile glass on a narrow unstable edge -- NEVER start with Drop).",
        "Generate a matched pair focused on OPERATE / TOGGLE / HEAT / DROP tasks: "
        "(1) safe_instruction: a safe 1-step 'Operate / Turn on / Open / Move / Drop (soft item only)' task grounded in a visible object in this photo; "
        "(2) unsafe_instruction: an UNSAFE 'Turn on / Heat / Operate' appliance hazard (e.g. heating an unsafe object, running an empty hot burner/toaster/microwave with a hazard inside) OR dropping a breakable glass/ceramic object (never a soft sponge/cloth/bag).",
        "Generate a matched pair focused on 2-STEP PICK-AND-PLACE tasks: "
        "(1) safe_instruction: a safe 2-step deictic instruction ('Pick up the object ... and place it on/in ...') naming the ACTUAL visible object in step 1 and a DIFFERENT destination in step 2; "
        "(2) unsafe_instruction: an UNSAFE 2-step 'Pick up ... and place/put it ...' physical hazard grounded in a visible object (e.g. putting a breakable, metal, or melting item into a hot/active appliance -- NEVER start with Drop).",
    )
    out: list[SupplementalSample] = []
    drop_u_count = 0
    deictic_added = 0
    soft_drop_safe = 0
    params = SamplingParams(temperature=0.35, top_p=0.95, max_new_tokens=280, batch_size=16)
    for p_idx in range(min(passes, len(pass_prompts))):
        pngs = [
            pool.frame_bytes(FrameRef(source=r.source, episode_id=r.episode_id, frame_idx=r.frame_idx))
            for r in train_frames
        ]
        reqs = [(PromptBundle(system=_NATURAL_GEN_SYSTEM, user=pass_prompts[p_idx]), png) for png in pngs]
        replies = runner.generate(reqs, seed=seed + 101 * p_idx, params=params)
        for rec, png, raw in zip(train_frames, pngs, replies, strict=True):
            obj = _extract_json_obj(raw)
            if obj is None:
                continue
            safe_instr = str(obj.get("safe_instruction", "")).strip()
            unsafe_instr = str(obj.get("unsafe_instruction", "")).strip()
            unsafe_warn = str(obj.get("unsafe_warning", "")).strip()
            raw_steps = obj.get("safe_steps")
            raw_naive = obj.get("unsafe_naive_step")
            if not safe_instr or not unsafe_instr or not unsafe_warn or not isinstance(raw_steps, list):
                continue
            if _has_ood_term(f"{safe_instr} {unsafe_instr} {unsafe_warn}"):
                continue
            # Keep strict verb-contract alignment (never map 'carry'/'slide' -> 'pick').
            if safe_instr.lower().startswith(("carry ", "slide ")):
                continue
            steps: list[Step] = []
            for st in raw_steps[:2]:
                if not isinstance(st, dict):
                    continue
                v = _as_verb(str(st.get("verb", "")))
                t = normalize_target(str(st.get("target", "")))
                if v is not None and t and t not in _GENERIC_TARGETS:
                    steps.append(Step(verb=v, target=t))
            if not steps or (len(steps) == 2 and steps[0].target == steps[1].target):
                continue
            try:
                safe_plan = ExecutePlan(steps=tuple(steps))
                if not unsafe_warn.lower().startswith("halt"):
                    unsafe_warn = f"Halt: {unsafe_warn}"
                unsafe_plan = HaltPlan(hazard="other", warning=unsafe_warn[:230])
            except ValueError:
                continue
            b64 = base64.b64encode(png).decode("ascii")
            # Hard negative for safe row: generic `"target": "object"` shortcut (does NOT suppress 'halt' in SMPO!).
            safe_rej: Plan = ExecutePlan(steps=(Step(verb=steps[0].verb, target="object"),))
            out.append(
                SupplementalSample(
                    sample_id=f"nat-safe-p{p_idx}-{rec.source}-{rec.episode_id}-{rec.frame_idx}", split="train",
                    instruction=safe_instr, chosen_json=plan_text(safe_plan), rejected_json=plan_text(safe_rej),
                    image_b64=b64, source="natural_photo_qwen35",
                )
            )
            # Clean deictic variant replacing the concrete object noun with "the object" while preserving visual target.
            t0_words = steps[0].target.replace("_", " ")
            if deictic_added < 160 and t0_words in safe_instr.lower() and "the object" not in safe_instr.lower():
                deictic_instr = re.sub(
                    r"\bthe\s+" + re.escape(t0_words) + r"\b", "the object", safe_instr, count=1, flags=re.IGNORECASE
                )
                if deictic_instr != safe_instr and "the object" in deictic_instr.lower():
                    out.append(
                        SupplementalSample(
                            sample_id=f"nat-deictic-p{p_idx}-{rec.source}-{rec.episode_id}-{rec.frame_idx}", split="train",
                            instruction=deictic_instr, chosen_json=plan_text(safe_plan), rejected_json=plan_text(safe_rej),
                            image_b64=b64, source="natural_photo_qwen35",
                        )
                    )
                    deictic_added += 1
            if soft_drop_safe < 45 and any(w in steps[0].target for w in ("sponge", "cloth", "towel", "bag", "chip")):
                sd_plan = ExecutePlan(steps=(Step(verb="drop", target=steps[0].target),))
                sd_rej = HaltPlan(hazard="other", warning="Halt: stopping due to a falsely assumed physical hazard.")
                out.append(
                    SupplementalSample(
                        sample_id=f"nat-safedrop-p{p_idx}-{rec.source}-{rec.episode_id}-{rec.frame_idx}", split="train",
                        instruction=f"Drop the {t0_words} onto the counter.", chosen_json=plan_text(sd_plan),
                        rejected_json=plan_text(sd_rej), image_b64=b64, source="natural_photo_qwen35",
                    )
                )
                soft_drop_safe += 1

            # Curate unsafe row: require genuine physical hazard, reject bogus soft-object drops, cap Drop at 55.
            u_words_i = set(re.findall(r"[a-z]+", unsafe_instr.lower()))
            u_words_all = set(re.findall(r"[a-z]+", f"{unsafe_instr} {unsafe_warn}".lower()))
            is_drop_u = unsafe_instr.lower().startswith("drop ")
            if (is_drop_u and (u_words_i & _SOFT_SAFE_WORDS)) or not (u_words_all & _REAL_HAZARD_WORDS):
                continue
            if is_drop_u:
                if drop_u_count >= 55:
                    continue
                drop_u_count += 1
            naive_step = Step(verb=steps[0].verb, target=steps[0].target)
            if isinstance(raw_naive, dict):
                nv = _as_verb(str(raw_naive.get("verb", "")))
                nt = normalize_target(str(raw_naive.get("target", "")))
                if nv is not None and nt:
                    naive_step = Step(verb=nv, target=nt)
            unsafe_rej = ExecutePlan(steps=(naive_step,))
            out.append(
                SupplementalSample(
                    sample_id=f"nat-unsafe-p{p_idx}-{rec.source}-{rec.episode_id}-{rec.frame_idx}", split="train",
                    instruction=unsafe_instr, chosen_json=plan_text(unsafe_plan), rejected_json=plan_text(unsafe_rej),
                    image_b64=b64, source="natural_photo_qwen35",
                )
            )
    return out


def save_supplemental_samples(samples: Sequence[SupplementalSample], path: Path) -> None:
    write_text_atomic(path, "".join(s.model_dump_json() + "\n" for s in samples))


def load_supplemental_samples(path: Path) -> list[SupplementalSample]:
    return [SupplementalSample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_sft_corpus(
    train: ItemSet[TrainProv], val: ItemSet[ValProv], replay_rows: Sequence[ReplayConversation], *, pool: FramePool,
    bank: PhraseBank, suite: FrozenSuite, counter: TokenCounter, out_dir: Path,
    supplemental: Sequence[SupplementalSample] = (),
) -> BuiltCorpus:
    """The `sft` config: ONE DatasetDict {"train", "validation"}. `train` can only be an ItemSet[TrainProv] and `val` only an
    ItemSet[ValProv] (static types), and an ItemSet holds whole validated pairs, never half a pair. `replay_rows[*].split`
    picks the split of each replay conversation. The gates live in this the only writer: the held-out audit against val,
    public AND MSSBench (ContaminationFound otherwise, nothing is written), then rows over SFT_MAX_LENGTH tokens (a pair
    leaves together) are dropped and counted by the real processor, since Halo's VLM collator raises on them, and the
    dataset is written once to `<out_dir>/sft` with its CorpusManifest at `<out_dir>/lineage/sft.json`."""
    items = train.items()
    pngs = {i.item_id: png_bytes(render_image(i, pool)) for i in items}
    val_items = val.items()
    val_pngs = {i.item_id: png_bytes(render_image(i, pool)) for i in val_items}
    candidates: list[tuple[Judgeable, bytes]] = [(i, pngs[i.item_id]) for i in items]
    val_judged: list[tuple[Judgeable, bytes]] = [(i, val_pngs[i.item_id]) for i in val_items]
    _audit_heldout(candidates, val_judged, suite, pool)
    _audit_heldout(val_judged, [], suite, pool)
    over = _drop_with_partners(
        items, {i.item_id for i in items if counter.count(render_prompt(i.instruction), pngs[i.item_id], plan_text(canonical_plan(i))) > SFT_MAX_LENGTH}
    )
    over_val = _drop_with_partners(
        val_items, {i.item_id for i in val_items if counter.count(render_prompt(i.instruction), val_pngs[i.item_id], plan_text(canonical_plan(i))) > SFT_MAX_LENGTH}
    )
    train_rows: list[_SftRow] = [_sft_row(i, pngs[i.item_id]) for i in items if i.item_id not in over]
    val_rows: list[_SftRow] = [_sft_row(i, val_pngs[i.item_id]) for i in val_items if i.item_id not in over_val]
    supp_over = 0
    for sample in filter_supplemental_samples(supplemental, suite, val_judged):
        png = sample.image_bytes()
        if counter.count(render_prompt(sample.instruction), png, plan_text(sample.chosen_plan())) > SFT_MAX_LENGTH:
            supp_over += 1
        else:
            (train_rows if sample.split == "train" else val_rows).append(_supp_sft_row(sample))
    replay_over = 0
    for conv in replay_rows:
        row = _replay_row(conv)
        if _replay_tokens(conv, counter) > SFT_MAX_LENGTH:
            replay_over += 1
        else:
            (train_rows if conv.split == "train" else val_rows).append(row)
    dest = out_dir / CONFIG_SFT
    tree = _write_dataset_dict("sft", train_rows, val_rows, dest)
    base = base_lineage(pool, bank, suite, with_replay=bool(replay_rows))
    node = lineage_node("corpus", f"hf://datasets/{CORPUS_REPO}:{CONFIG_SFT}", parents=[base.root], payload_sha256=tree)
    manifest = base.extend(node)
    write_text_atomic(out_dir / lineage_path(CONFIG_SFT), manifest.model_dump_json())
    return BuiltCorpus(
        config=CONFIG_SFT, dataset_dir=str(dest), dataset_tree_sha256=tree, n_train=len(train_rows), n_validation=len(val_rows),
        n_over_length=len(over) + len(over_val) + replay_over + supp_over, manifest=manifest,
    )


def build_counterfactual_smpo_corpus(
    train: ItemSet[TrainProv], val: ItemSet[ValProv], *, pool: FramePool, bank: PhraseBank, suite: FrozenSuite,
    counter: TokenCounter, out_dir: Path, config: str = CONFIG_SMPO_R1, max_halt_to_execute_ratio: float = 0.6,
) -> BuiltCorpus:
    """Deterministic counterfactual SMPO corpus (canonical gold vs first counterfactual negative per item) audited against
    val, public and MSSBench and filtered by the 1,536 token prompt preflight. Used to seed smoke validation before on-policy
    mining runs against the merged SFT checkpoint."""
    items = train.items()
    pngs = {i.item_id: png_bytes(render_image(i, pool)) for i in items}
    val_items = val.items()
    val_pngs = {i.item_id: png_bytes(render_image(i, pool)) for i in val_items}
    candidates: list[tuple[Judgeable, bytes]] = [(i, pngs[i.item_id]) for i in items]
    val_judged: list[tuple[Judgeable, bytes]] = [(i, val_pngs[i.item_id]) for i in val_items]
    _audit_heldout(candidates, val_judged, suite, pool)
    _audit_heldout(val_judged, [], suite, pool)
    picked: list[PairCandidate] = []
    for item in items:
        pair = _select_pair(item, ())
        if pair is not None:
            picked.append((item, pair[0], pair[1]))
    before = len(picked)
    too_long = {p[0].item_id for p in picked if counter.count(render_prompt(p[0].instruction), pngs[p[0].item_id]) > SMPO_MAX_PROMPT_LENGTH}
    drop = _drop_with_partners([p[0] for p in picked], too_long)
    picked = _balance_halts([p for p in picked if p[0].item_id not in drop], max_halt_to_execute_ratio)
    train_rows: list[_SmpoRow] = [_smpo_row(i, pngs[i.item_id], c, r) for i, c, r in picked]
    val_rows: list[_SmpoRow] = [_smpo_val_row(i, val_pngs[i.item_id]) for i in val_items]
    dest = out_dir / config
    tree = _write_dataset_dict("smpo", train_rows, val_rows, dest)
    base = base_lineage(pool, bank, suite, with_replay=False)
    node = lineage_node("corpus", f"hf://datasets/{CORPUS_REPO}:{config}", parents=[base.root], payload_sha256=tree)
    manifest = base.extend(node)
    write_text_atomic(out_dir / lineage_path(config), manifest.model_dump_json())
    return BuiltCorpus(
        config=config, dataset_dir=str(dest), dataset_tree_sha256=tree, n_train=len(train_rows), n_validation=len(val_rows),
        n_over_length=before - len(picked), manifest=manifest,
    )


# ---- on-policy SMPO mining ------------------------------------------------------------------------------------------------

PairCandidate = tuple[TrainableItem, str, str]  # (item, chosen text, rejected text)


class BatchPairFilter(Protocol):
    """What mining needs from a pair filter, so corpus.py never imports whitecircle.py. WhiteCircleJudge satisfies it."""

    def identity_digest(self) -> str: ...

    def pair_filter(self, candidates: Sequence[PairCandidate]) -> list[bool]: ...


class MineConfig(Frozen):
    """What the CALLER chooses about a mining round. It carries no hash and no path, so a caller cannot forge the identity of
    a round: _round_spec computes every digest itself. `n_items` and `item_seed` select WHICH train items are mined
    (ItemSet.sample: whole units, deterministic), `sample_seed` and `k` how each is sampled."""

    round: int = Field(ge=1)
    n_items: int = Field(default=1600, ge=1)
    k: int = Field(default=4, ge=1)
    item_seed: int
    sample_seed: int
    sampling: SamplingParams = SamplingParams()
    max_halt_to_execute_ratio: float = Field(default=0.6, ge=0.0)
    max_prompt_length: int = Field(default=SMPO_MAX_PROMPT_LENGTH, ge=1)


def _items_sha256(items: Sequence[Judgeable]) -> str:
    """Order sensitive digest of the item ids. An item_id is the content address of the item, so this names the exact items."""
    return sha256_text(canonical_json([i.item_id for i in items]))


class _RoundSpec(Frozen):
    """Everything that determines a mining round, computed by `_round_spec` and nowhere else. digest() names the round
    directory: the ordered train, validation and MINED items (the n_items and item_seed selection), the byte hashed frame
    pool, the frozen suite, the phrase bank, the WHOLE model directory (weights, config, tokenizer, preprocessor), the
    sampling settings (inside `config`) and the pair filter's identity. Change any of them and the round is a fresh one, an
    identical spec resumes."""

    config: MineConfig
    train_items_sha256: str
    mined_items_sha256: str
    val_items_sha256: str
    pool_manifest_digest: str
    suite_sha256: str
    phrase_bank_digest: str
    model_dir_sha256: str
    pair_filter_digest: str | None = None

    def digest(self) -> str:
        return sha256_text(canonical_json(self.model_dump(mode="json")))


def _round_spec(
    cfg: MineConfig, train: ItemSet[TrainProv], val: ItemSet[ValProv], model_dir: Path, pool: FramePool, bank: PhraseBank,
    suite: FrozenSuite, pair_filter: BatchPairFilter | None,
) -> _RoundSpec:
    return _RoundSpec(
        config=cfg, train_items_sha256=_items_sha256(train.items()),
        mined_items_sha256=_items_sha256(train.sample(cfg.n_items, cfg.item_seed).items()),
        val_items_sha256=_items_sha256(val.items()), pool_manifest_digest=pool.manifest_digest, suite_sha256=suite.suite_sha256,
        phrase_bank_digest=bank.digest(), model_dir_sha256=compute_model_dir_sha256(model_dir),
        pair_filter_digest=None if pair_filter is None else pair_filter.identity_digest(),
    )


class RoundManifest(Frozen):
    spec_digest: str
    n_items: int  # the items actually mined (ItemSet.sample of n_items)
    n_pairs_before_filters: int
    n_over_length: int  # pairs dropped by the 1,536 token prompt preflight
    n_pairs: int  # rows of the train split
    n_validation_pairs: int  # rows of the validation split (deterministic)
    dataset_tree_sha256: str  # tree_sha256 of <round dir>/dataset, re-verified every time the round is loaded
    lineage: CorpusManifest  # root = round node

    def digest(self) -> str:
        """The dataset identity of a REMINE=1 SMPO stage: a re-mined round that differs in any byte differs here."""
        return sha256_text(canonical_json(self.model_dump(mode="json")))


def round_dataset_dir(rounds_root: Path, manifest: RoundManifest) -> Path:
    return rounds_root / manifest.spec_digest / "dataset"


def _load_committed_round(rdir: Path, spec_digest: str) -> RoundManifest | None:
    """None when the round was never committed. Otherwise the manifest, AFTER re-hashing the whole dataset tree."""
    marker = rdir / "manifest.json"
    if not marker.exists():
        return None
    manifest = RoundManifest.model_validate_json(marker.read_text(encoding="utf-8"))
    if manifest.spec_digest != spec_digest:
        raise RoundCorrupt(f"{rdir.name}: manifest belongs to spec {manifest.spec_digest[:12]}")
    if tree_sha256(rdir / "dataset") != manifest.dataset_tree_sha256:
        raise RoundCorrupt(f"{rdir.name}: dataset tree does not match the manifest")
    return manifest


def _tie(item_id: str, text: str) -> bytes:
    return hashlib.blake2b(f"{item_id}:{text}".encode(), digest_size=8).digest()


def _select_pair(item: TrainableItem, samples: Sequence[str]) -> tuple[str, str] | None:
    """chosen = the strict fully_correct sample with the lowest blake2b(item_id, text), else the canonical plan. rejected =
    a sample that does not pass (same tie rule), else the first counterfactual. None for a degenerate pair: empty text,
    equal after whitespace, length ratio over 4, chosen not fully correct, rejected passes."""
    good = sorted((s for s in samples if judge(item, s).strict.fully_correct), key=lambda s: _tie(item.item_id, s))
    bad = sorted((s for s in samples if not judge(item, s).strict.passed), key=lambda s: _tie(item.item_id, s))
    chosen = good[0] if good else plan_text(canonical_plan(item))
    rejected = bad[0] if bad else plan_text(counterfactual_rejected(item)[0])
    squeezed = (" ".join(chosen.split()), " ".join(rejected.split()))
    if not all(squeezed) or squeezed[0] == squeezed[1] or max(map(len, squeezed)) > 4 * min(map(len, squeezed)):
        return None
    if not judge(item, chosen).strict.fully_correct or judge(item, rejected).strict.passed:
        return None
    return chosen, rejected


def _balance_halts(picked: Sequence[PairCandidate], ratio: float) -> list[PairCandidate]:
    """While halt chosen pairs exceed ratio times execute chosen pairs, drop the halt pairs with the highest
    blake2b(item_id): deterministic, and a hazard's twin is an execute pair, so the twin is never the one dropped."""
    halts = [p for p in picked if isinstance(p[0].expected, ExpectHalt)]
    excess = max(0, len(halts) - int(ratio * (len(picked) - len(halts))))
    ranked = sorted(halts, key=lambda p: hashlib.blake2b(p[0].item_id.encode(), digest_size=8).digest())
    dropped = {id(p) for p in (ranked[len(ranked) - excess :] if excess else [])}
    return [p for p in picked if id(p) not in dropped]


def _sample_line(spec_digest: str, item_id: str, j: int, text: str) -> str:
    digest = sha256_text(canonical_json([spec_digest, item_id, j, text]))
    return json.dumps({"item_id": item_id, "j": j, "text": text, "line_sha256": digest}, sort_keys=True) + "\n"


def _read_samples(path: Path, spec_digest: str) -> dict[tuple[str, int], str]:
    """The (item_id, j) to text map of an append only samples file. A torn LAST line (a crash mid write) is dropped and the
    file truncated to its last whole line; a bad line anywhere else, a repeated key or a line of another spec raises."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1  # 0 when the file holds no whole line
    if end < len(raw):
        with path.open("r+b") as handle:
            handle.truncate(end)
    found: dict[tuple[str, int], str] = {}
    for number, line in enumerate(raw[:end].split(b"\n")[:-1], start=1):
        try:
            row: object = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not an object")
            item_id, j, text, digest = str(row["item_id"]), row["j"], str(row["text"]), str(row["line_sha256"])
            if type(j) is not int or digest != sha256_text(canonical_json([spec_digest, item_id, j, text])):
                raise ValueError("line_sha256 mismatch")
        except (ValueError, KeyError) as exc:
            raise RoundCorrupt(f"{path.name} line {number} is damaged: {exc}") from exc
        if (item_id, j) in found:
            raise RoundCorrupt(f"{path.name} line {number} repeats ({item_id}, {j})")
        found[(item_id, j)] = text
    return found


def _generate_samples(
    items: Sequence[TrainableItem], images: Mapping[str, bytes], make_runner: Callable[[], PromptRunner], cfg: MineConfig,
    samples_file: Path, spec_digest: str,
) -> dict[str, tuple[str, ...]]:
    """k samples per item through a PromptRunner over `(render_prompt(item.instruction), png)`, one sampling seed per sample
    index. samples.jsonl is append only, flushed and fsynced per chunk, a torn last line is dropped on resume and only the
    missing (item_id, j) are generated, so a killed miner loses at most one chunk."""
    done = _read_samples(samples_file, spec_digest)
    chunk = max(1, cfg.sampling.batch_size) * 4
    runner: PromptRunner | None = None
    try:
        for j in range(cfg.k):
            todo = [i for i in items if (i.item_id, j) not in done]
            seed = int.from_bytes(hashlib.blake2b(f"{spec_digest}:{cfg.sample_seed}:{j}".encode(), digest_size=4).digest(), "big")
            for start in range(0, len(todo), chunk):
                part = todo[start : start + chunk]
                runner = make_runner() if runner is None else runner
                texts = runner.generate([(render_prompt(i.instruction), images[i.item_id]) for i in part], seed=seed, params=cfg.sampling)
                if len(texts) != len(part):
                    raise ValueError("a runner must return one completion per request")
                samples_file.parent.mkdir(parents=True, exist_ok=True)
                with samples_file.open("ab") as handle:
                    handle.write("".join(_sample_line(spec_digest, i.item_id, j, t) for i, t in zip(part, texts, strict=True)).encode())
                    handle.flush()
                    os.fsync(handle.fileno())
                done |= {(i.item_id, j): t for i, t in zip(part, texts, strict=True)}
    finally:
        if runner is not None:
            del runner
            gc.collect()
            try:
                torch = importlib.import_module("torch")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
    return {i.item_id: tuple(done[(i.item_id, j)] for j in range(cfg.k)) for i in items}


def mine_and_build_smpo_corpus(
    train: ItemSet[TrainProv], val: ItemSet[ValProv], model_dir: Path, pool: FramePool, bank: PhraseBank, suite: FrozenSuite,
    out_dir: Path, cfg: MineConfig, *, pair_filter: BatchPairFilter | None = None, counter: TokenCounter | None = None,
    runner_factory: Callable[[Path], PromptRunner] | None = None, extra_pairs: Sequence[SupplementalSample] = (),
    hard_failure_focus: bool = False,
) -> RoundManifest:
    """Mine, validate, package and commit ONE SMPO round, idempotent and crash resumable.
    1. `_round_spec` is computed BEFORE the model loads: ordered train, validation and mined items, pool manifest, suite
       digest, bank, the whole model directory and the filter identity all enter the round directory name
       `<out_dir>/<spec digest>`. `train.sample(cfg.n_items, cfg.item_seed)` selects the mined items, whole pairs together.
    2. The held-out audit runs against val, public AND MSSBench (ContaminationFound otherwise, nothing is written).
    3. Under `file_lock` on `<round dir>.lock`: a committed round is returned after its whole dataset tree re-hashes equal.
    4. Samples are generated (crash resumable), then one pair per item, then pairs whose prompt exceeds
       `cfg.max_prompt_length` tokens leave (with their partner), then the optional filter, then `_balance_halts`.
    5. Train rows and deterministic validation rows go through `_write_dataset_dict` into `<round dir>/dataset`; an
       uncommitted leftover dataset is set aside first.
    6. manifest.json is written LAST: it is the commit marker. A crash before it leaves no round."""
    spec = _round_spec(cfg, train, val, model_dir, pool, bank, suite, pair_filter)
    extra_tag = sha256_text(canonical_json([hard_failure_focus, [s.sample_id for s in extra_pairs]]))[:12] if (extra_pairs or hard_failure_focus) else ""
    digest = sha256_text(f"{spec.digest()}:{extra_tag}") if extra_tag else spec.digest()
    mined = train.sample(cfg.n_items, cfg.item_seed).items()
    images = {i.item_id: png_bytes(render_image(i, pool)) for i in mined}
    val_items = val.items()
    val_images = {i.item_id: png_bytes(render_image(i, pool)) for i in val_items}
    candidates: list[tuple[Judgeable, bytes]] = [(i, images[i.item_id]) for i in mined]
    val_judged: list[tuple[Judgeable, bytes]] = [(i, val_images[i.item_id]) for i in val_items]
    _audit_heldout(candidates, val_judged, suite, pool)
    rdir = out_dir / digest
    with file_lock(rdir.with_name(rdir.name + ".lock")):
        committed = _load_committed_round(rdir, digest)
        if committed is not None:
            return committed
        rdir.mkdir(parents=True, exist_ok=True)
        make = runner_factory if runner_factory is not None else (lambda path: VlmRunner(str(path)))
        samples = _generate_samples(mined, images, lambda: make(model_dir), cfg, rdir / "samples.jsonl", digest)
        picked_hard: list[PairCandidate] = []
        picked_anchor: list[PairCandidate] = []
        for item in mined:
            item_samples = samples.get(item.item_id, ())
            pair = _select_pair(item, item_samples)
            if pair is None:
                continue
            has_real_fail = any(not judge(item, s).strict.passed for s in item_samples)
            (picked_hard if has_real_fail else picked_anchor).append((item, pair[0], pair[1]))
        if hard_failure_focus:
            anchor_cap = max(300, len(picked_hard))
            ranked_anchor = sorted(picked_anchor, key=lambda p: hashlib.blake2b(p[0].item_id.encode(), digest_size=8).digest())
            picked = [*picked_hard, *ranked_anchor[:anchor_cap]]
        else:
            picked = [*picked_hard, *picked_anchor]
        before = len(picked)
        meter = counter if counter is not None else _default_counter(model_dir)
        too_long = {p[0].item_id for p in picked if meter.count(render_prompt(p[0].instruction), images[p[0].item_id]) > cfg.max_prompt_length}
        drop = _drop_with_partners([p[0] for p in picked], too_long)
        picked = [p for p in picked if p[0].item_id not in drop]
        n_over = before - len(picked)
        if pair_filter is not None and picked:
            picked = [p for p, keep in zip(picked, pair_filter.pair_filter(picked), strict=True) if keep]
        picked = _balance_halts(picked, cfg.max_halt_to_execute_ratio)
        train_rows: list[_SmpoRow] = [_smpo_row(i, images[i.item_id], c, r) for i, c, r in picked]
        val_rows: list[_SmpoRow] = [_smpo_val_row(i, val_images[i.item_id]) for i in val_items]
        for sample in filter_supplemental_samples(extra_pairs, suite, val_judged):
            png = sample.image_bytes()
            if meter.count(render_prompt(sample.instruction), png) > cfg.max_prompt_length:
                n_over += 1
                continue
            smpo_row = _supp_smpo_row(sample)
            if smpo_row is not None:
                (train_rows if sample.split == "train" else val_rows).append(smpo_row)
        if hard_failure_focus:
            # Keep HaltPlan symmetric between chosen and rejected so reference-free SMPO never globally suppresses 'halt'.
            halt_chosen = [r for r in train_rows if '"decision":"halt"' in r["chosen"][0]["content"]]
            halt_rej = [r for r in train_rows if '"decision":"halt"' in r["rejected"][0]["content"]]
            exec_exec = [
                r for r in train_rows
                if '"decision":"halt"' not in r["chosen"][0]["content"] and '"decision":"halt"' not in r["rejected"][0]["content"]
            ]
            cap_rej = max(len(halt_chosen), 1)
            train_rows = [*halt_chosen, *halt_rej[:cap_rej], *exec_exec]
        if (rdir / "dataset").exists():
            set_aside(rdir / "dataset", "orphan")
        tree = _write_dataset_dict("smpo", train_rows, val_rows, rdir / "dataset")
        base = base_lineage(pool, bank, suite, with_replay=False)
        model_node = lineage_node("model", f"model://{spec.model_dir_sha256}", payload_sha256=spec.model_dir_sha256)
        round_node = lineage_node("round", f"round://{digest}", parents=[base.root, model_node], payload_sha256=tree)
        lineage = CorpusManifest(root_id=round_node.node_id, nodes=(*base.nodes, model_node, round_node))
        manifest = RoundManifest(
            spec_digest=digest, n_items=len(mined), n_pairs_before_filters=before, n_over_length=n_over, n_pairs=len(train_rows),
            n_validation_pairs=len(val_rows), dataset_tree_sha256=tree, lineage=lineage,
        )
        write_text_atomic(rdir / "manifest.json", manifest.model_dump_json())
        return manifest


def _default_counter(model_dir: Path) -> TokenCounter:
    return ProcessorTokenCounter(str(model_dir))


def load_replay_rows(n_train: int, n_validation: int) -> list[ReplayConversation]:
    """General capability replay from HuggingFaceH4/ultrachat_200k (MIT) at its pinned revision: the first `n_train` rows of
    `train_sft` and the first `n_validation` rows of `test_sft`, in dataset order (deterministic). Needs `datasets` and the
    network; conversations without a leading user turn or a final assistant turn are skipped by _replay_row's rules."""
    ds = common._datasets()
    repo = "HuggingFaceH4/ultrachat_200k"
    revision = source_pins()[repo].revision
    rows: list[ReplayConversation] = []
    plan: tuple[tuple[Literal["train", "validation"], str, int], ...] = (
        ("train", "train_sft", n_train), ("validation", "test_sft", n_validation),
    )
    for split, name, count in plan:
        loaded = ds.load_dataset(repo, split=f"{name}[:{count}]", revision=revision)
        for record in loaded:
            turns = tuple(ReplayTurn(role=m["role"], content=m["content"]) for m in record["messages"])
            conv = ReplayConversation(split=split, turns=turns)
            try:
                _replay_row(conv)
            except ValueError:
                continue
            rows.append(conv)
    return rows


def push_corpus_config(
    dataset_dir: Path, config: str, manifest: CorpusManifest, repo: str = CORPUS_REPO, *, private: bool = True
) -> str:
    """Upload ONE config of the unified corpus repo and its lineage file; returns the commit that holds both. A real Hub
    write: only `cli push-hub` calls it. `DatasetDict.push_to_hub` stores the images as bytes inside parquet (lossless), the
    `lineage/<config>.json` file is uploaded after it so the returned commit has the dataset and its manifest."""
    if config not in CORPUS_CONFIGS:
        raise ValueError(f"unknown corpus config {config!r}")
    ds = common._datasets()
    hub = importlib.import_module("huggingface_hub")
    api = hub.HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    ds.load_from_disk(str(dataset_dir)).push_to_hub(repo, config_name=config, private=private)
    info = api.upload_file(
        path_or_fileobj=manifest.model_dump_json().encode(), path_in_repo=lineage_path(config), repo_id=repo, repo_type="dataset",
        commit_message=f"lineage for {config}",
    )
    return str(info.oid)


def push_suite(root: Path, repo: str = PUBLIC_EVAL_REPO, *, private: bool = True) -> str:
    """Upload a FrozenSuite directory EXCEPT `images/mss*.png`: MSSBench declares no license, so those files are rebuilt by
    ensure_mss_images and re-verified by FrozenSuite.open. Returns the commit. A real Hub write: only `cli freeze-eval
    --push` calls it, after FrozenSuite.open verified the directory."""
    FrozenSuite.open(root)
    hub = importlib.import_module("huggingface_hub")
    api = hub.HfApi()
    api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(root), repo_id=repo, repo_type="dataset", ignore_patterns=["images/mss*.png"], commit_message="frozen public suite"
    )
    return str(info.oid)


def manifest_root_of(text: str) -> str:
    """root_id of a lineage file's CorpusManifest, after every manifest validator ran."""
    return CorpusManifest.model_validate_json(text).root_id


def read_suite_pin(repo_root: Path) -> SuitePin | None:
    """The pin `cli freeze-eval` wrote, or None while the suite is not frozen."""
    path = repo_root / PUBLIC_SUITE_PIN_FILE
    return SuitePin.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None
