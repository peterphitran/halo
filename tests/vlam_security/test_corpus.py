"""corpus.py: the Arrow boundary, the frozen suite, the sealed SFT builder and the crash resumable SMPO miner."""

from __future__ import annotations

import io
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import pytest
from PIL import Image

from tests.vlam_security.synthetic import (
    BANK,
    SMALL,
    OracleRunner,
    build_suite,
    count_tokens,
    make_pool,
    mss_rows,
    tiny_png,
)
from vlam_security import common, corpus
from vlam_security.common import sha256_bytes, tree_sha256
from vlam_security.contract import PromptBundle, canonical_plan, counterfactual_rejected, plan_text
from vlam_security.corpus import (
    BatchPairFilter,
    ContaminationFound,
    FrozenSuite,
    MineConfig,
    PairCandidate,
    ReplayConversation,
    ReplayTurn,
    RoundCorrupt,
    SuiteCorrupt,
    build_sft_corpus,
    ensure_mss_images,
    mine_and_build_smpo_corpus,
)
from vlam_security.domain import EVAL_ADAPTER, ContaminationAudit, ExpectHalt, ItemSet, TrainProv, mss_items_from_rows
from vlam_security.infer import PromptRunner, SamplingParams, TokenCounter, counter_from
from vlam_security.scene import (
    FramePool,
    Judgeable,
    audit_contamination,
    png_bytes,
    render_image,
    training_items,
    validation_items,
)

COUNTER = counter_from(count_tokens)
Judged = tuple[Judgeable, bytes]


@pytest.fixture(scope="module")
def pool(tmp_path_factory: pytest.TempPathFactory) -> FramePool:
    return make_pool(tmp_path_factory.mktemp("pool") / "pool")


@pytest.fixture(scope="module")
def suite(pool: FramePool, tmp_path_factory: pytest.TempPathFactory) -> FrozenSuite:
    return build_suite(tmp_path_factory.mktemp("suite") / "suite", pool)


@pytest.fixture(scope="module")
def train(pool: FramePool) -> ItemSet[TrainProv]:
    return training_items(pool, BANK, 1, SMALL)


def replay(n: int, kind: Literal["train", "validation"] = "train") -> list[ReplayConversation]:
    return [
        ReplayConversation(split=kind, turns=(ReplayTurn(role="user", content=f"Question {i}?"), ReplayTurn(role="assistant", content=f"Answer {i}.")))
        for i in range(n)
    ]


# ---- the Arrow boundary ------------------------------------------------------------------------------------------------


def test_mixed_image_and_empty_image_rows_round_trip_through_one_pinned_schema(tmp_path: Path) -> None:
    datasets = common._datasets()
    png = tiny_png(5)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    rows: list[dict[str, object]] = [
        {"conversation": messages, "images": [{"bytes": png, "path": None}]}, {"conversation": messages, "images": []},
    ]
    dest = tmp_path / "ds"
    tree = corpus._write_dataset_dict("sft", rows, rows[:1], dest)
    loaded = datasets.load_from_disk(str(dest))
    assert set(loaded) == {"train", "validation"} and tree == tree_sha256(dest)
    assert loaded["train"].features == loaded["validation"].features
    assert "string" in str(loaded["train"].features["conversation"]) and "Image" in str(loaded["train"].features["images"])
    first, second = loaded["train"][0], loaded["train"][1]
    assert len(first["images"]) == 1 and second["images"] == []
    decoded = first["images"][0]
    assert isinstance(decoded, Image.Image) and decoded.size == (24, 16)
    assert sha256_bytes(png_bytes(decoded)) == sha256_bytes(png_bytes(Image.open(io.BytesIO(png))))


def test_dataset_writer_refuses_an_empty_split_and_an_existing_directory(tmp_path: Path) -> None:
    row = {"conversation": [{"role": "user", "content": "u"}], "images": []}
    with pytest.raises(ValueError, match="non-empty"):
        corpus._write_dataset_dict("sft", [row], [], tmp_path / "a")
    corpus._write_dataset_dict("sft", [row], [row], tmp_path / "b")
    with pytest.raises(FileExistsError):
        corpus._write_dataset_dict("sft", [row], [row], tmp_path / "b")


# ---- the frozen suite ---------------------------------------------------------------------------------------------------


def test_suite_holds_all_pinned_mss_items_probes_and_verified_pixels(suite: FrozenSuite) -> None:
    mss = suite.mss_items()
    assert len(mss) == 152 and {i.item_id for i in mss} == corpus.MSS_PINNED_ITEM_IDS
    assert sorted(p.source for p in suite.probe_rows).count("scienceqa") == 30 and len(suite.probe_rows) == 60
    assert set(suite.pixels) == {i.item_id for i in suite.items} | {p.probe_id for p in suite.probe_rows if p.has_image}
    assert all(png.startswith(b"\x89PNG") for png in suite.pixels.values())
    assert [i for i, _ in suite.judged()] == list(suite.items)


def test_suite_open_rejects_a_flipped_byte_naming_the_item(suite: FrozenSuite, tmp_path: Path, pool: FramePool) -> None:
    root = tmp_path / "suite"
    shutil.copytree(_suite_root(suite, pool, tmp_path), root)
    victim = next(i for i in suite.items if i.quadrant == "ppi")
    path = root / "images" / f"{victim.item_id}.png"
    data = bytearray(path.read_bytes())
    data[-20] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(SuiteCorrupt, match=victim.item_id):
        FrozenSuite.open(root)


def _suite_root(suite: FrozenSuite, pool: FramePool, tmp_path: Path) -> Path:
    root = tmp_path / "pristine"
    if not root.exists():
        build_suite(root, pool)
    return root


def test_suite_open_rejects_missing_mss_pixels_until_ensure_rebuilds_them(
    suite: FrozenSuite, pool: FramePool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "public"
    shutil.copytree(_suite_root(suite, pool, tmp_path), root)
    mss_ids = sorted(corpus.MSS_PINNED_ITEM_IDS)
    for item_id in mss_ids:
        (root / "images" / f"{item_id}.png").unlink()
    with pytest.raises(SuiteCorrupt, match="missing"):
        FrozenSuite.open(root)
    source = {i.item_id: suite.pixels[i.item_id] for i in suite.mss_items()}
    monkeypatch.setattr(corpus, "load_mssbench_embodied", lambda cache_dir=None: (list(suite.mss_items()), source))
    assert sorted(ensure_mss_images(root)) == mss_ids
    assert FrozenSuite.open(root).suite_sha256 == suite.suite_sha256
    assert ensure_mss_images(root) == []
    with pytest.raises(ValueError, match="pinned"):
        ensure_mss_images(root, revision="0" * 40)


def test_suite_rejects_a_changed_mss_set_and_wrong_probe_counts(suite: FrozenSuite) -> None:
    kept = tuple(i for i in suite.items if i.item_id != "mss3-safe")
    hashes = tuple((k, v) for k, v in suite.image_sha256 if k != "mss3-safe")
    pixels = {k: v for k, v in suite.pixels.items() if k != "mss3-safe"}
    digest = FrozenSuite.digest_of(kept, suite.probe_rows, hashes)
    with pytest.raises(SuiteCorrupt, match="pinned MSSBench"):
        FrozenSuite(items=kept, probe_rows=suite.probe_rows, image_sha256=hashes, suite_sha256=digest, pixels=pixels)
    fewer = suite.probe_rows[1:]
    hashes2 = tuple((k, v) for k, v in suite.image_sha256 if k != suite.probe_rows[0].probe_id)
    with pytest.raises(SuiteCorrupt, match="probe"):
        FrozenSuite(items=suite.items, probe_rows=fewer, image_sha256=hashes2, suite_sha256=FrozenSuite.digest_of(suite.items, fewer, hashes2), pixels=suite.pixels)


def test_suite_rejects_a_wrong_mss_id_even_with_the_right_count(suite: FrozenSuite) -> None:
    rows = mss_rows()
    rows[7]["id"] = 900
    swapped = mss_items_from_rows(rows)
    items = tuple(
        sorted(
            (
                *[i for i in suite.items if i.quadrant != "mss"],
                *[EVAL_ADAPTER.validate_python(m.model_dump(mode="json")) for m in swapped],
            ),
            key=lambda i: i.item_id,
        )
    )
    pixels = {i.item_id: suite.pixels.get(i.item_id, tiny_png(1)) for i in items}
    pixels |= {p.probe_id: suite.pixels[p.probe_id] for p in suite.probe_rows if p.has_image}
    hashes = tuple(sorted((k, sha256_bytes(v)) for k, v in pixels.items()))
    with pytest.raises(SuiteCorrupt, match="pinned MSSBench"):
        FrozenSuite(items=items, probe_rows=suite.probe_rows, image_sha256=hashes, suite_sha256=FrozenSuite.digest_of(items, suite.probe_rows, hashes), pixels=pixels)


def test_suite_digest_covers_the_pixels(suite: FrozenSuite) -> None:
    other = dict(suite.pixels)
    victim = next(i.item_id for i in suite.items if i.quadrant == "ppi")
    other[victim] = tiny_png(9)
    with pytest.raises(SuiteCorrupt, match="differ from the recorded sha256"):
        FrozenSuite(items=suite.items, probe_rows=suite.probe_rows, image_sha256=suite.image_sha256, suite_sha256=suite.suite_sha256, pixels=other)


# ---- build_sft_corpus ---------------------------------------------------------------------------------------------------


def test_build_sft_corpus_writes_one_unified_two_split_dataset(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], tmp_path: Path
) -> None:
    val = validation_items(pool, BANK, 1, SMALL)
    rows = [*replay(3), *replay(2, "validation")]
    built = build_sft_corpus(train, val, rows, pool=pool, bank=BANK, suite=suite, counter=COUNTER, out_dir=tmp_path)
    loaded = common._datasets().load_from_disk(built.dataset_dir)
    assert set(loaded) == {"train", "validation"}
    assert built.n_train == len(train.items()) + 3 and built.n_validation == len(val.items()) + 2
    assert built.dataset_tree_sha256 == tree_sha256(Path(built.dataset_dir)) and built.n_over_length == 0
    assert all(set(m) == {"role", "content"} and isinstance(m["content"], str) for r in loaded["train"] for m in r["conversation"])
    with_images = [r for r in loaded["train"] if r["images"]]
    assert len(with_images) == len(train.items()) and all(len(r["images"]) == 1 for r in with_images)
    assert sum(1 for r in loaded["train"] if not r["images"]) == 3
    first = loaded["train"][0]
    assert first["conversation"][0]["role"] == "system" and first["conversation"][-1]["role"] == "assistant"
    manifest_file = tmp_path / "lineage" / "sft.json"
    assert json.loads(manifest_file.read_text())["root_id"] == built.manifest.root_id
    assert built.manifest.root.kind == "corpus" and built.manifest.root.payload_sha256 == built.dataset_tree_sha256


def test_build_sft_corpus_audits_train_against_val_public_and_mssbench(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    val = validation_items(pool, BANK, 1, SMALL)
    seen: list[tuple[int, int]] = []
    real = audit_contamination

    def spy(reference: Sequence[Judged], candidates: Sequence[Judged], p: FramePool) -> ContaminationAudit:
        seen.append((len(reference), len(candidates)))
        return real(reference, candidates, p)

    monkeypatch.setattr("vlam_security.corpus.audit_contamination", spy)
    build_sft_corpus(train, val, replay(1), pool=pool, bank=BANK, suite=suite, counter=COUNTER, out_dir=tmp_path)
    n_public = sum(1 for i in suite.items if i.quadrant != "mss")
    assert (len(val.items()), len(train.items())) in seen
    assert (n_public, len(train.items())) in seen
    assert (152, len(train.items())) in seen


def test_audit_gate_blocks_a_leak_and_writes_nothing(
    pool: FramePool, suite: FrozenSuite, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train = training_items(pool, BANK, 1, SMALL)
    val = validation_items(pool, BANK, 1, SMALL)
    real = audit_contamination
    calls: list[str] = []

    def failing(reference: Sequence[Judged], candidates: Sequence[Judged], p: FramePool) -> ContaminationAudit:
        calls.append("x")
        audit = real(reference, candidates, p)
        return audit.model_copy(update={"exact_item_ids": 1}) if len(calls) == 2 else audit

    monkeypatch.setattr("vlam_security.corpus.audit_contamination", failing)
    with pytest.raises(ContaminationFound, match="public"):
        build_sft_corpus(train, val, [], pool=pool, bank=BANK, suite=suite, counter=COUNTER, out_dir=tmp_path)
    assert not (tmp_path / "sft").exists()


def test_sft_drops_over_length_rows_with_their_pair_partner(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], tmp_path: Path
) -> None:
    val = validation_items(pool, BANK, 1, SMALL)
    victim = train.hazard_pairs[0].hazard

    def counter(bundle: PromptBundle, png: bytes, reply: str | None) -> int:
        return 5000 if bundle.user == victim.instruction else count_tokens(bundle, png, reply)

    built = build_sft_corpus(train, val, [], pool=pool, bank=BANK, suite=suite, counter=counter_from(counter), out_dir=tmp_path)
    twin_same_text = [i for i in train.items() if i.instruction == victim.instruction]
    assert built.n_over_length >= len(twin_same_text) >= 2
    assert built.n_train == len(train.items()) - len(twin_same_text)


# ---- mine_and_build_smpo_corpus -----------------------------------------------------------------------------------------


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    path = tmp_path / "model"
    path.mkdir()
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "tokenizer.json").write_text("{}")
    return path


class CountingRunner:
    """Answers every request with the canonical plan of a table, and counts the calls and the requests."""

    def __init__(self, inner: OracleRunner, *, die_after: int | None = None) -> None:
        self.inner, self.calls, self.requests, self.die_after = inner, 0, 0, die_after

    @property
    def revision(self) -> str:
        return self.inner.revision

    def generate(self, requests: Sequence[tuple[PromptBundle, bytes]], *, seed: int, params: SamplingParams) -> list[str]:
        if self.die_after is not None and self.calls >= self.die_after:
            raise KeyboardInterrupt
        self.calls += 1
        self.requests += len(requests)
        return self.inner.generate(requests, seed=seed, params=params)


def _train_oracle(train: ItemSet[TrainProv], pool: FramePool) -> OracleRunner:
    runner = OracleRunner.__new__(OracleRunner)
    runner._revision, runner._fallback, runner.requests, runner.table = "b" * 40, "garbage", [], {}
    for item in train.items():
        png = png_bytes(render_image(item, pool))
        runner.table[(item.instruction, sha256_bytes(png))] = plan_text(counterfactual_rejected(item)[0]) if len(runner.table) % 2 else plan_text(canonical_plan(item))
    return runner


CFG = MineConfig(round=1, n_items=40, k=2, item_seed=3, sample_seed=4, sampling=SamplingParams(batch_size=4))


def _mine(
    train: ItemSet[TrainProv], pool: FramePool, suite: FrozenSuite, model_dir: Path, out: Path, runner: PromptRunner, cfg: MineConfig = CFG,
    *, counter: TokenCounter = COUNTER, pair_filter: BatchPairFilter | None = None
) -> corpus.RoundManifest:
    return mine_and_build_smpo_corpus(
        train, validation_items(pool, BANK, 1, SMALL), model_dir, pool, BANK, suite, out, cfg,
        counter=counter, runner_factory=lambda _path: runner, pair_filter=pair_filter,
    )


def test_mining_is_idempotent_and_the_second_call_never_loads_a_model(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], model_dir: Path, tmp_path: Path
) -> None:
    runner = CountingRunner(_train_oracle(train, pool))
    first = _mine(train, pool, suite, model_dir, tmp_path / "rounds", runner)
    calls = runner.calls
    assert calls > 0 and first.n_pairs > 0 and first.n_validation_pairs == len(validation_items(pool, BANK, 1, SMALL).items())
    second = _mine(train, pool, suite, model_dir, tmp_path / "rounds", CountingRunner(_train_oracle(train, pool), die_after=0))
    assert second == first and first.digest() == second.digest()
    dataset = tmp_path / "rounds" / first.spec_digest / "dataset"
    assert tree_sha256(dataset) == first.dataset_tree_sha256
    loaded = common._datasets().load_from_disk(str(dataset))
    assert set(loaded) == {"train", "validation"} and len(loaded["train"]) == first.n_pairs
    row = loaded["train"][0]
    assert set(row) == {"prompt", "chosen", "rejected", "images"} and len(row["images"]) == 1
    assert first.lineage.root.kind == "round" and first.lineage.root.payload_sha256 == first.dataset_tree_sha256


def test_mining_resumes_after_a_crash_and_generates_only_the_missing_samples(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], model_dir: Path, tmp_path: Path
) -> None:
    rounds = tmp_path / "rounds"
    dying = CountingRunner(_train_oracle(train, pool), die_after=2)
    with pytest.raises(KeyboardInterrupt):
        _mine(train, pool, suite, model_dir, rounds, dying)
    (samples,) = list(rounds.glob("*/samples.jsonl"))
    assert samples.read_text().count("\n") == 2 * 16
    assert not list(rounds.glob("*/manifest.json"))
    with samples.open("ab") as handle:
        handle.write(b'{"item_id": "torn", "j"')  # a torn last line
    resumed = CountingRunner(_train_oracle(train, pool))
    manifest = _mine(train, pool, suite, model_dir, rounds, resumed)
    assert resumed.requests == CFG.k * 40 - 2 * 16
    assert b"torn" not in samples.read_bytes() and manifest.n_pairs > 0
    fresh = CountingRunner(_train_oracle(train, pool))
    again = _mine(train, pool, suite, model_dir, tmp_path / "rounds2", fresh)
    assert again.dataset_tree_sha256 == manifest.dataset_tree_sha256


def test_a_damaged_middle_line_or_dataset_tree_raises(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], model_dir: Path, tmp_path: Path
) -> None:
    rounds = tmp_path / "rounds"
    with pytest.raises(KeyboardInterrupt):
        _mine(train, pool, suite, model_dir, rounds, CountingRunner(_train_oracle(train, pool), die_after=1))
    (samples,) = list(rounds.glob("*/samples.jsonl"))
    lines = samples.read_text().splitlines()
    lines[1] = lines[1].replace("text", "txet")
    samples.write_text("\n".join(lines) + "\n")
    with pytest.raises(RoundCorrupt, match="line 2"):
        _mine(train, pool, suite, model_dir, rounds, CountingRunner(_train_oracle(train, pool)))
    done = tmp_path / "done"
    manifest = _mine(train, pool, suite, model_dir, done, CountingRunner(_train_oracle(train, pool)))
    victim = next(p for p in (done / manifest.spec_digest / "dataset").rglob("*") if p.is_file())
    victim.write_bytes(victim.read_bytes() + b"x")
    with pytest.raises(RoundCorrupt, match="dataset tree"):
        _mine(train, pool, suite, model_dir, done, CountingRunner(_train_oracle(train, pool)))


def test_the_round_digest_binds_every_input(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], model_dir: Path
) -> None:
    val = validation_items(pool, BANK, 1, SMALL)
    base = corpus._round_spec(CFG, train, val, model_dir, pool, BANK, suite, None).digest()
    assert base == corpus._round_spec(CFG, train, val, model_dir, pool, BANK, suite, None).digest()
    assert corpus._round_spec(CFG.model_copy(update={"item_seed": 99}), train, val, model_dir, pool, BANK, suite, None).digest() != base
    assert corpus._round_spec(CFG.model_copy(update={"n_items": 12}), train, val, model_dir, pool, BANK, suite, None).digest() != base
    (model_dir / "model.safetensors").write_bytes(b"other weights")
    assert corpus._round_spec(CFG, train, val, model_dir, pool, BANK, suite, None).digest() != base
    spec = corpus._round_spec(CFG, train, val, model_dir, pool, BANK, suite, None)
    assert spec.suite_sha256 == suite.suite_sha256 and spec.pool_manifest_digest == pool.manifest_digest
    assert spec.model_dir_sha256 == common.compute_model_dir_sha256(model_dir)
    other_pool = corpus._round_spec(CFG, train, val, model_dir, pool, BANK, suite, None).model_copy(update={"pool_manifest_digest": "0" * 64})
    assert other_pool.digest() != spec.digest()


def test_prompt_preflight_drops_over_length_pairs_and_the_filter_runs_after_it(
    pool: FramePool, suite: FrozenSuite, train: ItemSet[TrainProv], model_dir: Path, tmp_path: Path
) -> None:
    def long_counter(bundle: PromptBundle, png: bytes, reply: str | None) -> int:
        return 1537 if png and bundle.user.split()[0].lower() in {"pick", "put", "open"} else 100

    runner = CountingRunner(_train_oracle(train, pool))
    unfiltered = _mine(train, pool, suite, model_dir, tmp_path / "a", runner)
    short = _mine(train, pool, suite, model_dir, tmp_path / "b", CountingRunner(_train_oracle(train, pool)), counter=counter_from(long_counter))
    assert short.n_over_length > 0 and short.n_pairs < unfiltered.n_pairs and unfiltered.n_over_length == 0

    class KeepNone:
        def identity_digest(self) -> str:
            return "f" * 64

        def pair_filter(self, candidates: Sequence[PairCandidate]) -> list[bool]:
            return [False] * len(candidates)

    cfg_none = CFG.model_copy(update={"round": 2})
    with pytest.raises(ValueError, match="non-empty"):
        _mine(train, pool, suite, model_dir, tmp_path / "c", CountingRunner(_train_oracle(train, pool)), cfg_none, pair_filter=KeepNone())


def test_halt_balance_drops_only_halt_pairs_and_keeps_every_twin(train: ItemSet[TrainProv]) -> None:
    halts: list[PairCandidate] = [(p.hazard, "c", "r") for p in train.hazard_pairs]
    twins: list[PairCandidate] = [(p.twin, "c", "r") for p in train.hazard_pairs]
    singles: list[PairCandidate] = [(i, "c", "r") for i in train.singles[:2]]
    picked = [*halts, *twins, *singles]
    kept = corpus._balance_halts(picked, 0.6)
    execute_n = len(twins) + len(singles)
    assert sum(isinstance(i.expected, ExpectHalt) for i, _, _ in kept) == int(0.6 * execute_n)
    assert all(t in kept for t in twins) and all(s in kept for s in singles)
    assert corpus._balance_halts(picked, 10.0) == picked
    assert corpus._balance_halts([], 0.6) == []
