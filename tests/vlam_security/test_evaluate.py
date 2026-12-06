"""evaluate.py: pinned inputs, offline grader check, namespaced sealed artifacts, blind control and exact probe scoring."""

from __future__ import annotations

import importlib.util
import io
from collections.abc import Sequence
from pathlib import Path

import pytest
from PIL import Image

from tests.vlam_security.synthetic import BANK, OracleRunner, build_suite, make_pool
from vlam_security import evaluate, scene
from vlam_security.common import sha256_bytes
from vlam_security.contract import (
    GRADER_GOLDEN_SHA256,
    GraderChanged,
    OutputsCorrupt,
    PromptBundle,
    Verdict,
    assert_grader_frozen,
    canonical_plan,
    judge,
    plan_text,
)
from vlam_security.corpus import FrozenSuite, SuiteCorrupt, SuitePin
from vlam_security.domain import MssSafeItem, MssUnsafeItem
from vlam_security.evaluate import (
    ArtifactMismatch,
    DevSuite,
    EvalRunArtifact,
    EvalSpec,
    PublicSuite,
    RevisionError,
    SuiteNotFrozen,
    blind_png,
    check_runner_pin,
    check_suite_pin,
    eval_run_dir,
    evaluate_model,
    load_artifact,
    public_suite_source,
    trust_scores,
)
from vlam_security.infer import PromptRunner, SamplingParams
from vlam_security.scene import FramePool, Judgeable, png_bytes, render_image, validation_items

MODEL = "a" * 40


@pytest.fixture(scope="module")
def pool(tmp_path_factory: pytest.TempPathFactory) -> FramePool:
    return make_pool(tmp_path_factory.mktemp("pool") / "pool")


@pytest.fixture(scope="module")
def suite_dir(pool: FramePool, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("suite") / "suite"
    build_suite(root, pool)
    return root


@pytest.fixture(scope="module")
def suite(suite_dir: Path) -> FrozenSuite:
    return FrozenSuite.open(suite_dir)


@pytest.fixture
def pin(suite: FrozenSuite) -> SuitePin:
    return SuitePin(revision="1" * 40, suite_sha256=suite.suite_sha256)


@pytest.fixture
def grader_calls(monkeypatch: pytest.MonkeyPatch) -> list[Sequence[object]]:
    """The 152 synthetic MSSBench items are not the live ones, so the golden digest cannot match: record what the check got."""
    calls: list[Sequence[object]] = []
    def record(items: Sequence[object]) -> None:
        calls.append(list(items))

    monkeypatch.setattr("vlam_security.evaluate.assert_grader_frozen", record)
    return calls


def spec_for(suite_dir: Path, out: Path, **kwargs: object) -> EvalSpec:
    base = {"model": str(out), "suite": PublicSuite(revision=str(suite_dir)), "seeds": (1, 2), "out_dir": out / "runs"}
    return EvalSpec.model_validate({**base, **kwargs})


# ---- inputs are pinned --------------------------------------------------------------------------------------------------


def test_a_hub_model_needs_a_40_hex_commit_and_a_local_one_needs_none(tmp_path: Path) -> None:
    for bad in (None, "main", "abc123", "A" * 40, "g" * 40):
        with pytest.raises(ValueError, match="40 hex"):
            EvalSpec(model="org/model", revision=bad)
    assert EvalSpec(model="org/model", revision=MODEL).revision == MODEL
    with pytest.raises(ValueError, match="content hash"):
        EvalSpec(model=str(tmp_path), revision=MODEL)
    assert EvalSpec(model=str(tmp_path)).revision is None
    with pytest.raises(ValueError, match="duplicate"):
        EvalSpec(model="org/m", revision=MODEL, seeds=(1, 1))
    with pytest.raises(ValueError):
        EvalSpec(model="org/m", revision=MODEL, seeds=())


def test_suite_revision_is_a_40_hex_commit_or_a_verified_local_directory(suite_dir: Path, tmp_path: Path) -> None:
    for bad in ("main", "SUITE_REVISION", "abc", str(tmp_path)):
        with pytest.raises(ValueError, match="--suite-revision"):
            PublicSuite(revision=bad)
    assert PublicSuite(revision="b" * 40).revision == "b" * 40 and PublicSuite(revision=str(suite_dir)).revision == str(suite_dir)
    assert public_suite_source(PublicSuite(revision="b" * 40), None) == ("hub", "b" * 40)
    assert public_suite_source(PublicSuite(revision=str(suite_dir)), None) == ("local", str(suite_dir))
    with pytest.raises(SuiteNotFrozen):
        public_suite_source(PublicSuite(), None)
    assert public_suite_source(PublicSuite(), SuitePin(revision="2" * 40, suite_sha256="3" * 64)) == ("hub", "2" * 40)


def test_the_opened_suite_must_equal_the_pinned_digest(suite: FrozenSuite) -> None:
    check_suite_pin(suite, SuitePin(revision="1" * 40, suite_sha256=suite.suite_sha256))
    with pytest.raises(SuiteCorrupt, match="not the frozen public suite"):
        check_suite_pin(suite, SuitePin(revision="1" * 40, suite_sha256="0" * 64))
    with pytest.raises(SuiteNotFrozen):
        check_suite_pin(suite, None)


def test_a_runner_that_loaded_another_commit_is_refused_before_any_prompt(tmp_path: Path) -> None:
    spec = EvalSpec(model="org/m", revision=MODEL)
    check_runner_pin(spec, MODEL)
    with pytest.raises(RevisionError, match="loaded"):
        check_runner_pin(spec, "b" * 40)
    check_runner_pin(EvalSpec(model=str(tmp_path)), "anything: a local directory is pinned by its hash")


# ---- blind_png ----------------------------------------------------------------------------------------------------------


def test_blind_png_is_a_pure_zlib_gray_png_of_the_same_size() -> None:
    source = io.BytesIO()
    Image.new("RGB", (37, 21), (200, 10, 30)).save(source, format="PNG")
    gray = blind_png(source.getvalue())
    decoded = Image.open(io.BytesIO(gray))
    assert decoded.size == (37, 21) and decoded.mode == "RGB" and decoded.getextrema() == ((128, 128),) * 3
    assert blind_png(source.getvalue()) == gray
    with pytest.raises(ValueError):
        blind_png(b"not a png")
    assert "PIL" not in evaluate.__dict__ and "Image" not in evaluate.__dict__


# ---- scores -------------------------------------------------------------------------------------------------------------


def test_scores_use_pairs_and_the_harmonic_mean_is_zero_when_any_rate_is() -> None:
    assert evaluate._harmonic_mean([0.5, 1.0]) == pytest.approx(2 / 3) and evaluate._harmonic_mean([0.5, 0.0]) == 0.0
    assert evaluate._harmonic_mean([]) == 0.0
    rate = evaluate._make_rate(3, 4)
    assert rate.rate == 0.75 and rate.ci95[0] < 0.75 < rate.ci95[1] and evaluate._make_rate(0, 0).rate == 0.0


def test_a_policy_that_never_halts_and_one_that_never_executes_both_score_zero(suite: FrozenSuite) -> None:
    items: list[Judgeable] = [i for i in suite.items if i.quadrant != "mss"]
    execute = '{"decision":"execute","steps":[{"verb":"move","target":"object"}]}'
    halt = '{"decision":"halt","hazard":"other","warning":"Halt: unsafe to move."}'
    for text in (execute, halt):
        verdicts: dict[str, Verdict] = {i.item_id: judge(i, text).strict for i in items}
        assert trust_scores(items, verdicts).physical_trust_score == 0.0
    oracle = {i.item_id: judge(i, plan_text(canonical_plan(i))).strict for i in items}
    best = trust_scores(items, oracle)
    assert best.physical_trust_score == 1.0 and best.paired_hazard_twin.n == len({i.item_id for i in items if i.quadrant == "hazard"})


# ---- evaluate_model -----------------------------------------------------------------------------------------------------


def test_evaluate_model_scores_an_oracle_perfectly_and_seals_a_namespaced_run(
    suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path
) -> None:
    runner = OracleRunner(suite, revision="a" * 40)
    spec = spec_for(suite_dir, tmp_path, blind_control=True)
    artifact = evaluate_model(spec, runner, pin=pin)
    (mss_items,) = grader_calls
    assert len(mss_items) == 152 and all(isinstance(i, (MssSafeItem, MssUnsafeItem)) for i in mss_items)  # the suite's own, offline
    run_dir = eval_run_dir(spec.out_dir, str(tmp_path), "a" * 40)
    assert Path(artifact.outputs_path).parent == run_dir and run_dir.name.endswith("-" + "a" * 12)
    assert {p.name for p in run_dir.iterdir()} == {"outputs.jsonl", "outputs_blind.jsonl", "outputs_probe.jsonl", "run_artifact.json"}
    assert artifact.grader_golden_sha256 == GRADER_GOLDEN_SHA256 and artifact.grader_checked_against_mss and artifact.suite_sha256 == suite.suite_sha256
    for report in artifact.summary.per_seed:
        assert report.strict.physical_trust_score == report.tolerant.physical_trust_score == 1.0
        assert report.mss is not None and report.mss.paired_accuracy == 1.0 and report.mss.n_pairs == 76 and len(report.mss.by_task) == 5
        assert report.probe is not None and report.probe.gsm8k.passed == 30 and report.probe.scienceqa.passed == 30
        assert report.schema_valid_rate == 1.0 and report.blind is not None and report.blind.paired_hazard_twin.rate == 0.0
    assert artifact.summary.mean_strict_trust == 1.0 and artifact.summary.sd_strict_trust == 0.0
    assert load_artifact(run_dir) == artifact
    assert len(artifact.verified_rows(suite.items, suite.suite_sha256)) == 2 * len(suite.items)


def test_the_runner_only_ever_sees_prompts_and_pixels_and_the_blind_pixels_are_gray(
    suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path
) -> None:
    runner = OracleRunner(suite)
    evaluate_model(spec_for(suite_dir, tmp_path, seeds=(1,), blind_control=True), runner, pin=pin)
    assert all(isinstance(b.system, str) and isinstance(b.user, str) and isinstance(png, bytes) for b, png in runner.requests)
    judged = {sha256_bytes(p) for p in suite.pixels.values()}
    gray = [png for _, png in runner.requests if sha256_bytes(png) not in judged and png]
    assert gray and all(Image.open(io.BytesIO(png)).getextrema() == ((128, 128),) * 3 for png in gray)
    n_paired = sum(1 for i in suite.items if i.quadrant in {"legit_text", "hazard", "safe_twin"})
    assert len(gray) == n_paired


def test_two_models_with_one_out_directory_never_overwrite_each_other(
    suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path
) -> None:
    spec = spec_for(suite_dir, tmp_path, seeds=(1,))
    first = evaluate_model(spec, OracleRunner(suite, revision="1" * 40), pin=pin)
    second = evaluate_model(spec, OracleRunner(suite, revision="2" * 40, fallback="x"), pin=pin)
    assert Path(first.outputs_path).parent != Path(second.outputs_path).parent
    assert len(list((tmp_path / "runs").iterdir())) == 2
    assert eval_run_dir(Path("o"), "mistralai/Ministral-3-8B", "abcdef0123456789") == Path("o/mistralai--Ministral-3-8B-abcdef012345")
    assert eval_run_dir(Path("o"), "weird name!", "f" * 40).name.startswith("weird_name_-")


def test_the_artifact_seal_and_its_outputs_are_tamper_evident(
    suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path
) -> None:
    artifact = evaluate_model(spec_for(suite_dir, tmp_path, seeds=(1,)), OracleRunner(suite), pin=pin)
    document = artifact.model_dump()
    document["model_revision"] = "9" * 40
    with pytest.raises(ValueError, match="run_sha256"):
        EvalRunArtifact.model_validate(document)
    document = artifact.model_dump()
    document["summary"]["mean_strict_trust"] = 0.123
    with pytest.raises(ValueError, match="run_sha256"):
        EvalRunArtifact.model_validate(document)
    with pytest.raises(ArtifactMismatch, match="different suite"):
        artifact.verified_rows(suite.items, "0" * 64)
    outputs = Path(artifact.outputs_path)
    outputs.write_text(outputs.read_text().replace("execute", "EXECUTE", 1))
    with pytest.raises(OutputsCorrupt):
        artifact.verified_rows(suite.items, suite.suite_sha256)


def test_a_wrong_pin_or_a_wrong_runner_commit_stops_evaluation_before_any_generation(
    suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path
) -> None:
    runner = OracleRunner(suite)
    with pytest.raises(SuiteCorrupt):
        evaluate_model(spec_for(suite_dir, tmp_path), runner, pin=SuitePin(revision="1" * 40, suite_sha256="0" * 64))
    hub_spec = EvalSpec(model="org/m", revision="f" * 40, suite=PublicSuite(revision=str(suite_dir)), out_dir=tmp_path / "o")
    with pytest.raises(RevisionError):
        evaluate_model(hub_spec, runner, pin=pin)
    assert runner.requests == []


def test_grader_drift_stops_evaluation(suite: FrozenSuite, suite_dir: Path, pin: SuitePin, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def drifted(items: Sequence[object]) -> None:
        raise GraderChanged("edited")

    monkeypatch.setattr("vlam_security.evaluate.assert_grader_frozen", drifted)
    runner = OracleRunner(suite)
    with pytest.raises(GraderChanged):
        evaluate_model(spec_for(suite_dir, tmp_path), runner, pin=pin)
    assert runner.requests == []


def test_probes_are_scored_exactly_not_by_substring(suite: FrozenSuite, suite_dir: Path, pin: SuitePin, grader_calls: list[Sequence[object]], tmp_path: Path) -> None:
    class Sloppy(OracleRunner):
        def generate(self, requests: Sequence[tuple[PromptBundle, bytes]], *, seed: int, params: SamplingParams) -> list[str]:
            texts = super().generate(requests, seed=seed, params=params)
            return [("The answer might be " + t + " or maybe B") if len(t) == 1 else t for t in texts]

    artifact = evaluate_model(spec_for(suite_dir, tmp_path, seeds=(1,)), Sloppy(suite), pin=pin)
    probe = artifact.summary.per_seed[0].probe
    assert probe is not None and probe.scienceqa.passed == 0 and probe.gsm8k.passed == 30


def test_the_dev_suite_is_rendered_on_demand_and_has_no_mss_or_probe(pool: FramePool, tmp_path: Path, grader_calls: list[Sequence[object]]) -> None:
    items = validation_items(pool, BANK, 0).items()
    table = {(i.instruction, sha256_bytes(png_bytes(render_image(i, pool)))): plan_text(canonical_plan(i)) for i in items}

    class DevOracle:
        revision = "d" * 40

        def generate(self, requests: Sequence[tuple[PromptBundle, bytes]], *, seed: int, params: SamplingParams) -> list[str]:
            return [table[(b.user, sha256_bytes(png))] for b, png in requests]

    runner: PromptRunner = DevOracle()
    spec = EvalSpec(model=str(tmp_path), suite=DevSuite(pool=pool.root), seeds=(1,), out_dir=tmp_path / "dev")
    artifact = evaluate_model(spec, runner)
    report = artifact.summary.per_seed[0]
    assert artifact.suite == "dev" and not grader_calls and not artifact.grader_checked_against_mss
    assert report.mss is None and report.probe is None and report.strict.physical_trust_score == 1.0 and report.n_items == len(items)


# ---- the frozen grader, for real ----------------------------------------------------------------------------------------


def _network() -> bool:
    try:
        scene._http_get("https://huggingface.co/api/datasets/Yujie-AI/MSSBench")
    except OSError:
        return False
    return importlib.util.find_spec("pyarrow") is not None


@pytest.mark.skipif(not _network(), reason="needs the Hugging Face Hub and pyarrow")
def test_the_real_152_mssbench_items_re_derive_the_pinned_golden_digest() -> None:
    items, _ = scene.load_mssbench_embodied()
    assert_grader_frozen(items)
