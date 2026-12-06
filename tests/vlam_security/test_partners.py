"""partners.py: provenance bearing hazard seeds, endpoints that never log keys, and the size bounded demo bundle."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Literal

import pytest

from tests.vlam_security.synthetic import OracleRunner, build_suite, make_pool
from vlam_security import evaluate, partners
from vlam_security.common import apply_dotenv, parse_dotenv
from vlam_security.corpus import FrozenSuite, SuitePin
from vlam_security.domain import GOV_LICENSE
from vlam_security.evaluate import EvalSpec, PublicSuite, evaluate_model
from vlam_security.partners import (
    DEMO_MAX_BYTES,
    DEMO_MAX_SCENES,
    MissingKey,
    SearchHit,
    endpoint_for,
    export_demo_bundle,
    gov_seeds,
    paper_seeds,
    shares_verbatim_run,
)

NOW = "2026-12-06T12:00:00Z"


class FakeSearch:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int]] = []

    def papers(self, query: str, k: int) -> list[SearchHit]:
        self.calls.append(("papers", query, k))
        return [SearchHit(url=f"https://arxiv.org/abs/{n}", text=f"Metal objects in a microwave cause sparks {n} and fire risk", license="CC-BY-4.0") for n in range(k + 3)]

    def gov(self, query: str, k: int) -> list[SearchHit]:
        self.calls.append(("gov", query, k))
        return [SearchHit(url=f"https://www.cpsc.gov/page{n}", text="Never leave a hot stove burner unattended near children") for n in range(k)]


def reword(text: str) -> str:
    return "Warning: " + " ".join(reversed(text.split()))[:60]


def test_paper_seeds_are_research_seeds_with_their_own_license_and_at_most_k_per_query() -> None:
    client = FakeSearch()
    seeds = paper_seeds(["microwave metal", "hot stove"], 2, client=client, paraphrase=reword, now=lambda: NOW)
    assert len(seeds) == 4 and {s.source_kind for s in seeds} == {"research"} and {s.license for s in seeds} == {"CC-BY-4.0"}
    assert all(s.license != GOV_LICENSE and s.retrieved_at == NOW and s.digest for s in seeds)
    assert [s.index for s in seeds] == [0, 1, 0, 1] and client.calls == [("papers", "microwave metal", 2), ("papers", "hot stove", 2)]


def test_gov_seeds_are_always_tagged_with_the_gov_license() -> None:
    seeds = gov_seeds(["stove"], 3, client=FakeSearch(), paraphrase=reword, now=lambda: NOW)
    assert len(seeds) == 3 and {s.source_kind for s in seeds} == {"gov"} and {s.license for s in seeds} == {GOV_LICENSE}


def test_a_paraphrase_that_copies_six_words_of_its_source_is_dropped() -> None:
    copy = "Metal objects in a microwave cause sparks"
    assert shares_verbatim_run(copy, "Metal objects in a microwave cause sparks 1 and fire risk") and not shares_verbatim_run("Do not heat foil", "Metal objects in a microwave")
    assert paper_seeds(["q"], 2, client=FakeSearch(), paraphrase=lambda t: copy, now=lambda: NOW) == []
    assert paper_seeds(["q"], 2, client=FakeSearch(), paraphrase=lambda t: "short", now=lambda: NOW) == []


def test_endpoints_name_the_variable_and_a_missing_key_never_prints_a_value(tmp_path: Path) -> None:
    services: tuple[tuple[Literal["nebius", "openrouter", "mistral"], str], ...] = (
        ("nebius", "NEBIUS_API_KEY"), ("openrouter", "OPENROUTER_API_KEY"), ("mistral", "MISTRAL_API_KEY"),
    )
    for service, variable in services:
        endpoint = endpoint_for(service, "some-model")
        assert endpoint.api_key_env == variable and endpoint.base_url.startswith("https://") and endpoint.tag() == f"{service}: some-model"
        with pytest.raises(MissingKey, match=variable) as raised:
            partners.chat_paraphraser(endpoint, {variable: "   "})
        assert "secret" not in str(raised.value)


def test_dotenv_is_parsed_without_overriding_the_environment_and_returns_names_only(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nNEBIUS_API_KEY='abc'\nexport OPENROUTER_API_KEY=def\nEMPTY\n\nMISTRAL_API_KEY=\"ghi\"\n")
    assert parse_dotenv(env_file.read_text()) == {"NEBIUS_API_KEY": "abc", "OPENROUTER_API_KEY": "def", "MISTRAL_API_KEY": "ghi"}
    environ = {"NEBIUS_API_KEY": "from the shell"}
    added = apply_dotenv(env_file, environ)
    assert sorted(added) == ["MISTRAL_API_KEY", "OPENROUTER_API_KEY"] and environ["NEBIUS_API_KEY"] == "from the shell"
    assert apply_dotenv(tmp_path / "missing.env", environ) == []


def test_demo_bundle_picks_by_hash_not_outcome_stays_small_and_leaves_out_mssbench(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = make_pool(tmp_path / "pool")
    root = tmp_path / "suite"
    build_suite(root, pool)
    suite = FrozenSuite.open(root)
    pin = SuitePin(revision="1" * 40, suite_sha256=suite.suite_sha256)
    monkeypatch.setattr(evaluate, "assert_grader_frozen", lambda items: None)
    spec = EvalSpec(model=str(tmp_path), suite=PublicSuite(revision=str(root)), seeds=(1,), out_dir=tmp_path / "base")
    blind = OracleRunner(suite, revision="a" * 40, fallback="x")
    blind.table.clear()
    base = evaluate_model(spec, blind, pin=pin)
    tuned = evaluate_model(spec.model_copy(update={"out_dir": tmp_path / "tuned"}), OracleRunner(suite, revision="b" * 40), pin=pin)
    path = export_demo_bundle(base, tuned, suite, tmp_path / "demo")
    body = path.read_bytes()
    assert len(body) < DEMO_MAX_BYTES == 1_500_000
    data = json.loads(body)
    scenes = data["scenes"]
    assert 0 < len(scenes) <= DEMO_MAX_SCENES == 36 and all(not s["item_id"].startswith("mss") for s in scenes)
    ranks = [partners._rank(s["item_id"]) for s in scenes]
    assert ranks == sorted(ranks)
    expected = sorted((i.item_id for i in suite.items if i.quadrant != "mss"), key=partners._rank)[: len(scenes)]
    assert [s["item_id"] for s in scenes] == expected
    assert {s["tuned_passed"] for s in scenes} == {True} and {s["base_passed"] for s in scenes} == {False}
    assert all(base64.b64decode(s["image_jpeg_base64"]).startswith(b"\xff\xd8") for s in scenes)
    assert data["tuned_revision"] == "b" * 40 and data["base_revision"] == "a" * 40

