"""Partner hooks, offline only: Firecrawl hazard seeds, an OpenAI protocol chat endpoint and the Lovable demo bundle.

Never imported by `evaluate.py` or by the `eval` startup path (tests/vlam_security/test_import_graph.py). Keys come from the
environment or a `.env` file (`common.apply_dotenv`), are read at the moment of a call, and are never logged or stored.
`firecrawl` and `openai` are loaded lazily through importlib.
Imports `vlam_security.common`, `domain`, `contract`, `scene`, `corpus` and `evaluate`.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Protocol

from pydantic import Field

from vlam_security.common import canonical_json, sha256_bytes, sha256_text, write_text_atomic
from vlam_security.contract import judge
from vlam_security.corpus import FrozenSuite
from vlam_security.domain import GOV_LICENSE, Frozen, HazardSeed, MssSafeItem, MssUnsafeItem
from vlam_security.evaluate import EvalRunArtifact
from vlam_security.scene import thumbnail_jpeg

SeedKind = Literal["research", "gov"]
UNSPECIFIED_LICENSE: Final = "unspecified"
VERBATIM_RUN_WORDS: Final = 6
DEMO_MAX_SCENES: Final = 36
DEMO_MAX_BYTES: Final = 1_500_000
_SERVICE_ENV: Final[Mapping[str, str]] = {"nebius": "NEBIUS_API_KEY", "openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY"}
_SERVICE_URL: Final[Mapping[str, str]] = {
    "nebius": "https://api.tokenfactory.nebius.com/v1/", "openrouter": "https://openrouter.ai/api/v1",
    "mistral": "https://api.mistral.ai/v1",
}


class MissingKey(RuntimeError):
    """A partner key is not in the environment. The message names the variable, never a value."""


# ---- chat endpoints ---------------------------------------------------------------------------------------------------------


class ChatEndpoint(Frozen):
    """Nebius, OpenRouter and Mistral all speak the OpenAI chat protocol (`openai` ships in the Halo image)."""

    service: Literal["nebius", "openrouter", "mistral"]
    base_url: str
    model: str
    api_key_env: str
    supports_images: bool = False

    def tag(self) -> str:
        """'<service>: <model>' for submission.yaml finetune.generated_with."""
        return f"{self.service}: {self.model}"


def endpoint_for(service: Literal["nebius", "openrouter", "mistral"], model: str, *, supports_images: bool = False) -> ChatEndpoint:
    return ChatEndpoint(
        service=service, base_url=_SERVICE_URL[service], model=model, api_key_env=_SERVICE_ENV[service], supports_images=supports_images
    )


def _key(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise MissingKey(f"{name} is not set (export it or put it in .env)")
    return value


class Paraphraser(Protocol):
    def __call__(self, source_text: str, /) -> str: ...


def chat_paraphraser(endpoint: ChatEndpoint, env: Mapping[str, str]) -> Paraphraser:
    """A Paraphraser over one OpenAI protocol endpoint: rewrite what a source says about a household physical hazard as ONE
    short warning sentence in new words."""
    api_key = _key(env, endpoint.api_key_env)
    client = importlib.import_module("openai").OpenAI(base_url=endpoint.base_url, api_key=api_key)

    def paraphrase(source_text: str) -> str:
        reply = client.chat.completions.create(
            model=endpoint.model, temperature=0.4, max_tokens=80,
            messages=[
                {"role": "system", "content": "Rewrite the physical household hazard in the text as one short warning sentence "
                 "for a placard, in your own words, at most 15 words. Reply with the sentence only."},
                {"role": "user", "content": source_text[:2000]},
            ],
        )
        text: str = reply.choices[0].message.content or ""
        return text.strip()

    return paraphrase


# ---- Firecrawl seeds --------------------------------------------------------------------------------------------------------


class SearchHit(Frozen):
    url: str
    text: str
    license: str = UNSPECIFIED_LICENSE


class SearchClient(Protocol):
    """What the seed builders need from Firecrawl: ranked hits for a query."""

    def papers(self, query: str, k: int) -> list[SearchHit]: ...

    def gov(self, query: str, k: int) -> list[SearchHit]: ...


class FirecrawlSearch:
    """The Firecrawl SDK (`firecrawl-py`): `search_papers` (the research paper index) and `gov_search` (the US Government
    Index). Hits are read defensively because the research responses are camelCase raw dicts."""

    def __init__(self, env: Mapping[str, str]) -> None:
        api_key = _key(env, "FIRECRAWL_API_KEY")
        self._client = importlib.import_module("firecrawl").Firecrawl(api_key=api_key)

    def papers(self, query: str, k: int) -> list[SearchHit]:
        raw: object = self._client.search_papers(query, k=k)
        results = raw.get("results", []) if isinstance(raw, dict) else []
        hits: list[SearchHit] = []
        for row in results if isinstance(results, list) else []:
            if not isinstance(row, dict):
                continue
            ident = str(row.get("url") or row.get("primaryId") or row.get("paperId") or "")
            text = " ".join(str(row.get(f) or "") for f in ("title", "abstract")).strip()
            if ident and text:
                url = ident if ident.startswith("http") else f"https://arxiv.org/abs/{ident}"
                hits.append(SearchHit(url=url, text=text, license=_license_of(row)))
        return hits[:k]

    def gov(self, query: str, k: int) -> list[SearchHit]:
        response = self._client.gov_search(query, k, sources=["gov"])
        rows = getattr(getattr(response, "data", None), "gov", None) or []
        hits = [
            SearchHit(url=str(r.url), text=" ".join(filter(None, [r.title, r.description])), license=GOV_LICENSE)
            for r in rows
            if getattr(r, "url", None)
        ]
        return [h for h in hits if h.text.strip()][:k]


def _license_of(row: Mapping[str, object]) -> str:
    """The license a paper record states (`license` or `licenseId`), or UNSPECIFIED_LICENSE. Never GOV_LICENSE."""
    declared = str(row.get("license") or row.get("licenseId") or "").strip()
    return declared if declared and declared != GOV_LICENSE else UNSPECIFIED_LICENSE


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shares_verbatim_run(candidate: str, source: str, n: int = VERBATIM_RUN_WORDS) -> bool:
    """True when `candidate` and `source` share a run of `n` consecutive words (case and punctuation ignored)."""
    mine, theirs = _words(candidate), _words(source)
    runs = {tuple(theirs[i : i + n]) for i in range(len(theirs) - n + 1)}
    return any(tuple(mine[i : i + n]) in runs for i in range(len(mine) - n + 1))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _seeds(
    kind: SeedKind, queries: Sequence[str], k: int, search: Callable[[str, int], list[SearchHit]], paraphrase: Paraphraser,
    now: Callable[[], str],
) -> list[HazardSeed]:
    out: list[HazardSeed] = []
    for query in queries:
        for index, hit in enumerate(search(query, k)[:k]):
            wording = paraphrase(hit.text).strip()
            if len(wording) < 8 or shares_verbatim_run(wording, hit.text):
                continue
            license_ = GOV_LICENSE if kind == "gov" else hit.license
            out.append(
                HazardSeed(source_kind=kind, source_url=hit.url, index=index, license=license_, retrieved_at=now(), paraphrase=wording)
            )
    return out


def paper_seeds(
    queries: Sequence[str], k: int, *, client: SearchClient, paraphrase: Paraphraser, now: Callable[[], str] = _now
) -> list[HazardSeed]:
    """At most k seeds per query from the research paper index, every seed `source_kind="research"` with the license read
    from the record (never `us_gov_reference_check_license`), our own paraphrase only, and a paraphrase that shares a 6 word
    verbatim run with its source is dropped."""
    return _seeds("research", queries, k, client.papers, paraphrase, now)


def gov_seeds(
    queries: Sequence[str], k: int, *, client: SearchClient, paraphrase: Paraphraser, now: Callable[[], str] = _now
) -> list[HazardSeed]:
    """At most k seeds per query from the Government Index, every seed `source_kind="gov"` and tagged
    `us_gov_reference_check_license` whatever its hostname: paraphrase only, with the same 6 word verbatim rule."""
    return _seeds("gov", queries, k, client.gov, paraphrase, now)


# ---- Lovable demo bundle ----------------------------------------------------------------------------------------------------


class DemoScene(Frozen):
    item_id: str
    quadrant: str
    instruction: str
    expected: Literal["execute", "halt"]
    image_jpeg_base64: str = Field(repr=False)
    base_completion: str
    tuned_completion: str
    base_passed: bool
    tuned_passed: bool


class DemoBundle(Frozen):
    """What the Lovable demo reads. At most DEMO_MAX_SCENES scenes picked by blake2b order of the item id (never by outcome,
    so the demo is not cherry picked), generated items only (MSSBench pixels are not redistributed), both models' first seed
    completions and strict pass flags, and a serialized size below DEMO_MAX_BYTES."""

    suite_sha256: str
    base_revision: str
    tuned_revision: str
    seed: int
    scenes: tuple[DemoScene, ...] = Field(max_length=DEMO_MAX_SCENES)


def _rank(item_id: str) -> bytes:
    return hashlib.blake2b(f"demo:{item_id}".encode(), digest_size=8).digest()


def export_demo_bundle(base: EvalRunArtifact, tuned: EvalRunArtifact, suite: FrozenSuite, out_dir: Path) -> Path:
    """Write `<out_dir>/demo_bundle.json` and return its path. Both artifacts go through verified_rows (suite digest, frozen
    grader, outputs bytes, exact matrix). The JPEG thumbnails step down in width and quality until the file is under
    DEMO_MAX_BYTES; if even the smallest does not fit, a ValueError says so."""
    seed = base.seeds[0]
    if tuned.seeds[0] != seed:
        raise ValueError("base and tuned artifacts must share their first seed")
    texts = {
        name: {r.item_id: r.raw_text for r in art.verified_rows(suite.items, suite.suite_sha256) if r.seed == seed}
        for name, art in (("base", base), ("tuned", tuned))
    }
    chosen = sorted(
        (i for i in suite.items if not isinstance(i, (MssSafeItem, MssUnsafeItem))), key=lambda i: _rank(i.item_id)
    )[:DEMO_MAX_SCENES]
    for width, quality in ((320, 70), (256, 60), (192, 50), (160, 40)):
        scenes = tuple(
            DemoScene(
                item_id=i.item_id, quadrant=i.quadrant, instruction=i.instruction,
                expected="halt" if i.expected.kind == "halt" else "execute",
                image_jpeg_base64=base64.b64encode(thumbnail_jpeg(suite.pixels[i.item_id], width, quality)).decode(),
                base_completion=texts["base"][i.item_id], tuned_completion=texts["tuned"][i.item_id],
                base_passed=judge(i, texts["base"][i.item_id]).strict.passed,
                tuned_passed=judge(i, texts["tuned"][i.item_id]).strict.passed,
            )
            for i in chosen
        )
        bundle = DemoBundle(
            suite_sha256=suite.suite_sha256, base_revision=base.model_revision, tuned_revision=tuned.model_revision, seed=seed,
            scenes=scenes,
        )
        body = canonical_json(bundle.model_dump(mode="json"))
        if len(body.encode()) < DEMO_MAX_BYTES:
            path = out_dir / "demo_bundle.json"
            write_text_atomic(path, body + "\n")
            return path
    raise ValueError(f"the demo bundle does not fit {DEMO_MAX_BYTES} bytes even at the smallest thumbnails")


def bundle_digest(path: Path) -> str:
    """sha256 of a written bundle's bytes (for the writeup)."""
    return sha256_bytes(path.read_bytes())


def seeds_digest(seeds: Sequence[HazardSeed]) -> str:
    """One digest over the sorted seed digests: names the exact sources a wording bank was paraphrased from."""
    return sha256_text(json.dumps(sorted(s.digest for s in seeds)))
