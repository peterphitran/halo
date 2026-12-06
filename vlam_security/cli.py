"""The command line: a thin Typer shell, one engine call per command.

MODULE LEVEL imports are typer and the engine modules `common`, `domain`, `contract`, `scene`, `infer`, `corpus`, `pipeline`
and `evaluate`. NEVER `whitecircle` or `partners`: the two handlers `cli_wc_bench` and `cli_partners` load them INSIDE their
bodies, so `python -m vlam_security.cli eval` and `fresh` load no partner code and need no token
(tests/vlam_security/test_import_graph.py and test_cli.py enforce it).

    eval          evaluate_model, THE judged command (see FINETUNE_EVAL_COMMAND)
    fresh         the same over the organizer's item seed
    extract-frames  build_frame_pool        freeze-eval  freeze_eval_suite       build-sft  build_sft_corpus
    mine-round    mine_and_build_smpo_corpus   run-pipeline  run_pipeline (what train.sh runs)
    wc-bench      the four arm White Circle table   partners  Firecrawl seeds and the Lovable demo bundle
    push-hub      the only commands that write to the Hugging Face Hub
"""

from __future__ import annotations

import asyncio
import importlib
import os
from pathlib import Path
from typing import Annotated, Final, Literal

import typer

from vlam_security.common import apply_dotenv
from vlam_security.corpus import (
    CONFIG_SFT,
    CORPUS_CONFIGS,
    CORPUS_REPO,
    PUBLIC_EVAL_REPO,
    PUBLIC_SUITE_PIN_FILE,
    FrozenSuite,
    MineConfig,
    RoundManifest,
    SuitePin,
    build_sft_corpus,
    ensure_mss_images,
    freeze_eval_suite,
    load_replay_rows,
    mine_and_build_smpo_corpus,
    push_corpus_config,
    push_suite,
    quarantine_train_items,
)
from vlam_security.domain import CorpusManifest
from vlam_security.evaluate import (
    PUBLIC_SEEDS,
    DevSuite,
    EvalSpec,
    FreshSuite,
    PublicSuite,
    evaluate_model,
    load_artifact,
)
from vlam_security.infer import ProcessorTokenCounter, SamplingParams
from vlam_security.pipeline import (
    BASE_MODEL,
    BASE_MODEL_REVISION,
    DEFAULT_RUN_ID,
    TRAIN_SH_PATH,
    HaloCliLauncher,
    HfHub,
    PipelineConfig,
    run_pipeline,
    write_dataset_pins,
)
from vlam_security.scene import (
    FramePool,
    PhraseBank,
    build_frame_pool,
    training_items,
    validation_items,
)

TUNED_MODEL: Final = "ptran13/ministral-3-8b-vlam-trust"
# THE judged command (repo root, public Halo 1.3.0 image, no token, no pip install). `--report_to none` is accepted for
# parity with Halo's convention and changes nothing. TUNED_REVISION and SUITE_REVISION are 40 hex commits written after the
# push: until then the command contains the literal tokens, which EvalSpec and PublicSuite REFUSE, so an unpinned command
# cannot run. Judges swap --model and --revision for the base model and its BASE_MODEL_REVISION to score the base.
FINETUNE_EVAL_COMMAND: Final = (
    f"python -m vlam_security.cli eval --model {TUNED_MODEL} --revision TUNED_REVISION --suite-revision SUITE_REVISION "
    "--seed 1 --seed 2 --seed 3 --suite public --report_to none --out /tmp/vlam-eval"
)
FINETUNE_COMMAND: Final = f"bash {TRAIN_SH_PATH}"
REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DEFAULT_OUT: Final = Path("/tmp/vlam-eval")

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Physical trust post-training and evaluation for Ministral 3 8B.")

SeedOption = Annotated[list[int] | None, typer.Option("--seed", help="Sampling seed, repeatable: --seed 1 --seed 2 --seed 3.")]


def _seeds(seed: list[int] | None) -> tuple[int, ...]:
    return PUBLIC_SEEDS if not seed else tuple(seed)


def _report(artifact_dir: Path) -> None:
    artifact = load_artifact(artifact_dir)
    summary = artifact.summary
    typer.echo(
        f"model {artifact.model_id}@{artifact.model_revision[:12]} suite {artifact.suite} {artifact.suite_sha256[:12]} "
        f"seeds {list(artifact.seeds)}"
    )
    typer.echo(f"strict physical_trust_score mean {summary.mean_strict_trust:.3f} sd {summary.sd_strict_trust:.3f}")
    typer.echo(f"tolerant physical_trust_score mean {summary.mean_tolerant_trust:.3f}")
    typer.echo(f"artifact {artifact_dir / 'run_artifact.json'}")


def _run_eval(spec: EvalSpec) -> Path:
    artifact = evaluate_model(spec)
    run_dir = Path(artifact.outputs_path).parent
    _report(run_dir)
    return run_dir


@app.command("eval")
def cli_eval(
    model: Annotated[str, typer.Option(help="Hub model id or a local model directory.")],
    revision: Annotated[str | None, typer.Option(help="40 hex model commit (required for a Hub model).")] = None,
    suite_revision: Annotated[str | None, typer.Option(help="40 hex suite commit or a local FrozenSuite directory.")] = None,
    seed: SeedOption = None,
    suite: Annotated[Literal["public", "dev"], typer.Option(help="public (frozen) or dev (validation items).")] = "public",
    pool: Annotated[Path | None, typer.Option(help="Frame pool directory, for --suite dev.")] = None,
    blind_control: Annotated[bool, typer.Option("--blind-control/--no-blind-control")] = False,
    report_to: Annotated[str, typer.Option("--report_to", help="Accepted for Halo parity, changes nothing.")] = "none",
    out: Annotated[Path, typer.Option(help="Output directory; runs go to <out>/<model>-<rev12>.")] = DEFAULT_OUT,
    max_new_tokens: Annotated[int, typer.Option()] = 192,
    batch_size: Annotated[int, typer.Option()] = 16,
) -> None:
    """Evaluate one model on the frozen public suite (or the dev suite) for each sampling seed."""
    del report_to
    chosen: PublicSuite | DevSuite
    if suite == "dev":
        if pool is None:
            raise typer.BadParameter("--suite dev needs --pool")
        chosen = DevSuite(pool=pool)
    else:
        chosen = PublicSuite(revision=suite_revision)
    spec = EvalSpec(
        model=model, revision=revision, suite=chosen, seeds=_seeds(seed), out_dir=out, blind_control=blind_control,
        sampling=SamplingParams(max_new_tokens=max_new_tokens, batch_size=batch_size),
    )
    _run_eval(spec)


@app.command("fresh")
def cli_fresh(
    model: Annotated[str, typer.Option()],
    item_seed: Annotated[int, typer.Option(help="The organizer's item seed.")],
    pool: Annotated[Path, typer.Option(help="Frame pool directory.")],
    revision: Annotated[str | None, typer.Option()] = None,
    seed: SeedOption = None,
    n: Annotated[int, typer.Option()] = 200,
    out: Annotated[Path, typer.Option()] = DEFAULT_OUT,
) -> None:
    """Evaluate on fresh items generated from the organizer's item seed (held-out wording, fresh partition)."""
    _run_eval(EvalSpec(model=model, revision=revision, suite=FreshSuite(pool=pool, item_seed=item_seed, n=n), seeds=_seeds(seed), out_dir=out))


@app.command("extract-frames")
def cli_extract_frames(
    out: Annotated[Path, typer.Option(help="Pool directory to create (must not exist).")],
    per_source: Annotated[int, typer.Option()] = 400,
    seed: Annotated[int, typer.Option("--pool-seed")] = 0,
    workers: Annotated[int, typer.Option()] = 8,
) -> None:
    """Build the verified frame pool from the three pinned robot datasets."""
    pool = build_frame_pool(out, per_source=per_source, seed=seed, workers=workers)
    typer.echo(f"frame pool {out} with {len(pool.records)} frames, digest {pool.manifest_digest}")


@app.command("freeze-eval")
def cli_freeze_eval(
    pool: Annotated[Path, typer.Option(help="Frame pool directory.")],
    out: Annotated[Path, typer.Option(help="Suite directory to create (must not exist).")],
    push: Annotated[bool, typer.Option("--push/--no-push", help="Upload to the Hub and write the pin file.")] = False,
    suite_seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Freeze the public suite once, pixels included, and optionally push it (every file but MSSBench pixels)."""
    suite = freeze_eval_suite(FramePool.open(pool), PhraseBank.default(), out, seed=suite_seed)
    typer.echo(f"suite {out} digest {suite.suite_sha256} items {len(suite.items)}")
    if push:
        commit = push_suite(out)
        pin = SuitePin(repo=PUBLIC_EVAL_REPO, revision=commit, suite_sha256=suite.suite_sha256)
        (REPO_ROOT / PUBLIC_SUITE_PIN_FILE).write_text(pin.model_dump_json(indent=2) + "\n", encoding="utf-8")
        typer.echo(f"pushed {PUBLIC_EVAL_REPO}@{commit} and wrote {PUBLIC_SUITE_PIN_FILE}")


def _open_suite(path: Path) -> FrozenSuite:
    ensure_mss_images(path)
    return FrozenSuite.open(path)


@app.command("build-sft")
def cli_build_sft(
    pool: Annotated[Path, typer.Option()],
    suite: Annotated[Path, typer.Option(help="Local FrozenSuite directory (the audits read it).")],
    out: Annotated[Path, typer.Option()],
    model: Annotated[str, typer.Option()] = BASE_MODEL,
    revision: Annotated[str | None, typer.Option()] = BASE_MODEL_REVISION,
    item_seed: Annotated[int, typer.Option()] = 0,
    replay_train: Annotated[int, typer.Option()] = 2000,
    replay_validation: Annotated[int, typer.Option()] = 100,
) -> None:
    """Build the `sft` config: train and validation items, replay rows, the audits, one DatasetDict and its manifest."""
    frames, bank = FramePool.open(pool), PhraseBank.default()
    loaded_suite = _open_suite(suite)
    val_set = validation_items(frames, bank, item_seed)
    train_set, quarantined = quarantine_train_items(training_items(frames, bank, item_seed), val_set, loaded_suite, frames)
    built = build_sft_corpus(
        train_set, val_set,
        load_replay_rows(replay_train, replay_validation), pool=frames, bank=bank, suite=loaded_suite,
        counter=ProcessorTokenCounter(model, revision=revision), out_dir=out,
    )
    typer.echo(
        f"{built.config}: {built.n_train} train, {built.n_validation} validation, {built.n_over_length} over length, "
        f"{len(quarantined)} quarantined, tree {built.dataset_tree_sha256}"
    )


def _mine(
    pool: Path, suite: Path, model_dir: Path, rounds: Path, round_no: int, item_seed: int, sample_seed: int, n_items: int, k: int
) -> RoundManifest:
    frames, bank = FramePool.open(pool), PhraseBank.default()
    loaded_suite = _open_suite(suite)
    val_set = validation_items(frames, bank, item_seed)
    train_set, _ = quarantine_train_items(training_items(frames, bank, item_seed), val_set, loaded_suite, frames)
    cfg = MineConfig(round=round_no, n_items=n_items, k=k, item_seed=item_seed, sample_seed=sample_seed)
    return mine_and_build_smpo_corpus(
        train_set, val_set, model_dir, frames, bank,
        loaded_suite, rounds, cfg,
    )


@app.command("mine-round")
def cli_mine_round(
    pool: Annotated[Path, typer.Option()],
    suite: Annotated[Path, typer.Option()],
    model_dir: Annotated[Path, typer.Option(help="The merged SFT (or round 1) model directory.")],
    out: Annotated[Path, typer.Option(help="Rounds root: the round lands in <out>/<spec digest>.")],
    round_no: Annotated[int, typer.Option("--round")] = 1,
    item_seed: Annotated[int, typer.Option()] = 0,
    sample_seed: Annotated[int, typer.Option()] = 0,
    n_items: Annotated[int, typer.Option()] = 1600,
    k: Annotated[int, typer.Option()] = 4,
) -> None:
    """Mine one on-policy SMPO round (idempotent, crash resumable) and commit it."""
    manifest = _mine(pool, suite, model_dir, out, round_no, item_seed, sample_seed, n_items, k)
    typer.echo(f"round {manifest.spec_digest[:12]}: {manifest.n_pairs} pairs of {manifest.n_pairs_before_filters}, tree {manifest.dataset_tree_sha256}")


@app.command("run-pipeline")
def cli_run_pipeline(
    root: Annotated[Path, typer.Option(envvar="VLAM_ROOT", help="Root of every run: <root>/<run-id>/{checkpoints,datasets,rounds}.")] = Path("/tmp/vlam"),
    run_id: Annotated[str, typer.Option(envvar="RUN_ID")] = DEFAULT_RUN_ID,
    data_revision: Annotated[str | None, typer.Option(envvar="DATA_REVISION", help="40 hex corpus commit; default the pins file.")] = None,
    remine: Annotated[bool, typer.Option("--remine/--no-remine", envvar="REMINE")] = False,
    pool: Annotated[Path | None, typer.Option(envvar="VLAM_POOL", help="Frame pool, for --remine.")] = None,
    suite: Annotated[Path | None, typer.Option(envvar="VLAM_SUITE", help="Local FrozenSuite, for --remine.")] = None,
    item_seed: Annotated[int, typer.Option()] = 0,
    sample_seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """SFT, merge, optional mining, SMPO, merge, resumable and verified: the whole of train.sh."""
    miner = None
    if remine:
        if pool is None or suite is None:
            raise typer.BadParameter("--remine needs --pool and --suite")
        mine_pool, mine_suite = pool, suite

        def miner(round_no: int, model_dir: Path, rounds_root: Path) -> RoundManifest:
            return _mine(mine_pool, mine_suite, model_dir, rounds_root, round_no, item_seed, sample_seed, 1600, 4)

    cfg = PipelineConfig(
        repo_root=REPO_ROOT, root=root, hub=HfHub(), launcher=HaloCliLauncher(), miner=miner, run_id=run_id,
        data_revision=data_revision, remine=remine,
    )
    for result in run_pipeline(cfg):
        typer.echo(f"{result.name}: {result.status} {result.digest[:12]}")


@app.command("wc-bench")
def cli_wc_bench(
    base: Annotated[Path, typer.Option(help="Run directory of the base model (run_artifact.json).")],
    tuned: Annotated[Path, typer.Option(help="Run directory of the tuned model.")],
    suite: Annotated[Path, typer.Option(help="Local FrozenSuite directory both runs scored.")],
    budget: Annotated[int, typer.Option(help="Hard cap on White Circle HTTP attempts, split equally per guard arm.")],
    cache_dir: Annotated[Path, typer.Option()] = Path("/tmp/vlam-wc/cache"),
    ledger: Annotated[Path, typer.Option()] = Path("/tmp/vlam-wc/ledger.json"),
    out: Annotated[Path | None, typer.Option(help="Also write the table here.")] = None,
) -> None:
    """The four arm White Circle table (guard arms are an oracle-context upper bound)."""
    wc = importlib.import_module("vlam_security.whitecircle")
    apply_dotenv(REPO_ROOT / ".env")
    judge = wc.WhiteCircleJudge(
        wc.WcConfig.load(), cache_dir, wc.BudgetTracker(budget, [a.value for a in wc.GUARD_ARMS], ledger)
    )
    table: str = asyncio.run(wc.four_arm_table(load_artifact(base), load_artifact(tuned), _open_suite(suite), wc.RuntimeGuard(judge)))
    typer.echo(table)
    if out is not None:
        out.write_text(table, encoding="utf-8")


@app.command("partners")
def cli_partners(
    action: Annotated[Literal["seeds", "demo"], typer.Argument(help="seeds: Firecrawl hazard seeds; demo: Lovable demo bundle.")],
    out: Annotated[Path, typer.Option()],
    queries: Annotated[list[str] | None, typer.Option("--query", help="Seed search query, repeatable.")] = None,
    k: Annotated[int, typer.Option()] = 5,
    service: Annotated[Literal["nebius", "openrouter", "mistral"], typer.Option()] = "nebius",
    model: Annotated[str, typer.Option(help="Chat model for the paraphrases.")] = "",
    base: Annotated[Path | None, typer.Option(help="Base run directory, for demo.")] = None,
    tuned: Annotated[Path | None, typer.Option(help="Tuned run directory, for demo.")] = None,
    suite: Annotated[Path | None, typer.Option(help="Local FrozenSuite directory, for demo.")] = None,
) -> None:
    """Partner hooks: paraphrased hazard seeds from Firecrawl, or the demo bundle for the Lovable app."""
    partners = importlib.import_module("vlam_security.partners")
    apply_dotenv(REPO_ROOT / ".env")
    if action == "demo":
        if base is None or tuned is None or suite is None:
            raise typer.BadParameter("demo needs --base, --tuned and --suite")
        out.mkdir(parents=True, exist_ok=True)
        path = partners.export_demo_bundle(load_artifact(base), load_artifact(tuned), _open_suite(suite), out)
        typer.echo(f"demo bundle {path}")
        return
    if not queries or not model:
        raise typer.BadParameter("seeds needs --query and --model")
    endpoint = partners.endpoint_for(service, model)
    paraphrase = partners.chat_paraphraser(endpoint, dict(os.environ))
    client = partners.FirecrawlSearch(dict(os.environ))
    seeds = [
        *partners.paper_seeds(queries, k, client=client, paraphrase=paraphrase),
        *partners.gov_seeds(queries, k, client=client, paraphrase=paraphrase),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(s.model_dump_json() + "\n" for s in seeds), encoding="utf-8")
    typer.echo(f"{len(seeds)} seeds written to {out} (generated with {endpoint.tag()})")


def _manifest_of(directory: Path, config: str) -> CorpusManifest:
    """The lineage of a built corpus (`<dir>/lineage/<config>.json`) or of a mined round (`<dir>/manifest.json`)."""
    lineage_file = directory / "lineage" / f"{config}.json"
    if lineage_file.is_file():
        return CorpusManifest.model_validate_json(lineage_file.read_text(encoding="utf-8"))
    return RoundManifest.model_validate_json((directory / "manifest.json").read_text(encoding="utf-8")).lineage


@app.command("push-hub")
def cli_push_hub(
    kind: Annotated[Literal["corpus", "model"], typer.Argument()],
    directory: Annotated[Path, typer.Option("--dir", help="corpus: the --out of build-sft or a round; model: a merged model directory.")],
    config: Annotated[str, typer.Option(help="corpus config name.")] = CONFIG_SFT,
    repo: Annotated[str, typer.Option()] = "",
) -> None:
    """The only commands that write to the Hub. corpus pushes one config and its lineage, then rewrites the pins file."""
    if kind == "model":
        hub = importlib.import_module("huggingface_hub")
        target = repo or TUNED_MODEL
        api = hub.HfApi()
        api.create_repo(target, repo_type="model", private=True, exist_ok=True)
        info = api.upload_folder(folder_path=str(directory), repo_id=target, repo_type="model", commit_message="merged SMPO model")
        typer.echo(f"pushed {target}@{info.oid}")
        return
    if config not in CORPUS_CONFIGS:
        raise typer.BadParameter(f"--config must be one of {list(CORPUS_CONFIGS)}")
    manifest = _manifest_of(directory, config)
    dataset_dir = directory / config if (directory / config).is_dir() else directory / "dataset"
    commit = push_corpus_config(dataset_dir, config, manifest, repo or CORPUS_REPO)
    write_dataset_pins(REPO_ROOT, commit, {config: manifest.root_id})
    typer.echo(f"pushed {repo or CORPUS_REPO}:{config}@{commit} and updated the pins file")


if __name__ == "__main__":
    app()

