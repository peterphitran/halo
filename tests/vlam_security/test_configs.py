"""The five Halo YAMLs: exact key sets, the data contract (no test_size, whole checkpoints), repo ids and the LoRA regex."""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path

import pytest

from vlam_security import pipeline
from vlam_security.corpus import CORPUS_REPO, hub_dataset_spec

yaml = importlib.import_module("yaml")
ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "vlam_security" / "configs"
NAMES = ("sft_ministral3_8b", "smpo_ministral3_8b_r1", "smpo_ministral3_8b_r2", "grpo_ministral3_8b_stage3", "sft_qwen35_9b", "smpo_qwen35_9b_r1")

COMMON = {
    "use_liger_kernel", "dataset", "use_peft", "lora_target_modules", "per_device_train_batch_size", "per_device_eval_batch_size",
    "gradient_accumulation_steps", "gradient_checkpointing", "gradient_checkpointing_kwargs", "bf16", "lr_scheduler_type", "max_length",
    "remove_unused_columns", "eval_strategy", "save_strategy", "save_total_limit", "save_only_model", "logging_steps", "logging_first_step", "report_to",
    "dataloader_num_workers", "seed",
}
SFT = {
    "model_name_or_path", "model_revision", "conversation_field", "images_field", "lora_r", "lora_alpha", "num_train_epochs", "learning_rate",
    "warmup_steps", "packing", "assistant_message_template", "output_dir", "save_steps", "eval_steps",
}
SMPO = {
    "model_name_or_path", "beta", "target_margin", "initial_margin", "chosen_sft_ratio", "loss_type", "lora_r", "lora_alpha", "num_train_epochs",
    "learning_rate", "warmup_steps", "max_prompt_length", "generate_eval_examples", "output_dir", "save_steps", "eval_steps",
}
GRPO = {
    "model_name_or_path", "loss_type", "policy_gradient_formulation", "advantage_method", "kl_beta", "max_prompt_length", "max_completion_length",
    "drop_degenerate_groups", "generate_eval_examples", "use_chunked_grpo_logprobs", "lora_r", "lora_alpha", "num_train_epochs", "learning_rate",
    "warmup_steps", "output_dir", "eval_steps",
}
EXPECTED_KEYS = {
    "sft_ministral3_8b": SFT | COMMON,
    "smpo_ministral3_8b_r1": SMPO | COMMON,
    "smpo_ministral3_8b_r2": SMPO | COMMON,
    "grpo_ministral3_8b_stage3": GRPO | (COMMON - {"max_length"}),
    "sft_qwen35_9b": (SFT | COMMON | {"attn_implementation", "pad_token", "eos_token"}),
    "smpo_qwen35_9b_r1": (SMPO | COMMON | {"attn_implementation", "pad_token", "eos_token"}),
}
# Keys Halo defines itself in halo/configs (the rest come from TRL's ModelConfig and the HF trainer arguments).
HALO_OWNED = {
    "assistant_message_template", "beta", "chosen_sft_ratio", "conversation_field", "eos_token", "generate_eval_examples",
    "images_field", "initial_margin", "loss_type", "max_length", "max_prompt_length", "pad_token", "remove_unused_columns", "target_margin",
}


def load(name: str) -> dict[str, object]:
    loaded = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return {str(k): v for k, v in loaded.items()}


def test_every_yaml_parses_with_safe_load_and_has_exactly_halos_key_set() -> None:
    assert sorted(p.stem for p in CONFIGS.glob("*.yaml")) == sorted(NAMES)
    for name in NAMES:
        assert set(load(name)) == EXPECTED_KEYS[name], name
    assert len(EXPECTED_KEYS["sft_ministral3_8b"]) == 36 and len(EXPECTED_KEYS["smpo_ministral3_8b_r1"]) == 38


def test_the_keys_halo_owns_still_exist_in_halos_config_dataclasses() -> None:
    fields: set[str] = set()
    for path in (ROOT / "halo" / "configs").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                fields |= {b.target.id for b in node.body if isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name)}
    assert fields >= HALO_OWNED
    assert set().union(*EXPECTED_KEYS.values()) >= HALO_OWNED


@pytest.mark.parametrize("name", NAMES)
def test_data_contract_keys(name: str) -> None:
    cfg = load(name)
    assert "test_size" not in cfg  # Halo maps a `validation` split to its test split only while test_size is unset
    assert cfg["save_only_model"] is False and cfg["use_peft"] is True and cfg["use_liger_kernel"] is False
    assert cfg["report_to"] == "none" and cfg["bf16"] is True and cfg["remove_unused_columns"] is False
    text = (CONFIGS / f"{name}.yaml").read_text(encoding="utf-8")
    assert len(re.findall(r"^dataset:.*$", text, re.MULTILINE)) == 1  # the pipeline rewrites exactly this line
    assert isinstance(cfg["dataset"], str) and cfg["dataset"].startswith(f"{CORPUS_REPO}:") and "@" not in cfg["dataset"]


def test_dataset_specs_are_repo_colon_config_with_the_ptran13_namespace() -> None:
    assert load("sft_ministral3_8b")["dataset"] == "ptran13/vlam-security-corpus:sft" == hub_dataset_spec("sft")
    assert load("smpo_ministral3_8b_r1")["dataset"] == "ptran13/vlam-security-corpus:smpo_r1"
    assert load("smpo_ministral3_8b_r2")["dataset"] == "ptran13/vlam-security-corpus:smpo_r2"
    assert load("sft_qwen35_9b")["dataset"] == "ptran13/vlam-security-corpus:sft"
    assert load("smpo_qwen35_9b_r1")["dataset"] == "ptran13/vlam-security-corpus:smpo_r1"
    for path in CONFIGS.glob("*.yaml"):
        assert "peterphitran" not in path.read_text(encoding="utf-8")


def test_lora_target_modules_is_one_regex_that_addresses_only_the_language_tower() -> None:
    for name in NAMES:
        pattern = load(name)["lora_target_modules"]
        assert isinstance(pattern, str)
        regex = re.compile(pattern)
        for hit in ("model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.35.mlp.down_proj", "language_model.layers.0.self_attn.o_proj"):
            assert regex.fullmatch(hit), (name, hit)
        for miss in (
            "model.vision_tower.transformer.layers.0.attention.q_proj", "model.vision_tower.transformer.layers.0.feed_forward.gate_proj",
            "model.language_model.layers.3.input_layernorm", "model.language_model.embed_tokens", "lm_head", "model.multi_modal_projector.linear_1",
        ):
            assert not regex.fullmatch(miss), (name, miss)


def test_the_ministral_recipe_is_pinned_and_follows_the_models_quirks() -> None:
    sft = load("sft_ministral3_8b")
    sources = {s["repo"]: s for s in json.loads((ROOT / "vlam_security" / "sources.json").read_text())["sources"]}
    assert sft["model_name_or_path"] == pipeline.BASE_MODEL == "mistralai/Ministral-3-8B-Instruct-2512-BF16"
    assert sft["model_revision"] == pipeline.BASE_MODEL_REVISION == sources[pipeline.BASE_MODEL]["revision"] == "fb3313d27dd71163eb24636a1845883489b542f2"
    assert sft["assistant_message_template"] == "[/INST]" and sft["packing"] is False
    assert sft["conversation_field"] == "conversation" and sft["images_field"] == "images"
    for name in ("smpo_ministral3_8b_r1", "smpo_ministral3_8b_r2"):
        smpo = load(name)
        assert smpo["max_prompt_length"] == 1536 and smpo["loss_type"] == "smooth_lower_bound" and smpo["generate_eval_examples"] is False
        assert "images_field" not in smpo and "packing" not in smpo
    qwen = load("sft_qwen35_9b")
    assert qwen["model_revision"] == sources["Qwen/Qwen3.5-9B"]["revision"] and qwen["assistant_message_template"] == "<|im_start|>assistant\n"


def test_pipeline_stage_configs_are_the_committed_yamls() -> None:
    stages = [s for s in pipeline._PIPELINE if isinstance(s, pipeline._TrainStage)]
    assert [s.config for s in stages] == [f"vlam_security/configs/{n}.yaml" for n in ("sft_ministral3_8b", "smpo_ministral3_8b_r1")]
    assert all((ROOT / s.config).is_file() for s in stages)
