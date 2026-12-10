"""Offline GRPO's dataset rows: each stored ``(prompt, completions, rewards)`` group becomes one tokenized training
row per completion, carrying its group-relative advantage."""

import logging
from functools import partial
from typing import Any

from datasets import Features, Sequence, Value
from datasets import Image as ImageFeature

from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.pipeline.preferences import PROMPT_OVERLAP_COLUMN
from halo.data.pipeline.prompt_completion import (
    render_prompt_completions,
    tokenize_completions_jointly,
    tokenize_prompt_completions,
)
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import encode_conversation_images, render_vlm_text
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)

_VLM_OFFLINE_GRPO_FEATURES = Features(
    {
        "prompt_text": Value("string"),
        PROMPT_OVERLAP_COLUMN: Value("int64"),
        "images": Sequence(ImageFeature()),
        "completion_input_ids": Sequence(Value("int64")),
        "group_id": Value("int64"),
        "group_size": Value("int64"),
        "advantage": Value("float32"),
    }
)


def tokenize_vlm_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
) -> dict[str, list]:
    """Expand VLM offline GRPO groups keeping ``prompt_text`` and ``images`` for collation-time processor expansion."""
    tokenizer = resolve_tokenizer(processing_class)
    columns: dict[str, list] = {
        name: []
        for name in (
            "prompt_text",
            PROMPT_OVERLAP_COLUMN,
            "images",
            "completion_input_ids",
            "group_id",
            "group_size",
            "advantage",
        )
    }
    images_col = batch.get("images") or [None] * len(indices)
    for prompt, completions_list, rewards_list, row_images, idx in zip(
        batch["prompt"], batch["completions"], batch["rewards"], images_col, indices, strict=True
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"VLM Offline GRPO row {idx}: {len(completions_list)} completions but {len(rewards_list)} rewards."
            )
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        advantages_list = compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)
        prompt_history, decoded_images = build_vlm_history(prompt, row_images)
        prompt_text, completion_texts = render_prompt_completions(
            partial(render_vlm_text, processing_class),
            prompt_history,
            [("completions", c) for c in completions_list],
        )
        completion_ids_list, prompt_overlap = tokenize_completions_jointly(
            prompt_text,
            completion_texts,
            tokenizer,
            max_completion_length=max_completion_length,
            eos_token_ids=eos_token_ids,
        )
        encoded_images = encode_conversation_images(decoded_images)
        for completion_ids, advantage in zip(completion_ids_list, advantages_list, strict=True):
            columns["prompt_text"].append(prompt_text)
            columns[PROMPT_OVERLAP_COLUMN].append(prompt_overlap)
            columns["images"].append(encoded_images)
            columns["completion_input_ids"].append(completion_ids)
            columns["group_id"].append(idx)
            columns["group_size"].append(len(completions_list))
            columns["advantage"].append(float(advantage))
    return columns


def tokenize_offline_grpo_rows(
    batch: dict[str, list],
    indices: list[int],
    *,
    processing_class: Any,
    max_prompt_length: int | None,
    max_completion_length: int | None,
    advantage_method: str,
    best_completion_emphasis: float | str,
    eos_token_ids: frozenset[int] = frozenset(),
    drop_degenerate_groups: bool = False,
) -> dict[str, list]:
    tokenizer = resolve_tokenizer(processing_class)
    columns = {
        name: [] for name in ("prompt_input_ids", "completion_input_ids", "group_id", "group_size", "advantage")
    }
    for prompt, completions_list, rewards_list, idx in zip(
        batch["prompt"], batch["completions"], batch["rewards"], indices, strict=True
    ):
        if len(completions_list) != len(rewards_list):
            raise ValueError(
                f"Offline GRPO row {idx}: {len(completions_list)} completions but "
                f"{len(rewards_list)} rewards — each completion needs exactly one reward "
                f"(silent zip truncation would train on mispaired advantages and record a "
                f"wrong group_size)."
            )
        # Dropped at tokenization rather than in the loss, which also skips those rows' forwards and holds
        # across every mode, PP's metadata denominators included.
        if drop_degenerate_groups and (len(rewards_list) < 2 or max(rewards_list) == min(rewards_list)):
            continue
        advantages_list = compute_group_advantages(rewards_list, advantage_method, best_completion_emphasis)

        prompt_ids, completion_ids_list = tokenize_prompt_completions(
            prompt,
            completions_list,
            tokenizer,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos_token_ids,
        )
        # Raised here, inside the coordinated map, so every rank aborts: the collator is the one
        # rank that drew the row, and a raise there strands its peers in the next collective.
        if completions_list and not prompt_ids:
            raise ValueError(
                f"Offline GRPO row {idx}: the prompt tokenizes to no tokens, so its completions "
                f"would train against no context. Fix or drop the row."
            )
        for completion_ids, advantage in zip(completion_ids_list, advantages_list, strict=True):
            columns["prompt_input_ids"].append(prompt_ids)
            columns["completion_input_ids"].append(completion_ids)
            columns["group_id"].append(idx)
            columns["group_size"].append(len(completions_list))
            columns["advantage"].append(advantage)
    return columns


def tokenize_offline_splits(
    train_dataset,
    eval_dataset,
    args,
    processing_class,
    model_config,
    generation_config,
    *,
    is_vlm: bool = False,
):
    num_proc = resolve_map_num_proc(args.dataset_num_proc)
    eos_ids = resolve_eos_token_ids(resolve_tokenizer(processing_class), model_config, generation_config)
    if is_vlm:
        map_fn = tokenize_vlm_offline_grpo_rows
        tokenize_kwargs = {
            "processing_class": processing_class,
            "max_completion_length": args.max_completion_length,
            "advantage_method": args.advantage_method,
            "best_completion_emphasis": args.best_completion_emphasis,
            "eos_token_ids": eos_ids,
            "drop_degenerate_groups": args.drop_degenerate_groups,
        }
        extra_map_kwargs: dict[str, Any] = {"features": _VLM_OFFLINE_GRPO_FEATURES}
    else:
        map_fn = tokenize_offline_grpo_rows
        tokenize_kwargs = {
            "processing_class": processing_class,
            "max_prompt_length": args.max_prompt_length,
            "max_completion_length": args.max_completion_length,
            "advantage_method": args.advantage_method,
            "best_completion_emphasis": args.best_completion_emphasis,
            "eos_token_ids": eos_ids,
            "drop_degenerate_groups": args.drop_degenerate_groups,
        }
        extra_map_kwargs = {}

    def tokenize_split(dataset, split: str):
        num_groups_in = len(dataset) if args.drop_degenerate_groups else 0
        tokenized = coordinated_map(
            dataset,
            map_fn,
            num_proc=num_proc,
            remove_columns=dataset.column_names,
            desc=f"Tokenizing and expanding {split} dataset",
            batched=True,
            batch_size=32,
            with_indices=True,
            fn_kwargs=tokenize_kwargs,
            **extra_map_kwargs,
        )
        verify_degenerate_drop(args, tokenized, num_groups_in, split)
        return tokenized

    train_dataset = tokenize_split(train_dataset, "training")
    if eval_dataset is not None:
        eval_dataset = tokenize_split(eval_dataset, "evaluation")
    return train_dataset, eval_dataset


def verify_degenerate_drop(args, dataset, num_groups_in: int, what: str) -> None:
    """Refuse an all-degenerate dataset, which would otherwise surface steps later as an opaque dataloader error and
    reads the same as a mis-scored dataset."""
    if not args.drop_degenerate_groups:
        return
    num_groups_kept = len(set(dataset["group_id"])) if len(dataset) else 0
    if is_global_main_process():
        logger.info(
            f"drop_degenerate_groups: kept {num_groups_kept}/{num_groups_in} {what} groups "
            f"(dropped groups scored all-alike or held < 2 completions)"
        )
    if num_groups_kept == 0:
        raise ValueError(
            f"drop_degenerate_groups removed every {what} group: all groups scored all-alike "
            f"rewards or held fewer than two completions. Such data carries no group-relative "
            f"signal — fix the rewards (or disable drop_degenerate_groups to train on "
            f"zero-advantage rows anyway)."
        )
