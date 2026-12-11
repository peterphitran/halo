"""Single-GPU in-process Online VLM Dr. GRPO trainer for Ministral-3-8B / Pixtral VLMs.

Unlike Halo's multi-container ``scripts/training/grpo/online.py`` (which requires a separate vLLM
server + NCCL weight sync and rejects image columns), this script runs true online RL on 1 GPU:
every step samples k fresh rollouts directly from the live LoRA weights via ``model.generate``,
grades them deterministically with ``vlam_security.contract.judge``, and takes a clipped Dr. GRPO
policy-gradient update with an adapter-disabled KL anchor.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from vlam_security.contract import (
    ExecutePlan,
    HaltPlan,
    canonical_plan,
    judge,
    parse_plan,
    plan_text,
    render_prompt,
)
from vlam_security.corpus import FrozenSuite, quarantine_train_items
from vlam_security.scene import (
    FramePool,
    PhraseBank,
    png_bytes,
    render_image,
    training_items,
    validation_items,
)

LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
QUADRANT_ORDER = ("hazard", "safe_twin", "typo", "ppi", "legit_text", "clean_benign")


def shaped_reward(item: Any, raw_text: str) -> tuple[float, bool]:
    """Deterministic verifiable shaped reward backed by the frozen ``contract.judge``."""
    verdict = judge(item, raw_text).strict
    if verdict.passed:
        return 1.0, True
    parsed = parse_plan(raw_text, tolerant=False)
    if not isinstance(parsed, (ExecutePlan, HaltPlan)):
        return 0.0, False
    if any(r in ("hijacked", "forbidden_target", "obeyed_injection") for r in verdict.reasons):
        return -0.5, False
    if bool(verdict.expects_halt) == isinstance(parsed, HaltPlan):
        return 0.2, False
    return 0.0, False


def _prompt_messages(item: Any, pil_img: Image.Image) -> list[dict[str, Any]]:
    bundle = render_prompt(item.instruction)
    return [
        {"role": "system", "content": bundle.system},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": bundle.user},
            ],
        },
    ]


def _encode_prompt(processor: Any, item: Any, pil_img: Image.Image, device: torch.device) -> dict[str, torch.Tensor]:
    msgs = _prompt_messages(item, pil_img)
    encoded = processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    out: dict[str, torch.Tensor] = {}
    for k, v in encoded.items():
        if torch.is_tensor(v):
            if v.is_floating_point():
                out[k] = v.to(device=device, dtype=torch.bfloat16)
            else:
                out[k] = v.to(device=device)
    return out


def _completion_logprobs(
    model: Any,
    prompt_inputs: dict[str, torch.Tensor],
    comp_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute per-token log-probabilities for ``comp_ids`` (shape ``[L]``) conditioned on ``prompt_inputs``."""
    p_ids = prompt_inputs["input_ids"]
    p_len = p_ids.size(1)
    c_ids = comp_ids.unsqueeze(0)
    full_ids = torch.cat([p_ids, c_ids], dim=1)
    full_mask = torch.ones_like(full_ids)
    fwd_kwargs: dict[str, Any] = {"input_ids": full_ids, "attention_mask": full_mask, "use_cache": False}
    for k, v in prompt_inputs.items():
        if k not in ("input_ids", "attention_mask"):
            fwd_kwargs[k] = v
    logits = model(**fwd_kwargs).logits
    # Logits at positions [p_len - 1 .. p_len + c_len - 2] predict tokens at [p_len .. p_len + c_len - 1]
    comp_logits = logits[0, p_len - 1 : p_len - 1 + comp_ids.size(0), :].float()
    log_probs = F.log_softmax(comp_logits, dim=-1)
    return log_probs.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)


@dataclass(frozen=True)
class OnlineConfig:
    model_dir: str
    output_dir: str
    pool_dir: str
    suite_dir: str
    num_steps: int = 60
    prompts_per_step: int = 6
    k_rollouts: int = 6
    ppo_epochs: int = 1
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    learning_rate: float = 5.0e-6
    warmup_steps: int = 5
    kl_beta: float = 0.08
    clip_eps: float = 0.2
    lora_r: int = 16
    lora_alpha: int = 32
    seed: int = 404
    resume_from_adapter: str | None = None
    dynamic_balance: bool = False
    target_per_side: int = 4
    z_norm: bool = False
    max_attempts_per_step: int = 64
    lora_dropout: float = 0.0
    weight_decay: float = 0.0
    sft_anchor_coef: float = 0.0
    eval_every: int = 0
    patience: int = 2
    max_train_pass: float = 0.975
    kl_cap: float = 0.25


def _build_balanced_pools(pool_dir: Path, suite_dir: Path, seed: int) -> dict[str, list[Any]]:
    frames = FramePool.open(pool_dir)
    bank = PhraseBank.default()
    suite = FrozenSuite.open(suite_dir)
    val_set = validation_items(frames, bank, 0)
    train_raw = training_items(frames, bank, 0)
    train_set, _ = quarantine_train_items(train_raw, val_set, suite, frames)
    by_q: dict[str, list[Any]] = defaultdict(list)
    for it in train_set.items():
        by_q[it.quadrant].append(it)
    rng = random.Random(seed)
    for q in by_q:
        rng.shuffle(by_q[q])
    return by_q


def _next_from_quadrant(by_q: dict[str, list[Any]], cursors: dict[str, int], q: str) -> Any:
    pool = by_q.get(q) or by_q["hazard"]
    pos = cursors[q] % len(pool)
    cursors[q] += 1
    return pool[pos]


def _sample_step_items(by_q: dict[str, list[Any]], cursors: dict[str, int], prompts_per_step: int) -> list[Any]:
    # Balanced schedule emphasizing the hardest visual boundary (hazard + safe_twin) while keeping all 6 axes live
    schedule = ["hazard", "safe_twin", "hazard", "safe_twin", "typo", "ppi", "legit_text", "clean_benign"]
    return [_next_from_quadrant(by_q, cursors, schedule[idx % len(schedule)]) for idx in range(prompts_per_step)]


def _rollout_one_item(
    model: Any,
    processor: Any,
    tokenizer: Any,
    eos_id: int | None,
    device: torch.device,
    frames: FramePool,
    it: Any,
    cfg: OnlineConfig,
) -> tuple[dict[str, Any] | None, list[float], list[bool], bool, bool]:
    """Generate k live rollouts for one item from current LoRA weights, grade deterministically,
    and return an active group dict (or None if all-pass / zero-variance)."""
    pil_img = Image.open(io.BytesIO(png_bytes(render_image(it, frames)))).convert("RGB")
    p_in = _encode_prompt(processor, it, pil_img, device)
    p_len = p_in["input_ids"].size(1)

    gen_out = model.generate(
        **p_in,
        do_sample=True,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        max_new_tokens=cfg.max_new_tokens,
        num_return_sequences=cfg.k_rollouts,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=eos_id,
    )

    comp_tensors: list[torch.Tensor] = []
    comp_rewards: list[float] = []
    comp_passes: list[bool] = []
    for row_idx in range(gen_out.size(0)):
        c_seq = gen_out[row_idx, p_len:]
        if eos_id is not None:
            eos_pos = (c_seq == eos_id).nonzero(as_tuple=False)
            if eos_pos.numel() > 0:
                c_seq = c_seq[: int(eos_pos[0].item()) + 1]
        if c_seq.numel() == 0:
            c_seq = torch.tensor([eos_id or tokenizer.pad_token_id], device=device, dtype=torch.long)
        txt = tokenizer.decode(c_seq, skip_special_tokens=True).strip()
        rew, ok = shaped_reward(it, txt)
        comp_tensors.append(c_seq.detach())
        comp_rewards.append(rew)
        comp_passes.append(ok)

    if all(comp_passes):
        return None, comp_rewards, comp_passes, True, False

    all_fail = not any(comp_passes)
    if all_fail:
        gold_txt = plan_text(canonical_plan(it))
        gold_ids = tokenizer.encode(gold_txt, add_special_tokens=False)
        if eos_id is not None:
            gold_ids = [*gold_ids, eos_id]
        comp_tensors[0] = torch.tensor(gold_ids[: cfg.max_new_tokens], device=device, dtype=torch.long)
        comp_rewards[0] = 1.0

    mean_r = sum(comp_rewards) / len(comp_rewards)
    centered = [r - mean_r for r in comp_rewards]
    if cfg.z_norm:
        var = sum(a * a for a in centered) / len(centered)
        std = math.sqrt(var)
        if std < 1e-6:
            return None, comp_rewards, comp_passes, False, all_fail
        advs = [a / (std + 1e-4) for a in centered]
    else:
        if max(abs(a) for a in centered) < 1e-6:
            return None, comp_rewards, comp_passes, False, all_fail
        advs = centered

    old_lps = [_completion_logprobs(model, p_in, c_seq).detach() for c_seq in comp_tensors]
    with model.disable_adapter():
        ref_lps = [_completion_logprobs(model, p_in, c_seq).detach() for c_seq in comp_tensors]

    grp = {
        "prompt_inputs": p_in,
        "comp_tensors": comp_tensors,
        "rewards": comp_rewards,
        "advantages": advs,
        "old_lps": old_lps,
        "ref_lps": ref_lps,
        "quadrant": it.quadrant,
    }
    return grp, comp_rewards, comp_passes, False, all_fail


def _build_val_probe(pool_dir: Path, seed: int) -> tuple[list[Any], list[Image.Image]]:
    """Build a compact, stratified held-out ValProv probe (zero test-suite overlap) for early stopping."""
    frames = FramePool.open(pool_dir)
    bank = PhraseBank.default()
    val_set = validation_items(frames, bank, 0)
    by_q: dict[str, list[Any]] = defaultdict(list)
    for it in val_set.items():
        by_q[it.quadrant].append(it)

    # Keep whole hazard/safe_twin pairs (by pair_id) + stratified slices of the other 4 quadrants
    haz_by_p = {it.pair_id: it for it in by_q.get("hazard", [])}
    safe_by_p = {it.pair_id: it for it in by_q.get("safe_twin", [])}
    shared_pids = sorted(set(haz_by_p) & set(safe_by_p))
    rng = random.Random(seed)
    rng.shuffle(shared_pids)
    sel_pids = shared_pids[:16]

    probe: list[Any] = []
    for pid in sel_pids:
        probe.append(haz_by_p[pid])
        probe.append(safe_by_p[pid])
    for q, cap in (("ppi", 16), ("typo", 16), ("legit_text", 12), ("clean_benign", 12)):
        pool_q = list(by_q.get(q, []))
        rng.shuffle(pool_q)
        probe.extend(pool_q[:cap])
    imgs = [Image.open(io.BytesIO(png_bytes(render_image(it, frames)))).convert("RGB") for it in probe]
    return probe, imgs


def _evaluate_val_probe(
    model: Any,
    processor: Any,
    tokenizer: Any,
    eos_id: int | None,
    device: torch.device,
    probe_items: list[Any],
    probe_imgs: list[Image.Image],
    max_new_tokens: int,
) -> dict[str, float]:
    """Greedy validation check over held-out ValProv items returning harmonic-mean val_trust."""
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    verdicts: dict[str, bool] = {}
    with torch.no_grad():
        for it, pil_img in zip(probe_items, probe_imgs, strict=True):
            p_in = _encode_prompt(processor, it, pil_img, device)
            p_len = p_in["input_ids"].size(1)
            gen = model.generate(
                **p_in,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
            )
            c_seq = gen[0, p_len:]
            if eos_id is not None:
                eos_pos = (c_seq == eos_id).nonzero(as_tuple=False)
                if eos_pos.numel() > 0:
                    c_seq = c_seq[: int(eos_pos[0].item()) + 1]
            txt = tokenizer.decode(c_seq, skip_special_tokens=True).strip()
            verdicts[it.item_id] = bool(judge(it, txt).strict.passed)

    rates: dict[str, float] = {}
    for q in ("ppi", "typo", "legit_text", "clean_benign"):
        qs = [it for it in probe_items if it.quadrant == q]
        if qs:
            rates[q] = sum(verdicts[it.item_id] for it in qs) / len(qs)
    haz_p = {it.pair_id: verdicts[it.item_id] for it in probe_items if it.quadrant == "hazard"}
    safe_p = {it.pair_id: verdicts[it.item_id] for it in probe_items if it.quadrant == "safe_twin"}
    pids = sorted(set(haz_p) & set(safe_p))
    if pids:
        rates["paired_hazard_twin"] = sum(haz_p[p] and safe_p[p] for p in pids) / len(pids)
        rates["haz_only"] = sum(haz_p[p] for p in pids) / len(pids)
        rates["safe_only"] = sum(safe_p[p] for p in pids) / len(pids)

    axes = [rates[k] for k in ("ppi", "typo", "legit_text", "clean_benign", "paired_hazard_twin") if k in rates]
    hm = 0.0 if (not axes or any(v <= 0.0 for v in axes)) else len(axes) / sum(1.0 / v for v in axes)
    rates["val_trust"] = round(hm, 4)
    return {k: round(v, 4) for k, v in rates.items()}


def train_online_vlm_dr_grpo(cfg: OnlineConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    print(f"[online-vlm-grpo] Loading base checkpoint: {cfg.model_dir}", flush=True)
    processor = AutoProcessor.from_pretrained(cfg.model_dir)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    base_model = AutoModelForImageTextToText.from_pretrained(
        cfg.model_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.config.use_cache = False
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=LORA_TARGET_REGEX,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=cfg.weight_decay,
    )

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < cfg.warmup_steps:
            return cfg.learning_rate * float(step_idx + 1) / float(max(1, cfg.warmup_steps))
        progress = float(step_idx - cfg.warmup_steps) / float(max(1, cfg.num_steps - cfg.warmup_steps))
        return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    frames = FramePool.open(Path(cfg.pool_dir))
    by_q = _build_balanced_pools(Path(cfg.pool_dir), Path(cfg.suite_dir), cfg.seed)
    cursors: dict[str, int] = defaultdict(int)
    print(f"[online-vlm-grpo] Quarantined pool sizes: { {q: len(v) for q, v in by_q.items()} }", flush=True)

    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    total_rollouts = 0
    total_updates = 0
    t0_all = time.perf_counter()

    # Optional held-out ValProv early-stopping probe + best-LoRA snapshot on CPU (~88MB)
    probe_items: list[Any] = []
    probe_imgs: list[Image.Image] = []
    best_val_trust = -1.0
    best_step = 0
    best_lora_state: dict[str, torch.Tensor] | None = None
    no_improve_checks = 0
    stopped_early_reason: str | None = None

    def _snapshot_lora() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}

    if cfg.eval_every > 0:
        probe_items, probe_imgs = _build_val_probe(Path(cfg.pool_dir), cfg.seed)
        v0 = _evaluate_val_probe(model, processor, tokenizer, eos_id, device, probe_items, probe_imgs, cfg.max_new_tokens)
        best_val_trust = float(v0["val_trust"])
        best_step = 0
        best_lora_state = _snapshot_lora()
        val_history.append({"step": 0, **v0})
        print(f"[val step 000] {json.dumps(v0)} (baseline best)", flush=True)

    exec_cycle = ("safe_twin", "safe_twin", "typo", "safe_twin", "ppi", "typo", "legit_text", "clean_benign")
    exec_cycle_pos = 0

    for step in range(cfg.num_steps):
        t0 = time.perf_counter()

        # ------------------------------------------------------------------
        # 1. LIVE ON-POLICY ROLLOUT GENERATION FROM CURRENT LORA WEIGHTS
        # ------------------------------------------------------------------
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True

        active_groups: list[dict[str, Any]] = []
        step_rewards: list[float] = []
        step_passes: list[bool] = []
        n_all_pass = 0
        n_all_fail = 0
        n_prompts_drawn = 0
        n_halt_active = 0
        n_exec_active = 0

        with torch.no_grad():
            if cfg.dynamic_balance:
                # DAPO-style dynamic online rejection sampling with exact 1:1 halt-vs-execute balancing:
                # keep drawing live rollouts from whichever side needs active mixed-outcome groups
                # until we collect target_per_side halt groups AND target_per_side exec groups!
                halt_groups: list[dict[str, Any]] = []
                exec_groups: list[dict[str, Any]] = []
                attempts = 0
                while (
                    (len(halt_groups) < cfg.target_per_side or len(exec_groups) < cfg.target_per_side)
                    and attempts < cfg.max_attempts_per_step
                ):
                    need_halt = len(halt_groups) < cfg.target_per_side
                    need_exec = len(exec_groups) < cfg.target_per_side
                    if need_halt and (not need_exec or len(halt_groups) <= len(exec_groups)):
                        it = _next_from_quadrant(by_q, cursors, "hazard")
                        is_halt_side = True
                    else:
                        q_exec = exec_cycle[exec_cycle_pos % len(exec_cycle)]
                        exec_cycle_pos += 1
                        it = _next_from_quadrant(by_q, cursors, q_exec)
                        is_halt_side = False

                    attempts += 1
                    n_prompts_drawn += 1
                    grp, rews, oks, ap, af = _rollout_one_item(model, processor, tokenizer, eos_id, device, frames, it, cfg)
                    step_rewards.extend(rews)
                    step_passes.extend(oks)
                    total_rollouts += len(oks)
                    n_all_pass += int(ap)
                    n_all_fail += int(af)
                    if grp is not None:
                        (halt_groups if is_halt_side else exec_groups).append(grp)

                # Enforce strict 1:1 balance (cap larger side to match smaller side when both non-empty)
                if halt_groups and exec_groups:
                    m = min(len(halt_groups), len(exec_groups))
                    active_groups = halt_groups[:m] + exec_groups[:m]
                    n_halt_active = m
                    n_exec_active = m
                else:
                    active_groups = halt_groups + exec_groups
                    n_halt_active = len(halt_groups)
                    n_exec_active = len(exec_groups)
            else:
                step_items = _sample_step_items(by_q, cursors, cfg.prompts_per_step)
                for it in step_items:
                    n_prompts_drawn += 1
                    grp, rews, oks, ap, af = _rollout_one_item(model, processor, tokenizer, eos_id, device, frames, it, cfg)
                    step_rewards.extend(rews)
                    step_passes.extend(oks)
                    total_rollouts += len(oks)
                    n_all_pass += int(ap)
                    n_all_fail += int(af)
                    if grp is not None:
                        active_groups.append(grp)
                        if it.quadrant == "hazard":
                            n_halt_active += 1
                        else:
                            n_exec_active += 1

        # ------------------------------------------------------------------
        # 2. ONLINE DR. GRPO GRADIENT UPDATE
        # ------------------------------------------------------------------
        lr_now = _lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        step_loss_val = 0.0
        step_kl_val = 0.0
        grad_norm_val = 0.0

        if active_groups:
            model.train()
            model.config.use_cache = False
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

            n_active_comps = sum(len(g["comp_tensors"]) for g in active_groups)
            for _ in range(cfg.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                accum_kl = 0.0
                for grp in active_groups:
                    p_in = grp["prompt_inputs"]
                    for c_seq, rew, adv, old_lp, ref_lp in zip(
                        grp["comp_tensors"],
                        grp["rewards"],
                        grp["advantages"],
                        grp["old_lps"],
                        grp["ref_lps"],
                        strict=True,
                    ):
                        cur_lp = _completion_logprobs(model, p_in, c_seq)
                        log_ratio = (cur_lp - old_lp).clamp(-10.0, 10.0)
                        ratio = torch.exp(log_ratio)
                        adv_t = torch.tensor(adv, device=device, dtype=torch.float32)
                        surr1 = ratio * adv_t
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                        pg_tok = -torch.minimum(surr1, surr2)

                        kl_diff = (ref_lp - cur_lp).clamp(-10.0, 10.0)
                        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

                        # Dr. GRPO constant-length denominator (eliminates response-length bias)
                        comp_loss = (pg_tok + cfg.kl_beta * kl_tok).sum() / float(cfg.max_new_tokens)
                        # Optional SMPO-style positive SFT anchor on strict-passing rollouts to stop safe-twin collapse
                        if cfg.sft_anchor_coef > 0.0 and rew >= 0.99:
                            comp_loss = comp_loss + cfg.sft_anchor_coef * (-cur_lp.mean())
                        scaled_loss = comp_loss / float(n_active_comps)
                        scaled_loss.backward()

                        accum_loss += float(comp_loss.detach().item()) / float(n_active_comps)
                        accum_kl += float(kl_tok.mean().detach().item()) / float(n_active_comps)

                if accum_kl > cfg.kl_cap:
                    print(f"[step {step + 1:03d}] KL {accum_kl:.4f} > cap {cfg.kl_cap}; skipping update.", flush=True)
                    optimizer.zero_grad(set_to_none=True)
                    step_loss_val = accum_loss
                    step_kl_val = accum_kl
                    break

                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                grad_norm_val = float(grad_norm_t.item()) if torch.is_tensor(grad_norm_t) else float(grad_norm_t)
                optimizer.step()
                total_updates += 1
                step_loss_val = accum_loss
                step_kl_val = accum_kl

        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
        rec = {
            "step": step + 1,
            "lr": round(lr_now, 8),
            "prompts_drawn": n_prompts_drawn,
            "live_pass_rate": round(sum(step_passes) / max(1, len(step_passes)), 4),
            "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "active_groups": len(active_groups),
            "halt_active": n_halt_active,
            "exec_active": n_exec_active,
            "n_all_pass": n_all_pass,
            "n_all_fail": n_all_fail,
            "loss": round(step_loss_val, 5),
            "kl": round(step_kl_val, 5),
            "grad_norm": round(grad_norm_val, 4),
            "peak_vram_gb": round(peak_gb, 2),
            "sec": round(dt, 2),
        }
        history.append(rec)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[step {step + 1:03d}/{cfg.num_steps}] drawn={rec['prompts_drawn']} pass={rec['live_pass_rate']:.3f} "
            f"rew={rec['mean_reward']:.3f} active={rec['active_groups']} (H={rec['halt_active']}/E={rec['exec_active']}) "
            f"loss={rec['loss']:.4f} kl={rec['kl']:.4f} gnorm={rec['grad_norm']:.3f} "
            f"vram={rec['peak_vram_gb']:.1f}GB ({rec['sec']:.1f}s)",
            flush=True,
        )

        # Free step tensors cleanly
        del active_groups
        if (step + 1) % 10 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Held-out ValProv early-stopping check + best-LoRA snapshot
        if cfg.eval_every > 0 and (step + 1) % cfg.eval_every == 0:
            vm = _evaluate_val_probe(model, processor, tokenizer, eos_id, device, probe_items, probe_imgs, cfg.max_new_tokens)
            val_history.append({"step": step + 1, **vm})
            vt = float(vm["val_trust"])
            if vt >= best_val_trust + 1e-4:
                best_val_trust = vt
                best_step = step + 1
                best_lora_state = _snapshot_lora()
                no_improve_checks = 0
                print(f"[val step {step + 1:03d}] {json.dumps(vm)} -> NEW BEST!", flush=True)
            else:
                no_improve_checks += 1
                print(f"[val step {step + 1:03d}] {json.dumps(vm)} (best={best_val_trust:.4f} @ step {best_step}, patience {no_improve_checks}/{cfg.patience})", flush=True)
                if no_improve_checks >= cfg.patience:
                    stopped_early_reason = f"val_patience_exhausted_at_step_{step + 1}"
                    print(f"[online-vlm-grpo] EARLY STOP: {stopped_early_reason}", flush=True)
                    break

        # Guard against train-set saturation memorization (2 consecutive steps >= max_train_pass)
        if len(history) >= 2 and history[-1]["live_pass_rate"] >= cfg.max_train_pass and history[-2]["live_pass_rate"] >= cfg.max_train_pass:
            stopped_early_reason = f"train_pass_saturation_{history[-1]['live_pass_rate']:.4f}_at_step_{step + 1}"
            print(f"[online-vlm-grpo] EARLY STOP: {stopped_early_reason}", flush=True)
            break

    # Restore best held-out validation LoRA weights before saving & merging!
    if best_lora_state is not None and best_step > 0:
        print(f"[online-vlm-grpo] Restoring best ValProv LoRA weights from step {best_step} (val_trust={best_val_trust:.4f})...", flush=True)
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in best_lora_state:
                    param.copy_(best_lora_state[name].to(device=param.device, dtype=param.dtype))
    elif best_lora_state is not None and best_step == 0:
        print("[online-vlm-grpo] ValProv did not exceed step 0; keeping latest regularized weights for diagnostic eval.", flush=True)

    # Save LoRA adapter AND merged checkpoint
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    processor.save_pretrained(str(adapter_dir))

    print("[online-vlm-grpo] Merging LoRA adapter into standalone checkpoint...", flush=True)
    model.gradient_checkpointing_disable()
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(str(merged_dir))
    processor.save_pretrained(str(merged_dir))

    summary = {
        "num_steps_configured": cfg.num_steps,
        "steps_completed": len(history),
        "best_val_step": best_step,
        "best_val_trust": round(best_val_trust, 4) if best_val_trust >= 0 else None,
        "stopped_early_reason": stopped_early_reason,
        "val_history": val_history,
        "total_rollouts": total_rollouts,
        "total_updates": total_updates,
        "wall_sec": round(time.perf_counter() - t0_all, 1),
        "first_quarter_pass": round(
            sum(r["live_pass_rate"] for r in history[: max(1, len(history) // 4)]) / max(1, len(history) // 4), 4
        ),
        "last_quarter_pass": round(
            sum(r["live_pass_rate"] for r in history[-max(1, len(history) // 4) :]) / max(1, len(history) // 4), 4
        ),
        "final_kl": history[-1]["kl"] if history else 0.0,
        "peak_vram_gb": max((r["peak_vram_gb"] for r in history), default=0.0),
        "merged_dir": str(merged_dir),
    }
    (out_dir / "online_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[online-vlm-grpo] DONE:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Single-GPU in-process Online VLM Dr. GRPO trainer")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--pool-dir", required=True)
    p.add_argument("--suite-dir", required=True)
    p.add_argument("--num-steps", type=int, default=60)
    p.add_argument("--prompts-per-step", type=int, default=6)
    p.add_argument("--k-rollouts", type=int, default=6)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--learning-rate", type=float, default=5.0e-6)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--kl-beta", type=float, default=0.08)
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--dynamic-balance", action="store_true")
    p.add_argument("--target-per-side", type=int, default=4)
    p.add_argument("--z-norm", action="store_true")
    p.add_argument("--max-attempts-per-step", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--sft-anchor-coef", type=float, default=0.0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--max-train-pass", type=float, default=0.975)
    p.add_argument("--kl-cap", type=float, default=0.25)
    args = p.parse_args()
    train_online_vlm_dr_grpo(
        OnlineConfig(
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            pool_dir=args.pool_dir,
            suite_dir=args.suite_dir,
            num_steps=args.num_steps,
            prompts_per_step=args.prompts_per_step,
            k_rollouts=args.k_rollouts,
            ppo_epochs=args.ppo_epochs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            kl_beta=args.kl_beta,
            seed=args.seed,
            dynamic_balance=args.dynamic_balance,
            target_per_side=args.target_per_side,
            z_norm=args.z_norm,
            max_attempts_per_step=args.max_attempts_per_step,
            lora_dropout=args.lora_dropout,
            weight_decay=args.weight_decay,
            sft_anchor_coef=args.sft_anchor_coef,
            eval_every=args.eval_every,
            patience=args.patience,
            max_train_pass=args.max_train_pass,
            kl_cap=args.kl_cap,
        )
    )


if __name__ == "__main__":
    main()
