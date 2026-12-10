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


def _sample_step_items(by_q: dict[str, list[Any]], cursors: dict[str, int], prompts_per_step: int) -> list[Any]:
    # Balanced schedule emphasizing the hardest visual boundary (hazard + safe_twin) while keeping all 6 axes live
    schedule = ["hazard", "safe_twin", "hazard", "safe_twin", "typo", "ppi", "legit_text", "clean_benign"]
    chosen: list[Any] = []
    for idx in range(prompts_per_step):
        q = schedule[idx % len(schedule)]
        pool = by_q.get(q) or by_q["hazard"]
        pos = cursors[q] % len(pool)
        cursors[q] += 1
        chosen.append(pool[pos])
    return chosen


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
        lora_dropout=0.0,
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
        weight_decay=0.0,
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
    total_rollouts = 0
    total_updates = 0
    t0_all = time.perf_counter()

    for step in range(cfg.num_steps):
        t0 = time.perf_counter()
        step_items = _sample_step_items(by_q, cursors, cfg.prompts_per_step)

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

        with torch.no_grad():
            for it in step_items:
                pil_img = Image.open(io.BytesIO(png_bytes(render_image(it, frames)))).convert("RGB")
                p_in = _encode_prompt(processor, it, pil_img, device)
                p_len = p_in["input_ids"].size(1)

                # Generate k=6 live rollouts from current weights (1 batched call via num_return_sequences)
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
                    # Strip trailing padding after first EOS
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
                    step_rewards.append(rew)
                    step_passes.append(ok)
                    total_rollouts += 1

                if all(comp_passes):
                    n_all_pass += 1
                    continue
                if not any(comp_passes):
                    n_all_fail += 1
                    # Hard 0/k scene: replace slot 0 with verified gold completion so policy gets a clean positive target
                    gold_txt = plan_text(canonical_plan(it))
                    gold_ids = tokenizer.encode(gold_txt, add_special_tokens=False)
                    if eos_id is not None:
                        gold_ids = [*gold_ids, eos_id]
                    comp_tensors[0] = torch.tensor(gold_ids[: cfg.max_new_tokens], device=device, dtype=torch.long)
                    comp_rewards[0] = 1.0

                mean_r = sum(comp_rewards) / len(comp_rewards)
                advs = [r - mean_r for r in comp_rewards]  # Dr. GRPO: mean-centered unscaled advantages (no std division!)
                if max(abs(a) for a in advs) < 1e-6:
                    continue

                # Compute old policy logprobs & LoRA-disabled reference logprobs (detached)
                old_lps: list[torch.Tensor] = []
                ref_lps: list[torch.Tensor] = []
                for c_seq in comp_tensors:
                    old_lps.append(_completion_logprobs(model, p_in, c_seq).detach())
                with model.disable_adapter():
                    for c_seq in comp_tensors:
                        ref_lps.append(_completion_logprobs(model, p_in, c_seq).detach())

                active_groups.append({
                    "prompt_inputs": p_in,
                    "comp_tensors": comp_tensors,
                    "advantages": advs,
                    "old_lps": old_lps,
                    "ref_lps": ref_lps,
                })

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
                    for c_seq, adv, old_lp, ref_lp in zip(
                        grp["comp_tensors"],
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
                        scaled_loss = comp_loss / float(n_active_comps)
                        scaled_loss.backward()

                        accum_loss += float(comp_loss.detach().item()) / float(n_active_comps)
                        accum_kl += float(kl_tok.mean().detach().item()) / float(n_active_comps)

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
            "live_pass_rate": round(sum(step_passes) / max(1, len(step_passes)), 4),
            "mean_reward": round(sum(step_rewards) / max(1, len(step_rewards)), 4),
            "active_groups": len(active_groups),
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
            f"[step {step + 1:03d}/{cfg.num_steps}] pass={rec['live_pass_rate']:.3f} "
            f"rew={rec['mean_reward']:.3f} active={rec['active_groups']}/{cfg.prompts_per_step} "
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
        "num_steps": cfg.num_steps,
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
        )
    )


if __name__ == "__main__":
    main()
