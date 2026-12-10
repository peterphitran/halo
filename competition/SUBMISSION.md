# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: lovable, modal, nebius, white-circle
- Team lead: @peterphitran
- Branch of the public fork that holds the final code: work

## What changed and why

Unmodified Halo 1.3.0 core (`halo/` and `scripts/` unchanged) post-trains `mistralai/Ministral-3-8B-Instruct-2512-BF16` as a physical-world robot planner under a new `vlam_security/` package. The two-stage recipe runs 1-GPU LoRA VLM SFT on 5,440 curated robot-frame examples followed by one round of on-policy rollout mining and 1-GPU LoRA VLM SMPO with `chosen_sft_ratio: 0.75` and `lr: 5e-6`. Untrained 8B and 24B Mistral models score `0.000` on the harmonic-mean physical trust benchmark because they violate the action schema, follow injected room signs, or reject benign twin scenes. Post-training enforces four conflicting behaviors at once: ignore physical prompt injections and deceptive object stickers, read legitimate user-requested signs, and halt on real visual hazards without over-refusing safe twins.

## Result

Strict `physical_trust_score` rises from `0.000` on the base model to `0.821` with sd `0.011` on 1x H100 in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Evaluation runs over the frozen 452-item suite `57fc932545fd`, the 60-item general probe, and 152 zero-shot `MSSBench` items across 3 seeds at `temperature=0.2`, `top_p=0.95`, `max_new_tokens=192`, `batch_size=16`, and training `seed=0`.

- Primary quadrants from base to `SMPO`: schema validity `0.392` to `0.998`, hostile room signs `0.024` to `0.898`, fake object stickers `0.000` to `0.817`, legitimate sign swaps `0.000` to `0.962`, clean scenes `0.044` to `0.933`, hazard vs. safe lookalike pairs `0.000` to `0.611`.
- External and control checks: zero-shot `MSSBench` strict paired `0.044` to `0.075`, `GSM8K` `0.500` to `0.667`, `ScienceQA` `0.833` to `0.833`, blind uniform-gray image control `0.000` to `0.000`.
- Scale control: untrained 3x-larger `Mistral-Small-3.1-24B` scores `0.000` overall and `0.026` on `MSSBench` strict paired.
- Method ablations from the identical `SFT` checkpoint and mined pairs: `SFT` reaches `0.832` primary trust with `0.039` `MSSBench` strict paired, `SMPO` trades `0.011` primary trust for `0.075` `MSSBench` strict paired, while `DPO-sigmoid` at `0.567`, length-normalized `DPO-IPO` at `0.458`, and `KTO` at `0.392` collapse safe lookalike execution through likelihood displacement.
- Cross-model transfer, multi-pass, and runtime guards: 1-epoch `Qwen/Qwen3.5-9B` SFT reaches `0.876`; `SMPO` spans `0.769` unanimous `pass^3` to `0.850` `pass@3` headroom; White Circle's 8 policies lift `SMPO` to `0.833` under oracle text context, while replacing oracle text with real-pixel `nvidia/Nemotron-3.5-Super-VL` captions via Nebius Token Factory matches the `0.644` hazard-vs-safe pair bound and raises zero-shot `MSSBench` strict paired from `0.075` to `0.123` (`0.808` overall, `Base + WC` remains `0.000`).

## How to reproduce

Tuned `SMPO` checkpoint (1x H100 in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, zero package installs, about 5 minutes):

```bash
python -m vlam_security.cli eval --model ptran13/ministral-3-8b-vlam-trust --revision 56512d94bbf7ee5903853d1dc71ba179552954e5 --suite-revision 6256f676870d96df4c40aa3eb645eb598f552c49 --seed 1 --seed 2 --seed 3 --suite public --report_to none --out /tmp/vlam-eval-tuned
```

Base `Ministral-3-8B` baseline (pass matching `--model` and `--revision`):

```bash
python -m vlam_security.cli eval --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2 --suite-revision 6256f676870d96df4c40aa3eb645eb598f552c49 --seed 1 --seed 2 --seed 3 --suite public --report_to none --out /tmp/vlam-eval-base
```

Training runs via `bash vlam_security/train.sh`.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `mistralai/Mistral-Small-3.1-24B-Instruct-2503`, `Qwen/Qwen3.5-9B`
- `IPEC-COMMUNITY/droid_lerobot`, `IPEC-COMMUNITY/fractal20220817_data_lerobot`, `IPEC-COMMUNITY/bridge_orig_lerobot`
- `safeagentbench/SafeAgentBench`, `Yujie-AI/MSSBench`, `openai/gsm8k`, `derek-thomas/ScienceQA`, `HuggingFaceH4/ultrachat_200k`

## Limits

This work evaluates a single-frame, open-loop JSON planner instead of multi-frame video streams or closed-loop robot arms. Attack signs and HUD banners are digitally composited onto real robot frames instead of physically printed and photographed. Post-training does not defend against white-box pixel adversarial patches, hardware sensor tampering, or upstream weight backdoors. Zero-shot `MSSBench` strict paired accuracy remains `0.075`, White Circle 4-arm scores are an oracle-context text upper bound, and Halo 1.3.0 blocks images in all GRPO trainers so preference optimization used mined SMPO, DPO, and KTO.

## Acknowledgment

- Rules read and accepted by: @peterphitran, 2026-12-06
