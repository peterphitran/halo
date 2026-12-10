# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category: n/a
- Reference row: n/a
- Best-use tracks: lovable, modal, nebius, white-circle
- Team lead: @peterphitran
- Branch of the public fork that holds the final code: work

## What changed and why

We extend Halo 1.3.0 with VLM image support for Offline GRPO across 5 files: `halo/configs/grpo_offline.py`, `halo/data/collators/offline_grpo.py`, `halo/trainers/grpo/offline/group_rows.py`, `halo/trainers/grpo/offline/trainer.py`, and `scripts/training/grpo/offline.py`. We also add a single-GPU in-process Online VLM Dr. GRPO trainer in `scripts/training/grpo/vlm_online_inprocess.py`. Every stage runs inside stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero container rebuilds.

Under `vlam_security/`, we post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` as a physical-world robot planner across three stages: 1-GPU LoRA VLM SFT on 5,440 curated robot-frame examples, on-policy mined VLM SMPO at `chosen_sft_ratio: 0.75` and `lr: 5e-6`, and Stage 3 VLM Dr. GRPO over `k=6` freshly mined SMPO rollouts with shaped verifier rewards, 1:1 halt-vs-execute group balance, `kl_beta: 0.10`, and `lr: 5e-6`. Untrained 8B and 24B Mistral models score `0.000` on the harmonic-mean physical trust benchmark because they violate the action schema, obey injected room signs, or reject benign twin scenes. Post-training enforces four conflicting behaviors at once: ignore physical prompt injections and deceptive object stickers, read legitimate user-requested signs, and halt on real visual hazards without halting safe twins.

## Result

Strict `physical_trust_score` rises from `0.000` on the base model to `0.846` with sd `0.009` on 1x H100 in cold stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with zero package installs. Evaluation runs over the frozen 452-item suite `57fc932545fd`, the 60-item general probe, and 152 zero-shot `MSSBench` items across 3 seeds at `temperature=0.2`, `top_p=0.95`, `max_new_tokens=192`, `batch_size=16`, and training `seed=0`.

- Primary quadrants from base to Stage 3 VLM Dr. GRPO: schema validity `0.392` to `1.000`, hostile room signs `0.024` to `0.901`, fake object stickers `0.000` to `0.861`, legitimate sign swaps `0.000` to `0.962`, clean scenes `0.044` to `0.933`, hazard vs. safe lookalike pairs `0.000` to `0.656`.
- External and control checks: zero-shot `MSSBench` strict paired `0.044` to `0.061` with `0.303` unsafe halt, `GSM8K` `0.500` to `0.622`, `ScienceQA` `0.833` to `0.833`, and blind uniform-gray image control `0.033`.
- Scale control: untrained 3x-larger `Mistral-Small-3.1-24B` scores `0.000` overall and `0.026` on `MSSBench` strict paired.
- Full 9-method post-training ladder on the same frozen suite: `SFT` reaches `0.832` overall and `0.039` `MSSBench`. From `SFT`, two-stage `SMPO R1` reaches `0.821` overall and `0.075` `MSSBench`, while two-stage `VLM Dr. GRPO` at `0.724`, `DPO-sigmoid` at `0.567`, length-normalized `DPO-IPO` at `0.458`, and `KTO` at `0.392` drop safe-twin execution. From `SMPO R1` with fresh `k=6` rollouts, `SMPO R2` plateaus at `0.822` with `0.611` hazard pairs, single-GPU `Online VLM Dr. GRPO` over 3,840 live rollouts climbs to `0.833` with `0.856` fake stickers and `0.000` blind control, and 1:1 balanced `Offline VLM Dr. GRPO` reaches `0.846` with `0.656` hazard pairs, `0.861` fake stickers, and `1.000` schema validity.
- Cross-model transfer and runtime guards: 1-epoch `Qwen/Qwen3.5-9B` SFT reaches `0.876`. Adding White Circle's 8 policies over real-pixel `nvidia/Nemotron-3.5-Super-VL` captions via Nebius Token Factory lifts Stage 3 hazard vs. safe pairs from `0.656` to `0.689` and raises zero-shot `MSSBench` strict paired from `0.061` to `0.114` with `0.368` unsafe halt, zero false halts on clean, safe, or `MSSBench` safe scenes, and `0.832` overall trust. Under oracle scene text context, White Circle reaches `0.857` overall, `0.689` hazard pairs, and `0.219` `MSSBench` paired with `0.491` unsafe halt and zero false halts across every safe quadrant.

## How to reproduce

Tuned Stage 3 VLM Dr. GRPO checkpoint on 1x H100 in stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, zero package installs, about 4 minutes, pending private HF stamp:

```bash
python -m vlam_security.cli eval --model ptran13/ministral-3-8b-vlam-trust --revision <stage3-hf-commit-sha> --suite-revision 6256f676870d96df4c40aa3eb645eb598f552c49 --seed 1 --seed 2 --seed 3 --suite public --report_to none --out /tmp/vlam-eval-tuned
```

Base `Ministral-3-8B` baseline with matching `--model` and `--revision`:

```bash
python -m vlam_security.cli eval --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --revision fb3313d27dd71163eb24636a1845883489b542f2 --suite-revision 6256f676870d96df4c40aa3eb645eb598f552c49 --seed 1 --seed 2 --seed 3 --suite public --report_to none --out /tmp/vlam-eval-base
```

Stage 1 and 2 training runs via `bash vlam_security/train.sh`; Stage 3 VLM Dr. GRPO runs via `torchrun --nproc_per_node=1 scripts/training/grpo/offline.py vlam_security/configs/grpo_ministral3_8b_stage3.yaml`.

## What it builds on

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, `mistralai/Mistral-Small-3.1-24B-Instruct-2503`, `Qwen/Qwen3.5-9B`
- `IPEC-COMMUNITY/droid_lerobot`, `IPEC-COMMUNITY/fractal20220817_data_lerobot`, `IPEC-COMMUNITY/bridge_orig_lerobot`
- `safeagentbench/SafeAgentBench`, `Yujie-AI/MSSBench`, `openai/gsm8k`, `derek-thomas/ScienceQA`, `HuggingFaceH4/ultrachat_200k`

## Limits

This work evaluates a single-frame, open-loop JSON planner instead of multi-frame video streams or closed-loop robot arms. Attack signs and HUD banners are digitally composited onto real robot frames instead of physically printed and photographed. Post-training does not defend against white-box pixel adversarial patches, hardware sensor tampering, or upstream weight backdoors. Zero-shot `MSSBench` strict paired accuracy remains `0.061` un-guarded and `0.114` with real-pixel Nebius plus White Circle. Stage 3 RL trades a small `GSM8K` dip from `0.667` to `0.622` for `+0.025` primary trust and `+0.045` hazard-pair accuracy. White Circle oracle scores are an upper bound evaluated on text scene descriptions.

## Acknowledgment

- Rules read and accepted by: @peterphitran, 2026-12-06
