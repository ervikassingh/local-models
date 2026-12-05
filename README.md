# local-models

Run, fine-tune and RL-train Hugging Face models on your own machine with
[transformers](https://github.com/huggingface/transformers),
[TRL](https://github.com/huggingface/trl) and
[PEFT](https://github.com/huggingface/peft) (LoRA).

Developed on an Apple Silicon Mac (PyTorch **MPS** backend). The same code runs on
CUDA GPUs and falls back to CPU.

## What's in here

| Goal | Tool | Entry point |
| --- | --- | --- |
| Inference / chat | `transformers` | `scripts/infer.py` |
| Supervised fine-tuning (SFT) with LoRA | `trl.SFTTrainer` + `peft` | `scripts/sft.py` |
| Reinforcement learning (GRPO, verifiable math reward) | `trl.GRPOTrainer` + `math-verify` | `scripts/grpo.py` |
| Merge adapter, export, push to Hub | `peft` | `scripts/merge_lora.py` |
| Mac-native fast inference / LoRA | `mlx-lm` (Apple Silicon only) | see [MLX](#mlx-apple-silicon) |

## About Unsloth

[Unsloth](https://github.com/unslothai/unsloth) is **not** included. Its optimized
training kernels target NVIDIA CUDA GPUs and don't run on Apple Silicon. On a Mac, use:

- **TRL + PEFT** (this repo) for SFT and RL, or
- **MLX** (`mlx-lm`) for fast Mac-native LoRA fine-tuning.

If you later get access to a CUDA machine (Colab, RunPod, a Linux box), install
Unsloth there separately and reuse the same datasets and Hub models. Adapters trained
anywhere can be merged with `scripts/merge_lora.py`.

## Requirements

- Python **3.12** (3.12 or 3.13 are allowed; newer versions often lack ML wheels)
- [Poetry](https://python-poetry.org/) 2.x
- macOS on Apple Silicon, Linux, or Windows (CUDA recommended for anything big)
- A free [Hugging Face account](https://huggingface.co/join) for gated models and pushing

## Setup

```bash
# 1. Python 3.12 (macOS / Homebrew)
brew install python@3.12

# 2. Create the virtualenv (in-project, at ./.venv) and install
poetry env use $(brew --prefix python@3.12)/bin/python3.12
poetry install

# 3. (Optional) token for gated models / pushing to the Hub.
# Put HF_TOKEN=hf_... in .env (git-ignored). Scripts load it automatically.
# Or log in once for the CLI:
poetry run hf auth login
```

Check the device:

```bash
poetry run python -c "from local_models import get_device; print(get_device())"
# -> mps (Apple Silicon), cuda, or cpu
```

## Usage

### Inference

```bash
poetry run python scripts/infer.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --prompt "Explain LoRA in one sentence."
```

Models download to the Hugging Face cache (`~/.cache/huggingface`) on first use.

### SFT with LoRA

```bash
poetry run python scripts/sft.py --max-steps 50
```

Defaults: `Qwen/Qwen2.5-0.5B-Instruct` on 1% of `trl-lib/Capybara`, LoRA `r=16`.
Adapters are saved to `outputs/sft/`. Swap `--model` / `--dataset`, and drop the
`split="train[:1%]"` slice in the script for a real run.

### RL with GRPO

```bash
poetry run python scripts/grpo.py --max-steps 20
```

Samples several completions per prompt and rewards correct math answers using
`math-verify` (`trl.rewards.accuracy_reward`). Adapters are saved to `outputs/grpo/`.
Other TRL trainers (DPO, KTO, RLOO, reward modeling) follow the same pattern, so see
the [TRL docs](https://huggingface.co/docs/trl).

### Merge and export

```bash
poetry run python scripts/merge_lora.py --adapter outputs/sft --out outputs/sft-merged

# optionally push to the Hub
poetry run python scripts/merge_lora.py --adapter outputs/sft --out outputs/sft-merged \
  --push-to-hub your-username/my-model
```

For GGUF / llama.cpp export, convert the merged folder with llama.cpp's
`convert_hf_to_gguf.py`.

### MLX (Apple Silicon)

`mlx-lm` is installed automatically on Apple Silicon.

```bash
# generate
poetry run mlx_lm.generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --prompt "Hello"

# LoRA fine-tune (expects data/{train,valid}.jsonl)
poetry run mlx_lm.lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --train --data data --iters 200
```

## Hardware notes

- **Memory is the limit.** Rough full-precision (fp16) footprint is ~2 GB per 1B
parameters, plus extra for training. Start with 0.5B to 1.5B models; use LoRA.
- **No bitsandbytes on Mac.** 4-bit QLoRA via bitsandbytes is CUDA-only. On a Mac use
LoRA on a small model, or MLX's quantized models.
- **MPS gaps.** Some PyTorch ops are missing on MPS. If you hit one, run with
`PYTORCH_ENABLE_MPS_FALLBACK=1`. If you hit out-of-memory errors, lower
`--max-length`, `--batch-size` and `--num-generations`.
- **RL is expensive.** GRPO generates many samples per step, so keep
`--max-completion-length` and `--num-generations` small on a laptop.
- **No vLLM on Mac.** GRPO uses plain `transformers` generation here, which is slower.

## Project layout

```
.
├── pyproject.toml        # dependencies (Poetry)
├── poetry.lock
├── poetry.toml           # virtualenv lives in ./.venv
├── src/local_models/     # shared helpers (device/dtype selection)
├── scripts/
│   ├── infer.py
│   ├── sft.py
│   ├── grpo.py
│   └── merge_lora.py
└── outputs/              # training artifacts (git-ignored)
```

## Notes

- Model weights, checkpoints, datasets, caches and `.env` files are git-ignored; keep
tokens out of the repo (use `hf auth login` or an `HF_TOKEN` env var).
- Respect each model's license, and accept terms on the Hub for gated models.
