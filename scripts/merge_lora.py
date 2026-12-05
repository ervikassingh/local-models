"""Merge a LoRA adapter into its base model and optionally push to the Hub.

    poetry run python scripts/merge_lora.py --adapter outputs/sft --out outputs/sft-merged
    poetry run python scripts/merge_lora.py --adapter outputs/sft --out outputs/sft-merged \
        --push-to-hub your-username/my-model
"""

import argparse

from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Path to the saved LoRA adapter")
    p.add_argument("--out", required=True, help="Where to write the merged model")
    p.add_argument("--push-to-hub", default=None, help="Optional Hub repo id")
    args = p.parse_args()

    model = AutoPeftModelForCausalLM.from_pretrained(args.adapter).merge_and_unload()
    tok = AutoTokenizer.from_pretrained(args.adapter)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        tok.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
