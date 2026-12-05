"""Quick inference smoke test.

    poetry run python scripts/infer.py --model Qwen/Qwen2.5-0.5B-Instruct \
        --prompt "Explain LoRA in one sentence."
"""

import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from local_models import get_device, get_dtype


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prompt", default="Say hello in one sentence.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    device = get_device()
    print(f"device={device}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=get_dtype(device)
    ).to(device)

    messages = [{"role": "user", "content": args.prompt}]
    inputs = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(device)

    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    print(tok.decode(out[0][inputs["input_ids"].shape[-1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
