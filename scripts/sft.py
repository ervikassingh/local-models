"""Supervised fine-tuning with TRL + LoRA.

    poetry run python scripts/sft.py --max-steps 50

Defaults are deliberately small so it fits on a laptop. Adapters are saved to
outputs/sft/.
"""

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

from local_models import get_device


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="trl-lib/Capybara")
    p.add_argument("--output-dir", default="outputs/sft")
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    args = p.parse_args()

    print(f"device={get_device()}")
    # Small slice for a quick run; remove the slice for a real one.
    dataset = load_dataset(args.dataset, split="train[:1%]")

    config = SFTConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        learning_rate=2e-4,
        logging_steps=5,
        save_steps=50,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=args.model,
        args=config,
        train_dataset=dataset,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
