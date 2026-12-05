"""RL with TRL's GRPO and a verifiable math reward (math-verify).

    poetry run python scripts/grpo.py --max-steps 20

Small defaults for a laptop. Adapters are saved to outputs/grpo/.
"""

import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from trl.rewards import accuracy_reward

from local_models import get_device


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--dataset", default="trl-lib/DeepMath-103K")
    p.add_argument("--output-dir", default="outputs/grpo")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--num-generations", type=int, default=4)
    p.add_argument("--max-completion-length", type=int, default=256)
    args = p.parse_args()

    print(f"device={get_device()}")
    dataset = load_dataset(args.dataset, split="train[:1%]")

    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=1e-5,
        logging_steps=1,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=accuracy_reward,
        args=config,
        train_dataset=dataset,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
