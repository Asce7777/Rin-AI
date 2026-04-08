# training/dpo_train.py
"""
DPO (Direct Preference Optimization) training for Rin.

After supervised fine-tuning (SFT) via finetune.py, this script further
aligns the model using preference pairs collected from user feedback:
  - !good / !bad rated responses
  - !regen comparison pairs

DPO is much lighter than full RLHF — no reward model needed. It directly
optimizes the model to produce responses that users prefer.

Requirements:
    pip install unsloth trl peft bitsandbytes datasets

Usage:
    python -m training.dpo_train
    python -m training.dpo_train --sft-model training_output/rin_lora --data training_data/dpo_pairs.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


DEFAULTS = {
    "sft_model": "training_output/rin_lora",
    "base_model": "unsloth/Qwen2.5-14B-Instruct",
    "dpo_data": "training_data/dpo_pairs.jsonl",
    "output_dir": "training_output/rin_dpo",
    "max_seq_length": 4096,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "learning_rate": 5e-5,
    "num_train_epochs": 1,
    "warmup_ratio": 0.1,
    "beta": 0.1,  # DPO temperature — lower = stronger preference signal
    "seed": 42,
}


def _load_dpo_data(data_path: str):
    """Load DPO preference pairs into a Hugging Face Dataset."""
    from datasets import Dataset

    pairs = []
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"DPO data not found: {data_path}\n"
            "Use !regen in Discord to generate preference pairs, or manually "
            "create them in the format: {prompt, chosen, rejected}"
        )

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                prompt = obj.get("user_text", obj.get("prompt", ""))
                chosen = obj.get("chosen", "")
                rejected = obj.get("rejected", "")
                system_prompt = obj.get("system_prompt", "")

                if not prompt or not chosen or not rejected:
                    continue

                # Format as ChatML for DPO
                prompt_chatml = ""
                if system_prompt:
                    prompt_chatml += f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                prompt_chatml += f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

                pairs.append({
                    "prompt": prompt_chatml,
                    "chosen": chosen + "<|im_end|>",
                    "rejected": rejected + "<|im_end|>",
                })
            except json.JSONDecodeError:
                continue

    if not pairs:
        raise ValueError(
            f"No valid DPO pairs found in {data_path}\n"
            "Each line must have: user_text (or prompt), chosen, rejected"
        )

    print(f"[DPO] Loaded {len(pairs)} preference pairs")
    return Dataset.from_list(pairs)


def run_dpo(
    sft_model: str = DEFAULTS["sft_model"],
    base_model: str = DEFAULTS["base_model"],
    dpo_data: str = DEFAULTS["dpo_data"],
    output_dir: str = DEFAULTS["output_dir"],
    max_seq_length: int = DEFAULTS["max_seq_length"],
    per_device_train_batch_size: int = DEFAULTS["per_device_train_batch_size"],
    gradient_accumulation_steps: int = DEFAULTS["gradient_accumulation_steps"],
    learning_rate: float = DEFAULTS["learning_rate"],
    num_train_epochs: int = DEFAULTS["num_train_epochs"],
    warmup_ratio: float = DEFAULTS["warmup_ratio"],
    beta: float = DEFAULTS["beta"],
    seed: int = DEFAULTS["seed"],
):
    """
    Run DPO training to align the model with user preferences.

    This applies after the initial SFT (supervised fine-tuning) step.
    It loads the SFT-trained LoRA model and further tunes it using
    preference pairs where users indicated which response they preferred.
    """
    print("=" * 60)
    print("  Rin DPO Preference Alignment")
    print("=" * 60)
    print(f"  SFT model:     {sft_model}")
    print(f"  Base model:    {base_model}")
    print(f"  DPO data:      {dpo_data}")
    print(f"  Beta:          {beta}")
    print(f"  Batch size:    {per_device_train_batch_size}")
    print(f"  Epochs:        {num_train_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Output:        {output_dir}")
    print("=" * 60)

    # Step 1: Load the SFT model (with LoRA)
    print("\n[DPO] Loading SFT model...")
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print(
            "[DPO] ERROR: unsloth not installed.\n"
            "Install with: pip install unsloth"
        )
        sys.exit(1)

    sft_path = Path(sft_model)
    if sft_path.exists() and (sft_path / "adapter_config.json").exists():
        # Load base model + merge SFT LoRA
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, sft_model)
        model = model.merge_and_unload()
        print("[DPO] Merged SFT LoRA adapters into base model")
    else:
        # If no SFT model, start from base
        print(f"[DPO] SFT model not found at {sft_model}, using base model directly")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
        )

    # Step 2: Apply fresh LoRA for DPO
    print("[DPO] Applying LoRA for DPO training...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    # Step 3: Load DPO data
    print(f"\n[DPO] Loading preference data from {dpo_data}...")
    dataset = _load_dpo_data(dpo_data)

    # Step 4: Configure DPO trainer
    from trl import DPOTrainer, DPOConfig

    dpo_config = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        beta=beta,
        fp16=False,
        bf16=True,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        seed=seed,
        report_to="none",
        max_length=max_seq_length,
        max_prompt_length=max_seq_length // 2,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # unsloth handles reference model internally
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=dpo_config,
    )

    # Step 5: Train
    print("\n[DPO] Starting DPO training...")
    trainer.train()

    # Step 6: Save
    print(f"\n[DPO] Saving DPO-aligned model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save config
    config_path = Path(output_dir) / "dpo_config.json"
    config = {
        "sft_model": sft_model,
        "base_model": base_model,
        "dpo_data": dpo_data,
        "beta": beta,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "dataset_size": len(dataset),
    }
    with config_path.open("w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 60)
    print("  DPO Training complete!")
    print(f"  Model saved to: {output_dir}")
    print()
    print("  Next steps:")
    print("    Export to Ollama:  python -m training.export_ollama --model-dir", output_dir)
    print("=" * 60)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DPO preference alignment for Rin")
    parser.add_argument("--sft-model", default=DEFAULTS["sft_model"],
                        help="Path to SFT-trained LoRA model")
    parser.add_argument("--base-model", default=DEFAULTS["base_model"])
    parser.add_argument("--data", default=DEFAULTS["dpo_data"],
                        help="Path to DPO pairs JSONL")
    parser.add_argument("--output", default=DEFAULTS["output_dir"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["per_device_train_batch_size"])
    parser.add_argument("--grad-accum", type=int, default=DEFAULTS["gradient_accumulation_steps"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["num_train_epochs"])
    parser.add_argument("--beta", type=float, default=DEFAULTS["beta"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    args = parser.parse_args()

    run_dpo(
        sft_model=args.sft_model,
        base_model=args.base_model,
        dpo_data=args.data,
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        beta=args.beta,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
