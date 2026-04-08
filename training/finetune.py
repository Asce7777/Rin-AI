# training/finetune.py
"""
QLoRA fine-tuning script for Rin using unsloth.

Fine-tunes Qwen 2.5 14B-Instruct with LoRA adapters on conversation
data collected from Rin's sessions and imported style references.

Requirements:
    pip install unsloth peft bitsandbytes datasets trl

Usage:
    python -m training.finetune
    python -m training.finetune --data training_data/export.jsonl --epochs 3
    python -m training.finetune --base-model unsloth/Qwen2.5-14B-Instruct --lora-r 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Default hyperparameters (optimized for RTX 5090 32GB VRAM + Qwen 2.5 14B)
# ---------------------------------------------------------------------------
DEFAULTS = {
    "base_model": "unsloth/Qwen2.5-14B-Instruct",
    "max_seq_length": 4096,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.05,
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "num_train_epochs": 3,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "lr_scheduler_type": "cosine",
    "fp16": False,
    "bf16": True,
    "logging_steps": 10,
    "save_steps": 100,
    "output_dir": "training_output/rin_lora",
    "seed": 42,
}


def _prepare_data(data_path: str):
    """Load and prepare the ChatML training dataset."""
    from datasets import Dataset

    entries = []
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Training data not found: {data_path}\n"
            f"Run: python -m training.exporter --format chatml --output {data_path}"
        )

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                text = obj.get("text", "")
                if text and len(text) > 50:
                    entries.append({"text": text})
            except json.JSONDecodeError:
                continue

    if not entries:
        raise ValueError(f"No valid training entries found in {data_path}")

    print(f"[FINETUNE] Loaded {len(entries)} training examples")
    dataset = Dataset.from_list(entries)
    return dataset


def run_finetune(
    data_path: str = "training_data/chatml_export.jsonl",
    base_model: str = DEFAULTS["base_model"],
    output_dir: str = DEFAULTS["output_dir"],
    max_seq_length: int = DEFAULTS["max_seq_length"],
    lora_r: int = DEFAULTS["lora_r"],
    lora_alpha: int = DEFAULTS["lora_alpha"],
    lora_dropout: float = DEFAULTS["lora_dropout"],
    per_device_train_batch_size: int = DEFAULTS["per_device_train_batch_size"],
    gradient_accumulation_steps: int = DEFAULTS["gradient_accumulation_steps"],
    learning_rate: float = DEFAULTS["learning_rate"],
    num_train_epochs: int = DEFAULTS["num_train_epochs"],
    warmup_ratio: float = DEFAULTS["warmup_ratio"],
    weight_decay: float = DEFAULTS["weight_decay"],
    seed: int = DEFAULTS["seed"],
    resume_from_checkpoint: Optional[str] = None,
):
    """
    Run QLoRA fine-tuning on the training data.

    This function:
    1. Loads Qwen 2.5 14B with 4-bit quantization
    2. Attaches LoRA adapters to attention + MLP layers
    3. Trains on ChatML-formatted conversation data
    4. Saves the LoRA adapter weights

    The adapters are typically 100-500MB and can be merged with the base
    model later for deployment via Ollama.
    """
    print("=" * 60)
    print("  Rin QLoRA Fine-Tuning")
    print("=" * 60)
    print(f"  Base model:    {base_model}")
    print(f"  LoRA rank:     {lora_r}")
    print(f"  LoRA alpha:    {lora_alpha}")
    print(f"  Batch size:    {per_device_train_batch_size}")
    print(f"  Grad accum:    {gradient_accumulation_steps}")
    print(f"  Epochs:        {num_train_epochs}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Max seq len:   {max_seq_length}")
    print(f"  Output:        {output_dir}")
    print("=" * 60)

    # Step 1: Load model with 4-bit quantization
    print("\n[FINETUNE] Loading base model with 4-bit quantization...")
    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print(
            "[FINETUNE] ERROR: unsloth not installed.\n"
            "Install with: pip install unsloth\n"
            "See: https://github.com/unslothai/unsloth"
        )
        sys.exit(1)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,  # auto-detect (bf16 on Ampere+)
        load_in_4bit=True,
    )

    # Step 2: Apply LoRA adapters
    print("[FINETUNE] Applying LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=DEFAULTS["target_modules"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[FINETUNE] Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Step 3: Prepare dataset
    print(f"\n[FINETUNE] Loading training data from {data_path}...")
    dataset = _prepare_data(data_path)

    # Step 4: Configure training
    from trl import SFTTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type="cosine",
        fp16=False,
        bf16=True,
        logging_steps=10,
        save_steps=100,
        save_total_limit=3,
        seed=seed,
        report_to="none",
        optim="adamw_8bit",
        max_grad_norm=0.3,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        packing=True,
        args=training_args,
    )

    # Step 5: Train
    print("\n[FINETUNE] Starting training...")
    if resume_from_checkpoint:
        trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        trainer.train()

    # Step 6: Save LoRA adapters
    print(f"\n[FINETUNE] Saving LoRA adapters to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Also save training config for reproducibility
    config_path = Path(output_dir) / "training_config.json"
    config = {
        "base_model": base_model,
        "data_path": data_path,
        "max_seq_length": max_seq_length,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
        "seed": seed,
        "trainable_params": trainable,
        "total_params": total,
        "dataset_size": len(dataset),
    }
    with config_path.open("w") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  LoRA adapters saved to: {output_dir}")
    print(f"  Adapter size: ~{_dir_size_mb(output_dir):.1f} MB")
    print()
    print("  Next steps:")
    print("    1. Export to Ollama:  python -m training.export_ollama")
    print("    2. Or merge + GGUF:  python -m training.export_ollama --merge --quantize q4_k_m")
    print("=" * 60)


def _dir_size_mb(path: str) -> float:
    total = 0
    for f in Path(path).rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total / (1024 * 1024)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen 2.5 for Rin")
    parser.add_argument("--data", default="training_data/chatml_export.jsonl",
                        help="Path to ChatML JSONL training data")
    parser.add_argument("--base-model", default=DEFAULTS["base_model"])
    parser.add_argument("--output", default=DEFAULTS["output_dir"])
    parser.add_argument("--max-seq-length", type=int, default=DEFAULTS["max_seq_length"])
    parser.add_argument("--lora-r", type=int, default=DEFAULTS["lora_r"])
    parser.add_argument("--lora-alpha", type=int, default=DEFAULTS["lora_alpha"])
    parser.add_argument("--lora-dropout", type=float, default=DEFAULTS["lora_dropout"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["per_device_train_batch_size"])
    parser.add_argument("--grad-accum", type=int, default=DEFAULTS["gradient_accumulation_steps"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["learning_rate"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["num_train_epochs"])
    parser.add_argument("--warmup", type=float, default=DEFAULTS["warmup_ratio"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--resume", default=None, help="Resume from checkpoint path")
    args = parser.parse_args()

    run_finetune(
        data_path=args.data,
        base_model=args.base_model,
        output_dir=args.output,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        warmup_ratio=args.warmup,
        seed=args.seed,
        resume_from_checkpoint=args.resume,
    )


if __name__ == "__main__":
    main()
