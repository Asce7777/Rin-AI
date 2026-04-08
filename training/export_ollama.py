# training/export_ollama.py
"""
Export fine-tuned Rin model to Ollama.

Pipeline:
  1. Merge LoRA adapter weights into the base model
  2. Convert to GGUF format (via llama.cpp or unsloth)
  3. Create an Ollama Modelfile with the proper chat template
  4. Register with Ollama: `ollama create rin-custom -f Modelfile`

After export, update RIN_LOCAL_LLM in .env to point to the new model.

Requirements:
    pip install unsloth
    # For manual GGUF conversion, install llama.cpp:
    #   git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make

Usage:
    python -m training.export_ollama
    python -m training.export_ollama --model-dir training_output/rin_lora --quantize q4_k_m
    python -m training.export_ollama --model-dir training_output/rin_dpo --name rin-dpo
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional


DEFAULTS = {
    "model_dir": "training_output/rin_lora",
    "base_model": "unsloth/Qwen2.5-14B-Instruct",
    "merged_output": "training_output/rin_merged",
    "gguf_output": "training_output/rin_gguf",
    "quantize": "q4_k_m",
    "ollama_name": "rin-custom",
    "max_seq_length": 4096,
}

# Ollama Modelfile template for Qwen 2.5 ChatML format
_MODELFILE_TEMPLATE = """\
FROM {gguf_path}

TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER num_ctx {num_ctx}

SYSTEM \"\"\"You are Rin, a voice assistant and companion with a distinct personality. You're warm, witty, and genuinely engaged in conversation.\"\"\"
"""


def merge_lora(
    model_dir: str = DEFAULTS["model_dir"],
    base_model: str = DEFAULTS["base_model"],
    merged_output: str = DEFAULTS["merged_output"],
    max_seq_length: int = DEFAULTS["max_seq_length"],
) -> str:
    """
    Merge LoRA adapter weights into the base model.

    Returns the path to the merged model directory.
    """
    print(f"[EXPORT] Merging LoRA from {model_dir} into {base_model}...")

    adapter_path = Path(model_dir)
    if not adapter_path.exists() or not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"LoRA adapter not found at {model_dir}\n"
            f"Run fine-tuning first: python -m training.finetune"
        )

    try:
        from unsloth import FastLanguageModel
    except ImportError:
        print("[EXPORT] ERROR: unsloth not installed. pip install unsloth")
        sys.exit(1)

    # Load base + LoRA
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=False,  # full precision for merging
    )

    from peft import PeftModel
    model = PeftModel.from_pretrained(model, model_dir)
    model = model.merge_and_unload()

    # Save merged model
    out = Path(merged_output)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out))

    print(f"[EXPORT] Merged model saved to {merged_output}")
    return str(out)


def convert_to_gguf(
    model_dir: str,
    gguf_output: str = DEFAULTS["gguf_output"],
    quantize: str = DEFAULTS["quantize"],
) -> str:
    """
    Convert a merged model to GGUF format.

    Tries unsloth's built-in GGUF export first, then falls back to
    llama.cpp's convert script.

    Returns the path to the GGUF file.
    """
    print(f"[EXPORT] Converting to GGUF (quantization: {quantize})...")
    out_dir = Path(gguf_output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try unsloth's built-in GGUF export
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_dir,
            max_seq_length=DEFAULTS["max_seq_length"],
            dtype=None,
            load_in_4bit=False,
        )
        gguf_path = str(out_dir / f"rin-{quantize}.gguf")
        model.save_pretrained_gguf(
            str(out_dir),
            tokenizer,
            quantization_method=quantize,
        )
        # Find the generated GGUF file
        for f in out_dir.glob("*.gguf"):
            gguf_path = str(f)
            break
        print(f"[EXPORT] GGUF saved via unsloth: {gguf_path}")
        return gguf_path
    except Exception as e:
        print(f"[EXPORT] Unsloth GGUF export failed ({e}), trying llama.cpp...")

    # Fallback: llama.cpp convert
    convert_script = shutil.which("convert_hf_to_gguf.py")
    if not convert_script:
        # Try common locations
        for candidate in [
            "llama.cpp/convert_hf_to_gguf.py",
            os.path.expanduser("~/llama.cpp/convert_hf_to_gguf.py"),
        ]:
            if Path(candidate).exists():
                convert_script = candidate
                break

    if not convert_script:
        raise RuntimeError(
            "Could not find llama.cpp convert script.\n"
            "Install llama.cpp: git clone https://github.com/ggerganov/llama.cpp\n"
            "Then run: python llama.cpp/convert_hf_to_gguf.py"
        )

    gguf_path = str(out_dir / f"rin-f16.gguf")
    subprocess.run(
        [sys.executable, convert_script, model_dir, "--outfile", gguf_path, "--outtype", "f16"],
        check=True,
    )

    # Quantize if not f16
    if quantize != "f16":
        quantize_bin = shutil.which("llama-quantize") or shutil.which("quantize")
        if not quantize_bin:
            for candidate in ["llama.cpp/llama-quantize", "llama.cpp/quantize"]:
                if Path(candidate).exists():
                    quantize_bin = candidate
                    break

        if quantize_bin:
            quant_path = str(out_dir / f"rin-{quantize}.gguf")
            subprocess.run(
                [quantize_bin, gguf_path, quant_path, quantize],
                check=True,
            )
            gguf_path = quant_path
            print(f"[EXPORT] Quantized to {quantize}: {gguf_path}")
        else:
            print(f"[EXPORT] WARNING: llama-quantize not found, using f16 GGUF")

    return gguf_path


def register_with_ollama(
    gguf_path: str,
    ollama_name: str = DEFAULTS["ollama_name"],
    num_ctx: int = DEFAULTS["max_seq_length"],
) -> bool:
    """
    Create an Ollama Modelfile and register the model.

    After this, the model is available via:
        ollama run rin-custom
    """
    print(f"[EXPORT] Registering with Ollama as '{ollama_name}'...")

    gguf_abs = str(Path(gguf_path).resolve())
    modelfile_content = _MODELFILE_TEMPLATE.format(
        gguf_path=gguf_abs,
        num_ctx=num_ctx,
    )

    # Write Modelfile to temp location
    modelfile_path = Path(gguf_path).parent / "Modelfile"
    with modelfile_path.open("w", encoding="utf-8") as f:
        f.write(modelfile_content)

    print(f"[EXPORT] Modelfile written to {modelfile_path}")

    # Register with Ollama
    try:
        result = subprocess.run(
            ["ollama", "create", ollama_name, "-f", str(modelfile_path)],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode == 0:
            print(f"[EXPORT] Successfully registered model '{ollama_name}' with Ollama!")
            print(f"[EXPORT] Test with: ollama run {ollama_name}")
            return True
        else:
            print(f"[EXPORT] Ollama create failed: {result.stderr}")
            return False
    except FileNotFoundError:
        print("[EXPORT] 'ollama' not found on PATH. Register manually:")
        print(f"    ollama create {ollama_name} -f {modelfile_path}")
        return False
    except subprocess.TimeoutExpired:
        print("[EXPORT] Ollama create timed out (model may be very large)")
        return False


def update_config(ollama_name: str = DEFAULTS["ollama_name"]) -> None:
    """Print instructions for updating Rin's config to use the new model."""
    print()
    print("=" * 60)
    print("  To use your fine-tuned model with Rin:")
    print()
    print(f"  Set in your .env file:")
    print(f"    RIN_LOCAL_LLM={ollama_name}")
    print()
    print("  Or update config.py:")
    print(f'    LOCAL_MODEL_NAME = "{ollama_name}"')
    print("=" * 60)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
def full_export(
    model_dir: str = DEFAULTS["model_dir"],
    base_model: str = DEFAULTS["base_model"],
    quantize: str = DEFAULTS["quantize"],
    ollama_name: str = DEFAULTS["ollama_name"],
    skip_merge: bool = False,
    skip_register: bool = False,
):
    """Run the full export pipeline: merge → GGUF → Ollama."""

    if not skip_merge:
        merged_dir = merge_lora(
            model_dir=model_dir,
            base_model=base_model,
        )
    else:
        merged_dir = model_dir
        print(f"[EXPORT] Skipping merge, using model at {model_dir}")

    gguf_path = convert_to_gguf(
        model_dir=merged_dir,
        quantize=quantize,
    )

    if not skip_register:
        register_with_ollama(gguf_path, ollama_name=ollama_name)

    update_config(ollama_name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Export fine-tuned Rin model to Ollama")
    parser.add_argument("--model-dir", default=DEFAULTS["model_dir"],
                        help="Path to LoRA adapter or merged model directory")
    parser.add_argument("--base-model", default=DEFAULTS["base_model"])
    parser.add_argument("--quantize", default=DEFAULTS["quantize"],
                        choices=["f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q4_0", "q3_k_m"],
                        help="GGUF quantization type")
    parser.add_argument("--name", default=DEFAULTS["ollama_name"],
                        help="Name for the Ollama model")
    parser.add_argument("--skip-merge", action="store_true",
                        help="Skip LoRA merge (model-dir is already merged)")
    parser.add_argument("--skip-register", action="store_true",
                        help="Skip Ollama registration (just create GGUF)")
    parser.add_argument("--merge-only", action="store_true",
                        help="Only merge LoRA, don't convert or register")
    parser.add_argument("--gguf-only", action="store_true",
                        help="Only convert to GGUF from merged model")
    parser.add_argument("--register-only", default=None,
                        help="Only register an existing GGUF file with Ollama")
    args = parser.parse_args()

    if args.register_only:
        register_with_ollama(args.register_only, ollama_name=args.name)
        update_config(args.name)
        return

    if args.merge_only:
        merge_lora(model_dir=args.model_dir, base_model=args.base_model)
        return

    if args.gguf_only:
        gguf_path = convert_to_gguf(model_dir=args.model_dir, quantize=args.quantize)
        register_with_ollama(gguf_path, ollama_name=args.name)
        update_config(args.name)
        return

    full_export(
        model_dir=args.model_dir,
        base_model=args.base_model,
        quantize=args.quantize,
        ollama_name=args.name,
        skip_merge=args.skip_merge,
        skip_register=args.skip_register,
    )


if __name__ == "__main__":
    main()
