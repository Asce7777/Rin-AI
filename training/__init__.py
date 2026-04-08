# training/ — Rin learning & training pipeline
#
# Modules:
#   data_collector  — Enhanced session logger for training data
#   feedback        — User feedback collection (Discord commands + reactions)
#   transcript_importer — Neuro-sama transcript parser/importer
#   exporter        — Convert data to ChatML / ShareGPT / DPO formats
#   style_db        — Curated style examples database (ChromaDB)
#   finetune        — QLoRA fine-tuning script (unsloth)
#   dpo_train       — DPO preference alignment training
#   export_ollama   — Merge LoRA + convert GGUF + register with Ollama
#   evaluate        — Model comparison and evaluation tools
#   prompt_ab       — Prompt A/B testing framework
