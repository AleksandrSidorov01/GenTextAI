"""Скрипт запуска fine-tuning с использованием LoRA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gntx.trainer import fine_tune_model


CONFIG_TEMPLATE = {
    "base_model": "meta-llama/Llama-3-8b-instruct",
    "dataset_path": "data/datasets/sample_train.jsonl",
    "output_dir": "models/gentextai-lora",
    "tokenizer_name": None,
    "prompt_template": "<s>[INST] {prompt} [/INST] {response}</s>",
    "micro_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "num_epochs": 1.0,
    "learning_rate": 0.0002,
    "warmup_steps": 50,
    "max_seq_length": 1024,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "load_in_8bit": False,
    "load_in_4bit": True,
    "bf16": False,
    "fp16": True,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning для GenTextAI")
    parser.add_argument("--config", type=Path, help="Путь к JSON-конфигурации обучения")
    parser.add_argument(
        "--print-template",
        action="store_true",
        help="Вывести пример конфигурации и завершиться",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.print_template:
        print(json.dumps(CONFIG_TEMPLATE, indent=2, ensure_ascii=False))
        return

    if not args.config:
        raise SystemExit("Укажи --config path/to/config.json или --print-template")

    if not args.config.exists():
        raise FileNotFoundError(f"Конфигурация {args.config} не найдена")

    fine_tune_model(args.config)


if __name__ == "__main__":
    main()

