"""Инструменты обучения и подготовки данных для GenTextAI."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List


try:
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
    )
except ImportError:  # pragma: no cover - optional heavy deps
    load_dataset = None  # type: ignore
    LoraConfig = None  # type: ignore
    get_peft_model = None  # type: ignore
    prepare_model_for_kbit_training = None  # type: ignore
    AutoModelForCausalLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    TrainingArguments = None  # type: ignore
    Trainer = None  # type: ignore
    DataCollatorForLanguageModeling = None  # type: ignore


if TYPE_CHECKING:  # pragma: no cover - typing only
    from datasets import Dataset  # noqa: F401
else:  # pragma: no cover - runtime fallback
    Dataset = Any


PLAIN_PROMPT_KEYS = ("q:", "prompt:", "user:", "вопрос:", "сообщение:")
PLAIN_RESPONSE_KEYS = ("a:", "answer:", "assistant:", "ответ:", "бот:")
SUPPORTED_RAW_SUFFIXES = {".jsonl", ".json", ".txt", ".md"}
DEFAULT_PROMPT_TEMPLATE = "<s>[INST] {prompt} [/INST] {response}</s>"


@dataclass
class LoRATrainingConfig:
    base_model: str
    dataset_path: Path
    output_dir: Path
    tokenizer_name: str | None = None
    prompt_template: str = DEFAULT_PROMPT_TEMPLATE
    response_key: str = "response"
    prompt_key: str = "prompt"
    micro_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: float = 3.0
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    max_seq_length: int = 2048
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] | None = None
    load_in_8bit: bool = False
    load_in_4bit: bool = False
    bf16: bool = False
    fp16: bool = True
    logging_steps: int = 25
    save_steps: int = 200
    eval_steps: int | None = None
    save_total_limit: int = 3
    seed: int = 42


def _validate_dependencies() -> None:
    if not all(
        dep is not None
        for dep in (
            load_dataset,
            LoraConfig,
            get_peft_model,
            prepare_model_for_kbit_training,
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
    ):
        raise RuntimeError(
            "Требуются пакеты transformers, datasets, peft, accelerate. Установи зависимости из pyproject.toml."
        )


def _load_training_config(path: Path) -> LoRATrainingConfig:
    with path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    return LoRATrainingConfig(
        base_model=raw["base_model"],
        dataset_path=Path(raw["dataset_path"]),
        output_dir=Path(raw["output_dir"]),
        tokenizer_name=raw.get("tokenizer_name"),
        prompt_template=raw.get("prompt_template", DEFAULT_PROMPT_TEMPLATE),
        response_key=raw.get("response_key", "response"),
        prompt_key=raw.get("prompt_key", "prompt"),
        micro_batch_size=raw.get("micro_batch_size", 4),
        gradient_accumulation_steps=raw.get("gradient_accumulation_steps", 4),
        num_epochs=raw.get("num_epochs", 3.0),
        learning_rate=raw.get("learning_rate", 2e-4),
        warmup_steps=raw.get("warmup_steps", 100),
        max_seq_length=raw.get("max_seq_length", 2048),
        lora_r=raw.get("lora_r", 16),
        lora_alpha=raw.get("lora_alpha", 32),
        lora_dropout=raw.get("lora_dropout", 0.05),
        target_modules=raw.get("target_modules"),
        load_in_8bit=raw.get("load_in_8bit", False),
        load_in_4bit=raw.get("load_in_4bit", False),
        bf16=raw.get("bf16", False),
        fp16=raw.get("fp16", True),
        logging_steps=raw.get("logging_steps", 25),
        save_steps=raw.get("save_steps", 200),
        eval_steps=raw.get("eval_steps"),
        save_total_limit=raw.get("save_total_limit", 3),
        seed=raw.get("seed", 42),
    )


def _format_sample(sample: Dict[str, Any], cfg: LoRATrainingConfig) -> str:
    prompt = sample.get(cfg.prompt_key)
    response = sample.get(cfg.response_key)
    if prompt is None or response is None:
        raise ValueError("Объект датасета не содержит необходимых ключей prompt/response")
    return cfg.prompt_template.format(prompt=prompt, response=response)


def _tokenize_dataset(dataset: Dataset, tokenizer, cfg: LoRATrainingConfig) -> Dataset:
    def _tokenize(example: Dict[str, Any]) -> Dict[str, Any]:
        formatted = _format_sample(example, cfg)
        tokens = tokenizer(
            formatted,
            truncation=True,
            max_length=cfg.max_seq_length,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    return dataset.map(_tokenize, remove_columns=dataset.column_names)


@dataclass
class DialogueSample:
    prompt: str
    response: str
    source: str | None = None
    quality: float | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class PreparedDatasetStats:
    total_raw: int
    written: int
    dropped_duplicates: int
    dropped_low_quality: int
    sources: dict[str, int]


@dataclass
class PrepareDatasetConfig:
    min_quality: float = 0.0
    deduplicate: bool = True
    shuffle: bool = True
    seed: int | None = 42
    limit: int | None = None


def _iter_source_files(paths: Iterable[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            for file_path in sorted(path.rglob("*")):
                if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_RAW_SUFFIXES:
                    yield file_path
        elif path.suffix.lower() in SUPPORTED_RAW_SUFFIXES:
            yield path


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _parse_json_object(obj: Any, source: Path) -> Iterator[DialogueSample]:
    if isinstance(obj, dict):
        if "prompt" in obj and "response" in obj:
            metadata = {k: v for k, v in obj.items() if k not in {"prompt", "response", "source", "quality"}}
            yield DialogueSample(
                prompt=_clean_text(str(obj["prompt"])),
                response=_clean_text(str(obj["response"])),
                source=str(obj.get("source", source.name)),
                quality=float(obj["quality"]) if "quality" in obj and obj["quality"] is not None else None,
                metadata=metadata or None,
            )
        elif "data" in obj and isinstance(obj["data"], list):
            for item in obj["data"]:
                yield from _parse_json_object(item, source)
    elif isinstance(obj, list):
        for item in obj:
            yield from _parse_json_object(item, source)


def _parse_json_file(path: Path) -> Iterator[DialogueSample]:
    with path.open("r", encoding="utf-8") as fh:
        content = json.load(fh)
    yield from _parse_json_object(content, path)


def _parse_jsonl_file(path: Path) -> Iterator[DialogueSample]:
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield from _parse_json_object(obj, path)


def _parse_plain_file(path: Path) -> Iterator[DialogueSample]:
    with path.open("r", encoding="utf-8") as fh:
        lines = fh.readlines()

    current_prompt: str | None = None
    buffer: List[str] = []

    def flush_pair() -> Iterator[DialogueSample]:
        nonlocal current_prompt, buffer
        if current_prompt and buffer:
            response = _clean_text(" ".join(buffer))
            prompt = _clean_text(current_prompt)
            if prompt and response:
                yield DialogueSample(prompt=prompt, response=response, source=str(path))
        current_prompt = None
        buffer = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            yield from flush_pair()
            continue

        lower_line = line.lower()
        if any(lower_line.startswith(prefix) for prefix in PLAIN_PROMPT_KEYS):
            yield from flush_pair()
            current_prompt = line.split(":", 1)[1].strip() if ":" in line else line
        elif any(lower_line.startswith(prefix) for prefix in PLAIN_RESPONSE_KEYS):
            value = line.split(":", 1)[1].strip() if ":" in line else line
            buffer.append(value)
        elif lower_line.startswith("---"):
            yield from flush_pair()
        else:
            buffer.append(line)

    yield from flush_pair()


def _load_samples_from_path(path: Path) -> Iterator[DialogueSample]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from _parse_jsonl_file(path)
    elif suffix == ".json":
        yield from _parse_json_file(path)
    else:
        yield from _parse_plain_file(path)


def prepare_dataset(
    source_paths: Iterable[Path],
    target_path: Path,
    config: PrepareDatasetConfig | None = None,
) -> PreparedDatasetStats:
    """Подготавливает единый датасет и сохраняет в JSONL."""

    cfg = config or PrepareDatasetConfig()
    collected: list[DialogueSample] = []
    sources_counter: dict[str, int] = {}

    for file_path in _iter_source_files(source_paths):
        for sample in _load_samples_from_path(file_path):
            sources_counter[sample.source or file_path.name] = sources_counter.get(
                sample.source or file_path.name, 0
            ) + 1
            collected.append(sample)

    total_raw = len(collected)

    filtered: list[DialogueSample] = []
    dropped_low_quality = 0
    for sample in collected:
        if sample.quality is not None and sample.quality < cfg.min_quality:
            dropped_low_quality += 1
            continue
        if not sample.prompt or not sample.response:
            continue
        filtered.append(sample)

    if cfg.deduplicate:
        seen: set[tuple[str, str]] = set()
        deduped: list[DialogueSample] = []
        dropped_duplicates = 0
        for sample in filtered:
            key = (sample.prompt, sample.response)
            if key in seen:
                dropped_duplicates += 1
                continue
            seen.add(key)
            deduped.append(sample)
        filtered = deduped
    else:
        dropped_duplicates = 0

    if cfg.shuffle:
        rng = random.Random(cfg.seed)
        rng.shuffle(filtered)

    if cfg.limit is not None:
        filtered = filtered[: cfg.limit]

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("w", encoding="utf-8") as fh:
        for sample in filtered:
            record: Dict[str, Any] = {
                "prompt": sample.prompt,
                "response": sample.response,
            }
            if sample.source:
                record["source"] = sample.source
            if sample.quality is not None:
                record["quality"] = sample.quality
            if sample.metadata:
                record["meta"] = sample.metadata
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return PreparedDatasetStats(
        total_raw=total_raw,
        written=len(filtered),
        dropped_duplicates=dropped_duplicates,
        dropped_low_quality=dropped_low_quality,
        sources=sources_counter,
    )


def fine_tune_model(config_path: Path) -> None:
    """Запускает LoRA fine-tuning согласно конфигурации."""

    _validate_dependencies()
    cfg = _load_training_config(config_path)

    if load_dataset is None:
        raise RuntimeError("Не удалось загрузить модуль datasets")

    tokenizer_name = cfg.tokenizer_name or cfg.base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    device_map = "auto"
    model_kwargs: Dict[str, Any] = {
        "device_map": device_map,
    }
    if cfg.load_in_4bit:
        model_kwargs["load_in_4bit"] = True
    if cfg.load_in_8bit:
        model_kwargs["load_in_8bit"] = True

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **model_kwargs)
    model.resize_token_embeddings(len(tokenizer))

    if cfg.load_in_4bit or cfg.load_in_8bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)

    dataset = load_dataset("json", data_files={"train": str(cfg.dataset_path)})
    train_dataset = dataset["train"]
    tokenized_dataset = _tokenize_dataset(train_dataset, tokenizer, cfg)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.micro_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        weight_decay=0.0,
        logging_steps=cfg.logging_steps,
        evaluation_strategy="steps" if cfg.eval_steps else "no",
        eval_steps=cfg.eval_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        bf16=cfg.bf16,
        fp16=cfg.fp16,
        seed=cfg.seed,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_state()
    trainer.save_model()

