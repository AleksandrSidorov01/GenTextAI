"""Скрипт подготовки датасета для GenTextAI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from gntx.trainer import PrepareDatasetConfig, prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Подготовка датасета GenTextAI")
    parser.add_argument(
        "--source",
        type=Path,
        nargs="+",
        required=True,
        help="Пути к исходным данным (файлы или директории)",
    )
    parser.add_argument("--out", type=Path, required=True, help="Путь для сохранения JSONL датасета")
    parser.add_argument("--min-quality", type=float, default=0.0, help="Минимальное качество выборок")
    parser.add_argument("--no-deduplicate", action="store_true", help="Не удалять дубликаты")
    parser.add_argument("--no-shuffle", action="store_true", help="Не перемешивать итоговый датасет")
    parser.add_argument("--seed", type=int, default=42, help="Seed для перемешивания")
    parser.add_argument("--limit", type=int, help="Максимальное число выборок в результате")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PrepareDatasetConfig(
        min_quality=args.min_quality,
        deduplicate=not args.no_deduplicate,
        shuffle=not args.no_shuffle,
        seed=args.seed if not args.no_shuffle else None,
        limit=args.limit,
    )

    stats = prepare_dataset(args.source, args.out, config)

    print("Подготовка завершена")
    print(f"Всего найдено выборок: {stats.total_raw}")
    print(f"Сохранено: {stats.written}")
    print(f"Отброшено по качеству: {stats.dropped_low_quality}")
    print(f"Удалено дубликатов: {stats.dropped_duplicates}")
    print("Источники:")
    for name, count in sorted(stats.sources.items(), key=lambda item: item[0]):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()

