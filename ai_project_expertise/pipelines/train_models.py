"""Пайплайн обучения supervised-моделей на экспертных оценках."""

from __future__ import annotations

import argparse
import pandas as pd

from ai_project_expertise.config import PATHS, ensure_runtime_dirs
from ai_project_expertise.ml.supervised_models import build_all_model_outputs


def build_argument_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов CLI для обучения моделей.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        argparse.ArgumentParser: Настроенный парсер.
    """

    parser = argparse.ArgumentParser(
        description="Обучение supervised-моделей цифровой экспертизы."
    )
    parser.add_argument(
        "--strict-embeddings",
        action="store_true",
        help=(
            "Требовать обязательную доступность MiniLM и RuBERT-tiny2. "
            "Если embeddings нельзя загрузить или посчитать, пайплайн "
            "завершится ошибкой."
        ),
    )
    return parser


def main() -> None:
    """Обучает модели и сохраняет метрики.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция сохраняет таблицы и модель.
    """

    arguments = build_argument_parser().parse_args()
    ensure_runtime_dirs()
    processed_dir = PATHS.data.processed_grant_platform
    dataset = pd.read_csv(
        processed_dir / "applications_with_expert_scores.csv"
    )
    criteria_mapping = pd.read_csv(processed_dir / "criteria_mapping.csv")
    outputs = build_all_model_outputs(
        dataset,
        criteria_mapping,
        strict_embeddings=arguments.strict_embeddings,
    )
    print("Модели обучены.")
    print("Выбранная модель:", outputs["selected_model_name"])
    print(outputs["validation_comparison"].to_string(index=False))
    print(outputs["test_comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
