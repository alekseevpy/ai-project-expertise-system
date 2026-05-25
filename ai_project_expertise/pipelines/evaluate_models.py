"""Пайплайн вывода сохраненных метрик supervised-моделей."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.config import PATHS


def main() -> None:
    """Печатает ключевые таблицы качества моделей.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция выводит таблицы в консоль.
    """

    processed_dir = PATHS.data.processed_grant_platform
    validation = pd.read_csv(processed_dir / "model_comparison_validation.csv")
    test = pd.read_csv(processed_dir / "model_comparison_test.csv")
    ranking = pd.read_csv(processed_dir / "ranking_metrics_test.csv")
    print("Validation:")
    print(validation.to_string(index=False))
    print("\nTest:")
    print(test.to_string(index=False))
    print("\nRanking:")
    print(ranking.to_string(index=False))


if __name__ == "__main__":
    main()
