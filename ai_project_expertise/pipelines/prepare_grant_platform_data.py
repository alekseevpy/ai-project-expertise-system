"""Пайплайн подготовки данных грантовой платформы.

Команда формирует supervised-датасет из таблиц ``applications``,
``expert_reviews`` и ``review_scores``.
"""

from __future__ import annotations

from ai_project_expertise.config import ensure_runtime_dirs
from ai_project_expertise.ml.data_grant_platform import (
    build_grant_platform_datasets,
    save_grant_platform_datasets,
)


def main() -> None:
    """Запускает подготовку данных.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция сохраняет CSV-артефакты.
    """

    ensure_runtime_dirs()
    datasets = build_grant_platform_datasets()
    save_grant_platform_datasets(datasets)
    print("Подготовлены данные грантовой платформы.")
    print(datasets.dataset_summary.to_string(index=False))
    print(datasets.split_summary.to_string(index=False))


if __name__ == "__main__":
    main()
