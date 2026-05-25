"""Пайплайн формирования разбиения train/validation/test."""

from __future__ import annotations

from ai_project_expertise.pipelines.prepare_grant_platform_data import (
    main as prepare_data_main,
)


def main() -> None:
    """Пересобирает датасет и фиксирует разбиение train/validation/test.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция сохраняет таблицы в ``data/processed/grant_platform``.
    """

    prepare_data_main()


if __name__ == "__main__":
    main()
