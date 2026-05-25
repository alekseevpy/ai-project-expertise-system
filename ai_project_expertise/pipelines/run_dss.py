"""Пайплайн DSS-скоринга, ранжирования и группировки проектов.

Команда использует прогнозы выбранной supervised-модели и формирует итоговые
DSS-баллы, группы решений и рейтинг заявок.
"""

from __future__ import annotations

from ai_project_expertise.pipelines.run_grant_dss import (
    main as run_grant_dss_main,
)


def main() -> None:
    """Запускает актуальный DSS-пайплайн supervised-контура.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция формирует CSV-артефакты.
    """

    run_grant_dss_main()


if __name__ == "__main__":
    main()
