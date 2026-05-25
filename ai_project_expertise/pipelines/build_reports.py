"""Пайплайн построения отчетных графиков supervised-экспериментов."""

from __future__ import annotations

from ai_project_expertise.config import ensure_runtime_dirs
from ai_project_expertise.ml.grant_reports import build_grant_report_figures


def main() -> None:
    """Строит графики для третьей главы.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция сохраняет PNG-файлы.
    """

    ensure_runtime_dirs()
    build_grant_report_figures()
    print("Графики и stress-test синтетических заявок построены.")


if __name__ == "__main__":
    main()
