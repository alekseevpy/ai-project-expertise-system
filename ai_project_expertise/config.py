"""Централизованная конфигурация путей проекта.

Модуль используется пайплайнами, backend API и frontend-интерфейсом, чтобы все
части прототипа обращались к одним и тем же каталогам и исходным файлам.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class DataPaths:
    """Хранит пути к каталогам и файлам с данными.

    Args:
        raw: Каталог исходных данных.
        forms: Каталог с выгрузками анкет.
        synthetic: Каталог с синтетическими заявками.
        reference: Каталог со справочными файлами.
        processed: Каталог обработанных данных.
        real_applications: Основной файл с реальными заявками.
        extended_applications: Дополнительный файл с расширенной формой.
        initial_export: Первичная CSV-выгрузка формы.
        criteria_scale: Файл со шкалой критериального оценивания.

    Returns:
        DataPaths: Экземпляр dataclass с путями к данным проекта.
    """

    raw: Path = PROJECT_ROOT / "data" / "raw"
    forms: Path = PROJECT_ROOT / "data" / "raw" / "forms"
    synthetic: Path = PROJECT_ROOT / "data" / "raw" / "synthetic"
    reference: Path = PROJECT_ROOT / "data" / "raw" / "reference"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    grant_platform: Path = PROJECT_ROOT / "data" / "raw" / "grant_platform"
    synthetic_platform: Path = PROJECT_ROOT / "data" / "raw" / "synthetic"
    processed_grant_platform: Path = (
        PROJECT_ROOT / "data" / "processed" / "grant_platform"
    )

    real_applications: Path = (
        forms / "applications_real_stage_1_2_2026_04_05.xlsx"
    )
    extended_applications: Path = forms / "applications_dss_nlp_extended.xlsx"
    initial_export: Path = forms / "applications_form_export_2026_03_09.csv"
    criteria_scale: Path = reference / "applicant_form_criteria_scale.xlsx"
    grant_applications: Path = grant_platform / "applications.xlsx"
    grant_expert_reviews: Path = grant_platform / "expert_reviews.xlsx"
    grant_review_scores: Path = grant_platform / "review_scores.xlsx"


@dataclass(frozen=True)
class ProjectPaths:
    """Хранит основные пути программного проекта.

    Args:
        root: Корневой каталог проекта.
        data: Пути к данным проекта.
        models: Каталог сохраненных моделей.
        reports: Каталог отчетных артефактов.
        figures: Каталог графиков и визуализаций.

    Returns:
        ProjectPaths: Экземпляр dataclass с основными путями проекта.
    """

    root: Path = PROJECT_ROOT
    data: DataPaths = DataPaths()
    models: Path = PROJECT_ROOT / "models"
    reports: Path = PROJECT_ROOT / "reports"
    figures: Path = PROJECT_ROOT / "reports" / "figures"


PATHS = ProjectPaths()


def ensure_runtime_dirs() -> None:
    """Создает каталоги для артефактов локального запуска.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция создает каталоги на диске и не возвращает значение.
    """

    for path in (
        PATHS.data.processed,
        PATHS.data.processed_grant_platform,
        PATHS.models,
        PATHS.reports,
        PATHS.figures,
    ):
        path.mkdir(parents=True, exist_ok=True)
