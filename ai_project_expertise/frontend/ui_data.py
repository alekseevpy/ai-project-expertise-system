"""Подготовка данных для пользовательского интерфейса supervised-прототипа.

Модуль загружает DSS-артефакты новой грантовой платформы, фильтрует рейтинг
и готовит данные карточки заявки для FastAPI backend.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from ai_project_expertise.config import PATHS

PROCESSED_DIR = PATHS.data.processed_grant_platform
RANKING_FILENAME = "dss_ranking.csv"
CRITERIA_SCORES_FILENAME = "dss_criteria_scores.csv"
SUMMARY_FILENAME = "dss_group_summary.csv"
SYNTHETIC_RANKING_FILENAME = "synthetic_stress_ranking.csv"
SYNTHETIC_CRITERIA_SCORES_FILENAME = "synthetic_stress_criteria_scores.csv"


GROUP_DISPLAY_COLUMNS = {
    "score_technical": "Научно-технический блок",
    "score_implementation": "План реализации",
    "score_team_resources": "Команда и ресурсы",
    "score_market_commerce": "Рынок и коммерция",
    "score_finance": "Финансовый блок",
    "score_risks": "Риски",
}


DECISION_ORDER = [
    "Высокий приоритет",
    "Средний приоритет",
    "Требует доработки",
    "Низкий приоритет",
]


DATASET_VIEW_DEFINITIONS = [
    {
        "key": "all",
        "label": "Весь корпус",
        "description": "Все реальные заявки, для которых построен DSS-рейтинг.",
    },
    {
        "key": "train",
        "label": "Train",
        "description": "Заявки, использованные для обучения supervised-моделей.",
    },
    {
        "key": "validation",
        "label": "Validation",
        "description": "Заявки, использованные для выбора основной модели.",
    },
    {
        "key": "test",
        "label": "Test",
        "description": "Отложенная тестовая выборка для финальной проверки качества.",
    },
    {
        "key": "synthetic_stress",
        "label": "Synthetic stress",
        "description": "Синтетические заявки используются только для технической проверки пайплайна.",
    },
]


RANKING_DISPLAY_COLUMNS = [
    "application_id",
    "rank_overall",
    "project_title",
    "source_type",
    "split",
    "total_score",
    "model_score",
    "final_dss_score",
    "decision_group",
    "limiting_block",
    "recommended_action",
]


@dataclass(frozen=True)
class UiDatasets:
    """Хранит датасеты, необходимые пользовательскому интерфейсу.

    Args:
        ranking: Ранжированная таблица заявок.
        criteria_scores: Критериальные оценки выбранной модели.
        summary: Сводная таблица DSS.
        dataset_views: Описание доступных вкладок интерфейса.

    Returns:
        UiDatasets: Экземпляр dataclass с таблицами интерфейса.
    """

    ranking: pd.DataFrame
    criteria_scores: pd.DataFrame
    summary: pd.DataFrame
    dataset_views: pd.DataFrame


def require_ui_file(path: Path) -> None:
    """Проверяет наличие файла интерфейса.

    Args:
        path: Проверяемый путь.

    Returns:
        None: Функция выполняет проверку.

    Raises:
        FileNotFoundError: Если файл отсутствует.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Не найден файл интерфейса: {path}. "
            "Сначала выполните prepare_grant_platform_data, train_models и run_dss."
        )


def filter_by_dataset_view(
    ranking: pd.DataFrame, dataset_view: str
) -> pd.DataFrame:
    """Фильтрует рейтинг по режиму данных.

    Args:
        ranking: Таблица DSS-рейтинга.
        dataset_view: Ключ режима.

    Returns:
        pd.DataFrame: Отфильтрованный рейтинг.
    """

    if dataset_view == "all":
        return ranking[ranking["source_type"] != "synthetic_stress"].copy()
    if dataset_view in {"train", "validation", "test"}:
        return ranking[ranking["split"] == dataset_view].copy()
    if dataset_view == "synthetic_stress":
        return ranking[ranking["source_type"] == "synthetic_stress"].copy()
    raise ValueError(f"Неизвестный режим данных интерфейса: {dataset_view}")


def build_dataset_views(ranking: pd.DataFrame) -> pd.DataFrame:
    """Строит справочник вкладок интерфейса.

    Args:
        ranking: Таблица DSS-рейтинга.

    Returns:
        pd.DataFrame: Описание вкладок.
    """

    records = []
    for order, definition in enumerate(DATASET_VIEW_DEFINITIONS):
        subset = filter_by_dataset_view(ranking, definition["key"])
        records.append(
            {
                "view_order": order,
                "key": definition["key"],
                "label": definition["label"],
                "description": definition["description"],
                "applications_count": int(len(subset)),
            }
        )
    return pd.DataFrame.from_records(records)


def load_ui_datasets(processed_dir: Path = PROCESSED_DIR) -> UiDatasets:
    """Загружает DSS-артефакты для интерфейса.

    Args:
        processed_dir: Каталог ``data/processed/grant_platform``.

    Returns:
        UiDatasets: Набор таблиц интерфейса.
    """

    ranking_path = processed_dir / RANKING_FILENAME
    criteria_path = processed_dir / CRITERIA_SCORES_FILENAME
    summary_path = processed_dir / SUMMARY_FILENAME
    for path in (ranking_path, criteria_path, summary_path):
        require_ui_file(path)

    ranking = pd.read_csv(ranking_path)
    criteria_scores = pd.read_csv(criteria_path)
    summary = pd.read_csv(summary_path)
    synthetic_ranking_path = processed_dir / SYNTHETIC_RANKING_FILENAME
    synthetic_criteria_path = (
        processed_dir / SYNTHETIC_CRITERIA_SCORES_FILENAME
    )
    if synthetic_ranking_path.exists() and synthetic_criteria_path.exists():
        ranking = pd.concat(
            [ranking, pd.read_csv(synthetic_ranking_path)], ignore_index=True
        )
        criteria_scores = pd.concat(
            [criteria_scores, pd.read_csv(synthetic_criteria_path)],
            ignore_index=True,
        )
    ranking["split_label"] = (
        ranking["split"]
        .map(
            {
                "train": "Train",
                "validation": "Validation",
                "test": "Test",
                "synthetic_stress": "Synthetic stress",
            }
        )
        .fillna(ranking["split"])
    )
    dataset_views = build_dataset_views(ranking)
    return UiDatasets(
        ranking=ranking,
        criteria_scores=criteria_scores,
        summary=summary,
        dataset_views=dataset_views,
    )


def normalize_search_query(value: str) -> str:
    """Нормализует поисковую строку.

    Args:
        value: Исходная строка.

    Returns:
        str: Нормализованный запрос.
    """

    normalized = value.lower().replace("ё", "е")
    normalized = re.sub(r"[^0-9a-zа-я]+", " ", normalized)
    return " ".join(normalized.split())


def filter_ranking(
    ranking: pd.DataFrame,
    dataset_view: str = "all",
    source_types: Iterable[str] | None = None,
    decision_groups: Iterable[str] | None = None,
    score_range: tuple[float, float] | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Фильтрует рейтинг для API.

    Args:
        ranking: Полный рейтинг.
        dataset_view: Режим данных.
        source_types: Допустимые типы источников.
        decision_groups: Допустимые группы решения.
        score_range: Диапазон DSS-балла.
        search_query: Поиск по названию.

    Returns:
        pd.DataFrame: Отфильтрованная таблица.
    """

    filtered = filter_by_dataset_view(ranking, dataset_view)
    source_values = list(source_types or [])
    decision_values = list(decision_groups or [])
    if source_values:
        filtered = filtered[filtered["source_type"].isin(source_values)]
    if decision_values:
        filtered = filtered[filtered["decision_group"].isin(decision_values)]
    if score_range is not None:
        lower_bound, upper_bound = score_range
        filtered = filtered[
            filtered["final_dss_score"].between(lower_bound, upper_bound)
        ]

    query = normalize_search_query(search_query)
    if query:
        search_index = (
            filtered["project_title"].fillna("").map(normalize_search_query)
        )
        filtered = filtered[search_index.str.contains(query, regex=False)]
    return filtered.sort_values("rank_overall", kind="stable").reset_index(
        drop=True
    )


def build_decision_distribution(ranking: pd.DataFrame) -> pd.DataFrame:
    """Формирует распределение по группам решения.

    Args:
        ranking: Таблица рейтинга.

    Returns:
        pd.DataFrame: Распределение групп.
    """

    distribution = (
        ranking["decision_group"]
        .value_counts()
        .reindex(DECISION_ORDER, fill_value=0)
        .rename_axis("decision_group")
        .reset_index(name="applications_count")
    )
    return distribution[distribution["applications_count"] > 0]


def build_source_distribution(ranking: pd.DataFrame) -> pd.DataFrame:
    """Формирует распределение по источнику и группе решения.

    Args:
        ranking: Таблица рейтинга.

    Returns:
        pd.DataFrame: Распределение источников.
    """

    return (
        ranking.groupby(["source_type", "decision_group"], dropna=False)
        .size()
        .reset_index(name="applications_count")
    )


def get_application_row(
    ranking: pd.DataFrame, application_id: int
) -> pd.Series:
    """Возвращает строку заявки.

    Args:
        ranking: Таблица рейтинга.
        application_id: Идентификатор заявки.

    Returns:
        pd.Series: Строка заявки.

    Raises:
        ValueError: Если заявка отсутствует.
    """

    rows = ranking[ranking["application_id"] == application_id]
    if rows.empty:
        raise ValueError(
            f"Заявка с идентификатором {application_id} не найдена."
        )
    return rows.iloc[0]


def build_project_options(ranking: pd.DataFrame) -> dict[str, int]:
    """Формирует варианты выбора проекта.

    Args:
        ranking: Таблица рейтинга.

    Returns:
        dict[str, int]: Словарь подпись -> application_id.
    """

    options = {}
    for _, row in ranking.iterrows():
        label = f"#{int(row['rank_overall'])} | {row['project_title']} | {float(row['final_dss_score']):.3f}"
        options[label] = int(row["application_id"])
    return options


def build_group_scores_table(application_row: pd.Series) -> pd.DataFrame:
    """Формирует групповые DSS-баллы заявки.

    Args:
        application_row: Строка заявки.

    Returns:
        pd.DataFrame: Таблица групп.
    """

    records = []
    for column, group_name in GROUP_DISPLAY_COLUMNS.items():
        records.append(
            {
                "Группа критериев": group_name,
                "Балл": round(float(application_row[column]), 3),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(
        "Балл", ascending=True
    )


def build_criterion_sort_key(value: object) -> tuple[int, int, int | str]:
    """Создает ключ сортировки критериев.

    Args:
        value: Код критерия.

    Returns:
        tuple[int, float | str]: Ключ сортировки.
    """

    text = str(value)
    if text in {"NPV", "IRR", "PI"}:
        return (1, {"NPV": 1, "IRR": 2, "PI": 3}[text], 0)
    if text.startswith("X"):
        parts = text[1:].split(".")
        main_number = int(parts[0]) if parts[0].isdigit() else 999
        sub_number = (
            int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        )
        return (0, main_number, sub_number)
    return (2, 0, text)


def build_criteria_table(
    criteria_scores: pd.DataFrame, application_id: int
) -> pd.DataFrame:
    """Формирует таблицу критериев для карточки заявки.

    Args:
        criteria_scores: Критериальные оценки выбранной модели.
        application_id: Идентификатор заявки.

    Returns:
        pd.DataFrame: Таблица критериев.
    """

    rows = criteria_scores[
        criteria_scores["application_id"] == application_id
    ].copy()
    rows["criterion_sort_key"] = rows["criterion_code"].map(
        build_criterion_sort_key
    )
    rows = rows.sort_values("criterion_sort_key", kind="stable")
    output = rows[
        [
            "criterion_code",
            "criterion_name",
            "criterion_group",
            "expert_score",
            "model_criterion_score",
            "criterion_abs_error",
        ]
    ].rename(
        columns={
            "criterion_code": "Код",
            "criterion_name": "Критерий",
            "criterion_group": "Группа",
            "expert_score": "Эксперт",
            "model_criterion_score": "Модель",
            "criterion_abs_error": "Ошибка",
        }
    )
    return output.reset_index(drop=True)


def build_metric_cards(ranking: pd.DataFrame) -> dict[str, str]:
    """Формирует карточки сводных метрик.

    Args:
        ranking: Таблица рейтинга.

    Returns:
        dict[str, str]: Метрики для frontend.
    """

    if ranking.empty:
        return {
            "Заявок": "0",
            "Средний DSS": "-",
            "Средний экспертный балл": "-",
            "Высокий приоритет": "0",
        }
    decision_counts = ranking["decision_group"].value_counts()
    expert_mean = pd.to_numeric(ranking["total_score"], errors="coerce").mean()
    return {
        "Заявок": str(int(len(ranking))),
        "Средний DSS": f"{float(ranking['final_dss_score'].mean()):.3f}",
        "Средний экспертный балл": (
            "-" if pd.isna(expert_mean) else f"{float(expert_mean):.3f}"
        ),
        "Высокий приоритет": str(
            int(decision_counts.get("Высокий приоритет", 0))
        ),
    }


def rename_ranking_columns_for_display(ranking: pd.DataFrame) -> pd.DataFrame:
    """Переименовывает колонки рейтинга для frontend-таблицы.

    Args:
        ranking: Таблица рейтинга.

    Returns:
        pd.DataFrame: Таблица для JSON API.
    """

    display = ranking[RANKING_DISPLAY_COLUMNS].copy()
    return display.rename(
        columns={
            "rank_overall": "Ранг",
            "project_title": "Проект",
            "source_type": "Источник",
            "split": "Набор",
            "total_score": "Эксперт",
            "model_score": "Модель",
            "final_dss_score": "DSS-балл",
            "decision_group": "Группа решения",
            "limiting_block": "Ограничивающий блок",
            "recommended_action": "Рекомендация",
        }
    )


def dataframe_to_records(dataframe: pd.DataFrame) -> list[dict[str, object]]:
    """Преобразует DataFrame в JSON-совместимые записи.

    Args:
        dataframe: Исходная таблица.

    Returns:
        list[dict[str, object]]: Список словарей.
    """

    cleaned = dataframe.where(pd.notna(dataframe), None)
    return cleaned.to_dict(orient="records")


def series_to_dict(series: pd.Series) -> dict[str, object]:
    """Преобразует строку pandas в JSON-совместимый словарь.

    Args:
        series: Исходная строка.

    Returns:
        dict[str, object]: Словарь.
    """

    return {
        key: (None if pd.isna(value) else value)
        for key, value in series.to_dict().items()
    }
