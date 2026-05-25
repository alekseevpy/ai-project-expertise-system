"""Подготовка датасета грантовой платформы с экспертными оценками.

Модуль загружает таблицы ``applications``, ``expert_reviews`` и
``review_scores``, связывает их по ключам, формирует текстовое представление,
признаки, экспертные целевые оценки и разбиение train/validation/test.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ai_project_expertise.config import PATHS
from ai_project_expertise.ml.features import (
    normalize_key,
    normalize_text,
)

APPLICATION_COLUMN_MAP = {
    "id": "application_id",
    "project_name": "project_title",
    "region_significance": "regional_significance",
    "uniqueness_concept": "uniqueness",
    "patents_description": "intellectual_property",
    "implementation_plan": "implementation_methods",
    "readiness_level": "current_readiness",
    "forecast_price": "price_segment",
    "audience_satisfaction": "customer_satisfaction",
    "promotion_prospects": "promotion_perspective",
    "npv_value": "npv",
    "pb_value": "payback_months",
    "pi_value": "profitability_index",
    "risk_assessment": "risks",
    "funding_infrastructure": "financing_infrastructure",
    "success_probability": "commercial_success",
}


APPLICATION_TEXT_COLUMNS = [
    "project_title",
    "project_goals",
    "regional_significance",
    "implementation_period",
    "implementation_stages",
    "uniqueness",
    "intellectual_property",
    "implementation_methods",
    "current_readiness",
    "team_qualification",
    "market_potential",
    "price_segment",
    "customer_satisfaction",
    "promotion_perspective",
    "investment_metrics_description",
    "npv",
    "payback_months",
    "profitability_index",
    "competitiveness",
    "risks",
    "resource_ratio",
    "financing_infrastructure",
    "commercial_success",
]


FINANCE_CRITERIA = {
    "NPV": "Финансовый блок",
    "IRR": "Финансовый блок",
    "PI": "Финансовый блок",
}


CRITERION_GROUPS = {
    "X1": "Научно-технический блок",
    "X2": "Научно-технический блок",
    "X6": "План реализации",
    "X7": "План реализации",
    "X8.1": "План реализации",
    "X8.2": "План реализации",
    "X8.3": "План реализации",
    "X9": "План реализации",
    "X10": "План реализации",
    "X11": "Рынок и коммерция",
    "X12": "Рынок и коммерция",
    "X13": "Рынок и коммерция",
    "X14": "Рынок и коммерция",
    "X15": "Команда и ресурсы",
    "X16.1": "Команда и ресурсы",
    "X16.2": "Команда и ресурсы",
    "X16.3": "Команда и ресурсы",
    "X17.1": "Риски",
    "X17.2": "Риски",
    "X17.3": "Риски",
    "X17.4": "Риски",
    "X17.5": "Риски",
    "X18": "Риски",
    "X19": "Риски",
    "X20": "Риски",
}


CRITERION_DISPLAY_NAMES = {
    "X1": "Степень актуальности",
    "X2": "Значимость проекта по этапам реализации",
    "X6": "Наукоемкость разработки",
    "X7": "Защищенность интеллектуальной собственности",
    "X8.1": "Обоснованность предложенных методов реализации",
    "X8.2": "Возможность достижения целей проекта предложенными методами",
    "X8.3": "Обоснованность сроков выполнения работ",
    "X9": "Характеристика научно-технического задела для успешного выполнения проекта",
    "X10": "Компетенции команды разработчиков",
    "X11": "Потенциал рынка сбыта",
    "X12": "Привлекательность ценового сегмента",
    "X13": "Соответствие потребностям потребителей",
    "X14": "Перспективы продвижения и рекламирования",
    "X15": "Оценка инвестиционных показателей проекта",
    "X16.1": "Наличие риска получения неудовлетворительного результата",
    "X16.2": "Наличие конкуренции",
    "X16.3": "Зависимость проекта от уникальных компетенций его участников",
    "X17.1": "Наличие риска дефицита кадров",
    "X17.2": "Степень рыночной неопределенности",
    "X17.3": "Степень влияния внешних факторов",
    "X17.4": "Технологическая неопределенность",
    "X17.5": "Инвестиционный риск",
    "X18": "Наличие собственных ресурсов для реализации проекта",
    "X19": "Потенциал привлечения инвестора",
    "X20": "Вероятность коммерческого успеха",
    "NPV": "Экспертная оценка NPV",
    "IRR": "Экспертная оценка IRR",
    "PI": "Экспертная оценка PI",
}


TARGET_PREFIX = "expert_score_"
RANDOM_STATE = 42


@dataclass(frozen=True)
class GrantPlatformDatasets:
    """Хранит подготовленные таблицы нового контура данных.

    Args:
        applications: Очищенные заявки.
        expert_reviews: Очищенные экспертные заключения.
        review_scores: Оценки по критериям в long-формате.
        criteria_mapping: Справочник критериев.
        review_scores_wide: Экспертные оценки в wide-формате.
        dataset: Главный ML-датасет.
        texts: Текстовое представление заявок.
        features: Признаки заявок.
        dataset_summary: Сводка по данным.
        split_summary: Сводка по train/validation/test.
        feature_cols: Итоговый список структурированных признаков.
        text_columns: Колонки, включенные в ``text_full``.

    Returns:
        GrantPlatformDatasets: Экземпляр dataclass с итоговыми таблицами
            и метаданными пайплайна.
    """

    applications: pd.DataFrame
    expert_reviews: pd.DataFrame
    review_scores: pd.DataFrame
    criteria_mapping: pd.DataFrame
    review_scores_wide: pd.DataFrame
    dataset: pd.DataFrame
    texts: pd.DataFrame
    features: pd.DataFrame
    dataset_summary: pd.DataFrame
    split_summary: pd.DataFrame
    feature_cols: list[str]
    text_columns: list[str]


def read_excel_single_sheet(path: Path) -> pd.DataFrame:
    """Загружает первый лист Excel-файла.

    Args:
        path: Путь к Excel-файлу.

    Returns:
        pd.DataFrame: Загруженная таблица.

    Raises:
        FileNotFoundError: Если файл отсутствует.
    """

    if not path.exists():
        raise FileNotFoundError(f"Не найден файл исходных данных: {path}")
    return pd.read_excel(path)


def find_synthetic_applications_path(synthetic_dir: Path) -> Path | None:
    """Находит файл синтетических заявок в каталоге synthetic.

    Args:
        synthetic_dir: Каталог с синтетическими таблицами.

    Returns:
        Path | None: Путь к файлу заявок или ``None``, если файл не найден.
    """

    preferred_path = synthetic_dir / "applications.xlsx"
    if preferred_path.exists():
        return preferred_path
    candidates = sorted(synthetic_dir.glob("applications*.xlsx"))
    return candidates[0] if candidates else None


def require_columns(
    dataframe: pd.DataFrame, columns: set[str], table_name: str
) -> None:
    """Проверяет наличие обязательных колонок.

    Args:
        dataframe: Проверяемая таблица.
        columns: Набор обязательных колонок.
        table_name: Название таблицы для сообщения об ошибке.

    Returns:
        None: Функция только выполняет проверку.

    Raises:
        ValueError: Если часть колонок отсутствует.
    """

    missing = sorted(columns - set(dataframe.columns))
    if missing:
        raise ValueError(
            f"В таблице {table_name} отсутствуют колонки: {missing}"
        )


def clean_applications(
    raw_applications: pd.DataFrame, source_type: str = "real"
) -> pd.DataFrame:
    """Приводит таблицу заявок к канонической схеме проекта.

    Args:
        raw_applications: Исходная таблица заявок.
        source_type: Тип источника, например ``real`` или ``synthetic``.

    Returns:
        pd.DataFrame: Очищенная таблица заявок.
    """

    require_columns(
        raw_applications,
        {"id", "project_name", "project_goals"},
        "applications",
    )
    applications = raw_applications.rename(
        columns=APPLICATION_COLUMN_MAP
    ).copy()
    applications["raw_id"] = applications["application_id"].astype(str)
    applications["id_app"] = applications["application_id"].astype(int)
    applications["source_role"] = "grant_platform"
    applications["source_type"] = source_type
    applications["project_key"] = applications["project_title"].map(
        normalize_key
    )
    applications["project_name"] = applications["project_title"]
    if "investment_metrics_description" not in applications.columns:
        applications["investment_metrics_description"] = (
            "NPV: "
            + applications["npv"].astype(str)
            + "; PB: "
            + applications["payback_months"].astype(str)
            + "; PI: "
            + applications["profitability_index"].astype(str)
        )

    for column in APPLICATION_TEXT_COLUMNS:
        if column not in applications.columns:
            applications[column] = ""
        applications[column] = applications[column].map(normalize_text)

    keep_columns = [
        "application_id",
        "id_app",
        "raw_id",
        "source_role",
        "source_type",
        "project_key",
        "status",
        "applicant_id",
        "has_patents",
        "created_at",
        "updated_at",
        "project_name",
        *APPLICATION_TEXT_COLUMNS,
    ]
    existing_columns = []
    for column in keep_columns:
        if column in applications.columns and column not in existing_columns:
            existing_columns.append(column)
    return (
        applications[existing_columns]
        .sort_values("application_id")
        .reset_index(drop=True)
    )


def clean_expert_reviews(
    raw_reviews: pd.DataFrame, source_type: str = "real"
) -> pd.DataFrame:
    """Очищает таблицу экспертных заключений.

    Args:
        raw_reviews: Исходная таблица экспертных заключений.
        source_type: Тип источника.

    Returns:
        pd.DataFrame: Очищенная таблица заключений.
    """

    require_columns(
        raw_reviews,
        {"id", "application_id", "total_score", "investment_decision"},
        "expert_reviews",
    )
    reviews = raw_reviews.copy()
    reviews = reviews.rename(columns={"id": "review_id"})
    reviews["source_type"] = source_type
    reviews["total_score"] = pd.to_numeric(
        reviews["total_score"], errors="coerce"
    )
    reviews["investment_decision"] = reviews["investment_decision"].map(
        normalize_text
    )
    reviews["comment"] = reviews.get("comment", "").map(normalize_text)
    return reviews.sort_values("application_id").reset_index(drop=True)


def normalize_criterion_code(value: object) -> str:
    """Формирует стабильный код критерия.

    Args:
        value: Исходное название критерия.

    Returns:
        str: Код критерия без пробелов.
    """

    return normalize_text(value).upper().replace(" ", "_")


def build_criteria_mapping(review_scores: pd.DataFrame) -> pd.DataFrame:
    """Строит справочник критериев из экспертных оценок.

    Args:
        review_scores: Оценки по критериям в long-формате.

    Returns:
        pd.DataFrame: Справочник кодов, названий и групп критериев.
    """

    criterion_codes = sorted(
        {
            normalize_criterion_code(value)
            for value in review_scores["criterion_name"].dropna()
        }
    )

    def sort_key(code: str) -> tuple[int, int, int | str]:
        """Возвращает ключ сортировки для кодов критериев.

        Args:
            code: Нормализованный код критерия.

        Returns:
            tuple[int, int, int | str]: Кортеж, задающий порядок критерия
                в справочнике.
        """

        if code in ("NPV", "IRR", "PI"):
            return (1, {"NPV": 1, "IRR": 2, "PI": 3}[code], 0)
        if code.startswith("X"):
            parts = code[1:].split(".")
            main_number = int(parts[0]) if parts[0].isdigit() else 999
            sub_number = (
                int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            )
            return (0, main_number, sub_number)
        return (2, 0, code)

    ordered_codes = sorted(criterion_codes, key=sort_key)
    records = []
    for order, code in enumerate(ordered_codes, start=1):
        records.append(
            {
                "criterion_code": code,
                "criterion_order": order,
                "criterion_name": CRITERION_DISPLAY_NAMES.get(code, code),
                "criterion_group": CRITERION_GROUPS.get(
                    code, FINANCE_CRITERIA.get(code, "Прочее")
                ),
                "target_column": f"{TARGET_PREFIX}{code}",
            }
        )
    return pd.DataFrame.from_records(records)


def clean_review_scores(
    raw_scores: pd.DataFrame,
    expert_reviews: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Очищает экспертные оценки и добавляет ``application_id``.

    Args:
        raw_scores: Исходные оценки по критериям.
        expert_reviews: Очищенные экспертные заключения.
        criteria_mapping: Справочник критериев.

    Returns:
        pd.DataFrame: Оценки ``заявка-критерий`` в long-формате.
    """

    require_columns(
        raw_scores,
        {"id", "review_id", "criterion_name", "score"},
        "review_scores",
    )
    scores = raw_scores.copy()
    scores["criterion_code"] = scores["criterion_name"].map(
        normalize_criterion_code
    )
    scores["score"] = pd.to_numeric(scores["score"], errors="coerce")
    scores["comment"] = scores.get("comment", "").map(normalize_text)
    scores = scores.merge(
        expert_reviews[["review_id", "application_id", "source_type"]],
        on="review_id",
        how="left",
    )
    if scores["application_id"].isna().any():
        raise ValueError(
            "Часть review_scores не связалась с expert_reviews.review_id."
        )
    scores = scores.merge(
        criteria_mapping[
            [
                "criterion_code",
                "criterion_order",
                "criterion_group",
                "target_column",
            ]
        ],
        on="criterion_code",
        how="left",
    )
    if scores["target_column"].isna().any():
        raise ValueError("Часть критериев не получила стабильный код.")
    return scores.sort_values(
        ["application_id", "criterion_order"]
    ).reset_index(drop=True)


def build_review_scores_wide(
    review_scores: pd.DataFrame, criteria_mapping: pd.DataFrame
) -> pd.DataFrame:
    """Преобразует экспертные оценки из long-формата в wide-формат.

    Args:
        review_scores: Оценки по критериям в long-формате.
        criteria_mapping: Справочник критериев.

    Returns:
        pd.DataFrame: Таблица ``application_id x критерии``.
    """

    wide = review_scores.pivot_table(
        index="application_id",
        columns="target_column",
        values="score",
        aggfunc="mean",
    )
    target_columns = criteria_mapping.sort_values("criterion_order")[
        "target_column"
    ].tolist()
    return wide[target_columns].reset_index()


def validate_linked_tables(
    applications: pd.DataFrame,
    expert_reviews: pd.DataFrame,
    review_scores: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
) -> None:
    """Проверяет связи и полноту экспертной разметки.

    Args:
        applications: Очищенные заявки.
        expert_reviews: Очищенные экспертные заключения.
        review_scores: Очищенные оценки.
        criteria_mapping: Справочник критериев.

    Returns:
        None: Функция только выполняет проверки.
    """

    application_ids = set(applications["application_id"].astype(int))
    review_application_ids = set(expert_reviews["application_id"].astype(int))
    if application_ids != review_application_ids:
        raise ValueError(
            "Набор applications.id не совпадает с expert_reviews.application_id."
        )

    expected_scores = len(applications) * len(criteria_mapping)
    if len(review_scores) != expected_scores:
        raise ValueError(
            f"Ожидалось {expected_scores} оценок, найдено {len(review_scores)}."
        )
    if not review_scores["score"].between(0, 10).all():
        raise ValueError(
            "Экспертные оценки должны находиться в диапазоне 0-10."
        )


def build_notebook_text_columns(
    dataset: pd.DataFrame, criterion_columns: list[str]
) -> list[str]:
    """Определяет object-колонки для сборки ``text_full`` по логике Colab.

    Args:
        dataset: Главный объединенный датасет.
        criterion_columns: Колонки экспертных оценок по критериям.

    Returns:
        list[str]: Список исходных колонок, включаемых в ``text_full``.
    """

    id_like_columns = {
        "id_app",
        "id_review",
        "id",
        "application_id",
        "expert_id",
        "review_id",
        "raw_id",
        "source_role",
        "source_type",
        "project_key",
        "created_at_app",
        "updated_at_app",
        "created_at_review",
        "updated_at_review",
        "created_at",
        "updated_at",
        "split",
        "score_bin",
    }
    target_like_columns = set(criterion_columns + ["total_score"])
    object_columns = [
        column
        for column in dataset.columns
        if dataset[column].dtype == "object"
    ]
    text_columns = [
        column
        for column in object_columns
        if column not in id_like_columns and column not in target_like_columns
    ]
    if "project_name" in text_columns and "project_title" in text_columns:
        text_columns = [
            column for column in text_columns if column != "project_title"
        ]
    return text_columns


def combine_text_values(row: pd.Series, columns: list[str]) -> str:
    """Объединяет непустые текстовые значения строки в один документ.

    Args:
        row: Строка датасета.
        columns: Колонки, включаемые в итоговый текст.

    Returns:
        str: Объединенный текст без пустых фрагментов.
    """

    parts: list[str] = []
    for column in columns:
        value = row.get(column, "")
        if pd.notna(value):
            text = str(value).strip()
            if text:
                parts.append(text)
    return " ".join(parts)


def parse_notebook_number(value: object) -> float:
    """Повторяет colab-логику парсинга чисел из строковых полей.

    Args:
        value: Исходное значение.

    Returns:
        float: Число или ``NaN``, если извлечь значение не удалось.
    """

    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value)
    text = text.replace(",", ".")
    text = re.sub(r"[^0-9.\\-]", "", text)
    if text in {"", "-", ".", "-."}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def contains_any_fragment(text: object, keywords: list[str]) -> int:
    """Проверяет наличие хотя бы одного ключевого фрагмента в тексте.

    Args:
        text: Исходный текст.
        keywords: Фрагменты для поиска.

    Returns:
        int: ``1``, если найдено совпадение, иначе ``0``.
    """

    normalized = "" if pd.isna(text) else str(text).lower()
    return int(any(keyword.lower() in normalized for keyword in keywords))


def add_notebook_text_and_manual_features(
    dataset: pd.DataFrame,
    source_application_columns: list[str],
    criterion_columns: list[str],
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Добавляет ``text_full`` и ручные признаки по логике Colab.

    Args:
        dataset: Главный объединенный датасет.
        source_application_columns: Колонки исходной анкеты без идентификатора.
        criterion_columns: Колонки экспертных оценок по критериям.

    Returns:
        tuple[pd.DataFrame, list[str], list[str]]: Обновленный датасет,
            список текстовых колонок и список структурированных признаков.
    """

    prepared = dataset.copy()
    text_columns = build_notebook_text_columns(prepared, criterion_columns)
    prepared["text_full"] = prepared.apply(
        lambda row: combine_text_values(row, text_columns),
        axis=1,
    )
    prepared["text_length_chars"] = (
        prepared["text_full"].fillna("").astype(str).str.len()
    )
    prepared["text_word_count"] = (
        prepared["text_full"].fillna("").astype(str).str.split().apply(len)
    )

    prepared["has_patent_text"] = prepared["text_full"].apply(
        lambda value: contains_any_fragment(
            value,
            ["патент", "лиценз", "интеллектуальн", "правовая защита"],
        )
    )
    prepared["has_risk_text"] = prepared["text_full"].apply(
        lambda value: contains_any_fragment(
            value,
            ["риск", "угроз", "неопредел", "зависим"],
        )
    )
    prepared["has_market_text"] = prepared["text_full"].apply(
        lambda value: contains_any_fragment(
            value,
            ["рынок", "потребител", "спрос", "конкурент", "коммерц"],
        )
    )
    prepared["has_finance_text"] = prepared["text_full"].apply(
        lambda value: contains_any_fragment(
            value,
            ["npv", "pi", "окупаем", "финанс", "инвест", "доход"],
        )
    )
    prepared["has_team_text"] = prepared["text_full"].apply(
        lambda value: contains_any_fragment(
            value,
            ["команда", "компетенц", "специалист", "участник", "кадр"],
        )
    )

    for column in ["npv_value", "pb_value", "pi_value"]:
        if column in prepared.columns:
            prepared[f"{column}_num"] = prepared[column].apply(
                parse_notebook_number
            )

    available_source_columns = [
        column for column in source_application_columns if column in prepared.columns
    ]
    prepared["filled_fields_count"] = prepared[available_source_columns].notna().sum(
        axis=1
    )
    prepared["filled_fields_share"] = prepared[available_source_columns].notna().mean(
        axis=1
    )

    manual_feature_columns = [
        "text_length_chars",
        "text_word_count",
        "has_patent_text",
        "has_risk_text",
        "has_market_text",
        "has_finance_text",
        "has_team_text",
        "filled_fields_count",
        "filled_fields_share",
        "npv_value_num",
        "pb_value_num",
        "pi_value_num",
    ]
    manual_feature_columns = [
        column for column in manual_feature_columns if column in prepared.columns
    ]
    numeric_columns = [
        column
        for column in prepared.columns
        if pd.api.types.is_numeric_dtype(prepared[column])
    ]
    exclude_numeric = set(
        criterion_columns
        + [
            "total_score",
            "id_app",
            "id_review",
            "id",
            "application_id",
            "expert_id",
            "review_id",
        ]
    )
    auto_numeric_features = [
        column
        for column in numeric_columns
        if column not in exclude_numeric and column not in manual_feature_columns
    ]
    feature_columns = list(
        dict.fromkeys(manual_feature_columns + auto_numeric_features)
    )
    return prepared, text_columns, feature_columns


def apply_reference_or_generated_split(
    dataset: pd.DataFrame,
    reference_path: Path,
) -> pd.DataFrame:
    """Назначает split либо из reference-файла, либо по правилам Colab.

    Args:
        dataset: Главный датасет с колонкой ``total_score``.
        reference_path: Путь к ``colab_split_reference.csv``.

    Returns:
        pd.DataFrame: Датасет с колонками ``score_bin`` и ``split``.
    """

    split_dataset = dataset.copy()
    split_dataset["score_bin"] = pd.qcut(
        split_dataset["total_score"],
        q=5,
        labels=False,
        duplicates="drop",
    )
    if reference_path.exists():
        reference = pd.read_csv(reference_path)
        if {"id_app", "split"}.issubset(reference.columns):
            split_map = reference[["id_app", "split"]].copy()
            split_map = split_map.rename(columns={"split": "split_reference"})
            split_map["id_app"] = pd.to_numeric(
                split_map["id_app"], errors="coerce"
            ).astype("Int64")
            split_dataset = split_dataset.merge(
                split_map,
                on="id_app",
                how="left",
            )
            if split_dataset["split_reference"].notna().all():
                split_dataset["split"] = split_dataset["split_reference"].astype(str)
                split_dataset = split_dataset.drop(columns=["split_reference"])
                return split_dataset
            split_dataset = split_dataset.drop(columns=["split_reference"])

    train_validation_rows, test_rows = train_test_split(
        split_dataset,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=split_dataset["score_bin"],
    )
    train_rows, validation_rows = train_test_split(
        train_validation_rows,
        test_size=45 / len(train_validation_rows),
        random_state=RANDOM_STATE,
        stratify=train_validation_rows["score_bin"],
    )
    split_dataset["split"] = "unused"
    split_dataset.loc[train_rows.index, "split"] = "train"
    split_dataset.loc[validation_rows.index, "split"] = "validation"
    split_dataset.loc[test_rows.index, "split"] = "test"
    return split_dataset


def build_text_and_features(
    applications: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Формирует текст и признаки с сохранением исходных ``application_id``.

    Args:
        applications: Очищенные заявки.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Тексты и признаки.
    """

    texts = build_text_dataset(applications)
    features = build_feature_dataset(applications, texts)
    for dataframe in (texts, features):
        dataframe["application_id"] = (
            applications["application_id"].astype(int).to_numpy()
        )
        dataframe["raw_id"] = applications["raw_id"].to_numpy()
        dataframe["source_role"] = applications["source_role"].to_numpy()
        dataframe["source_type"] = applications["source_type"].to_numpy()
        dataframe["project_key"] = applications["project_key"].to_numpy()
        dataframe["project_title"] = applications["project_title"].to_numpy()
    texts = texts.rename(columns={"application_text": "text_full"})
    return texts, features


def assign_train_validation_test_split(dataset: pd.DataFrame) -> pd.DataFrame:
    """Назначает разбиение train/validation/test для реальных заявок.

    Args:
        dataset: Главный датасет с экспертными оценками.

    Returns:
        pd.DataFrame: Датасет с колонкой ``split``.
    """

    reference_path = (
        PATHS.data.processed_grant_platform / "colab_split_reference.csv"
    )
    split_dataset = apply_reference_or_generated_split(dataset, reference_path)
    return split_dataset.sort_values("application_id").reset_index(drop=True)


def build_dataset_summary(
    applications: pd.DataFrame,
    expert_reviews: pd.DataFrame,
    review_scores: pd.DataFrame,
    synthetic_applications_count: int = 0,
) -> pd.DataFrame:
    """Формирует сводку по исходным данным.

    Args:
        applications: Очищенные реальные заявки.
        expert_reviews: Очищенные экспертные заключения.
        review_scores: Очищенные оценки.
        synthetic_applications_count: Число синтетических заявок.

    Returns:
        pd.DataFrame: Сводка по объектам.
    """

    return pd.DataFrame.from_records(
        [
            {
                "object_type": "real_applications",
                "objects_count": len(applications),
            },
            {
                "object_type": "expert_reviews",
                "objects_count": len(expert_reviews),
            },
            {
                "object_type": "criterion_scores",
                "objects_count": len(review_scores),
            },
            {
                "object_type": "synthetic_applications",
                "objects_count": synthetic_applications_count,
            },
        ]
    )


def build_split_summary(dataset: pd.DataFrame) -> pd.DataFrame:
    """Считает сводку по train/validation/test.

    Args:
        dataset: Главный датасет с колонкой ``split``.

    Returns:
        pd.DataFrame: Сводка по разбиению.
    """

    return (
        dataset.groupby("split", dropna=False)
        .agg(
            applications_count=("application_id", "count"),
            mean_total_score=("total_score", "mean"),
            min_total_score=("total_score", "min"),
            max_total_score=("total_score", "max"),
        )
        .reset_index()
    )


def build_grant_platform_datasets(
    raw_dir: Path = PATHS.data.grant_platform,
    synthetic_dir: Path = PATHS.data.synthetic_platform,
) -> GrantPlatformDatasets:
    """Строит полный supervised-датасет грантовой платформы.

    Args:
        raw_dir: Каталог с реальными таблицами платформы.
        synthetic_dir: Каталог с синтетическими таблицами.

    Returns:
        GrantPlatformDatasets: Набор подготовленных таблиц.
    """

    raw_applications = read_excel_single_sheet(raw_dir / "applications.xlsx")
    raw_reviews = read_excel_single_sheet(raw_dir / "expert_reviews.xlsx")
    raw_scores = read_excel_single_sheet(raw_dir / "review_scores.xlsx")
    synthetic_count = 0
    synthetic_path = find_synthetic_applications_path(synthetic_dir)
    if synthetic_path is not None:
        synthetic_count = len(read_excel_single_sheet(synthetic_path))

    applications = clean_applications(raw_applications, source_type="real")
    expert_reviews = clean_expert_reviews(raw_reviews, source_type="real")
    criteria_mapping = build_criteria_mapping(raw_scores)
    review_scores = clean_review_scores(
        raw_scores, expert_reviews, criteria_mapping
    )
    validate_linked_tables(
        applications, expert_reviews, review_scores, criteria_mapping
    )
    review_scores_wide = build_review_scores_wide(
        review_scores, criteria_mapping
    )

    dataset = (
        applications.merge(
            expert_reviews[
                [
                    "application_id",
                    "review_id",
                    "expert_id",
                    "total_score",
                    "investment_decision",
                    "comment",
                ]
            ],
            on="application_id",
            how="inner",
        )
        .merge(review_scores_wide, on="application_id", how="inner")
    )
    dataset["id_review"] = dataset["review_id"]
    dataset["project_name"] = dataset["project_title"]
    dataset["id"] = dataset["application_id"]
    dataset["npv_value"] = dataset["npv"].apply(parse_notebook_number)
    dataset["pb_value"] = dataset["payback_months"].apply(parse_notebook_number)
    dataset["pi_value"] = dataset["profitability_index"].apply(
        parse_notebook_number
    )
    criterion_columns = criteria_mapping.sort_values("criterion_order")[
        "target_column"
    ].tolist()
    source_application_columns = [
        column
        for column in applications.columns
        if column not in {"application_id", "id_app", "raw_id", "source_role", "source_type", "project_key"}
    ]
    dataset, text_columns, feature_columns = add_notebook_text_and_manual_features(
        dataset,
        source_application_columns=source_application_columns,
        criterion_columns=criterion_columns,
    )
    dataset = assign_train_validation_test_split(dataset)
    texts = dataset[
        [
            "application_id",
            "id_app",
            "raw_id",
            "source_role",
            "source_type",
            "project_key",
            "project_title",
            "project_name",
            "text_full",
            "text_length_chars",
            "text_word_count",
        ]
    ].drop_duplicates("application_id")
    features = dataset[
        [
            "application_id",
            "id_app",
            "raw_id",
            "source_role",
            "source_type",
            "project_key",
            "project_title",
            "project_name",
            *feature_columns,
        ]
    ].drop_duplicates("application_id")
    dataset_summary = build_dataset_summary(
        applications, expert_reviews, review_scores, synthetic_count
    )
    split_summary = build_split_summary(dataset)
    return GrantPlatformDatasets(
        applications=applications,
        expert_reviews=expert_reviews,
        review_scores=review_scores,
        criteria_mapping=criteria_mapping,
        review_scores_wide=review_scores_wide,
        dataset=dataset,
        texts=texts,
        features=features,
        dataset_summary=dataset_summary,
        split_summary=split_summary,
        feature_cols=feature_columns,
        text_columns=text_columns,
    )


def save_grant_platform_datasets(
    datasets: GrantPlatformDatasets,
    output_dir: Path = PATHS.data.processed_grant_platform,
) -> None:
    """Сохраняет подготовленные таблицы supervised-контура.

    Args:
        datasets: Подготовленные таблицы.
        output_dir: Каталог сохранения.

    Returns:
        None: Функция сохраняет CSV-файлы.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    datasets.applications.to_csv(
        output_dir / "applications_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.expert_reviews.to_csv(
        output_dir / "expert_reviews_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.review_scores.to_csv(
        output_dir / "review_scores_clean.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.review_scores_wide.to_csv(
        output_dir / "review_scores_wide.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.criteria_mapping.to_csv(
        output_dir / "criteria_mapping.csv", index=False, encoding="utf-8-sig"
    )
    datasets.texts.to_csv(
        output_dir / "applications_texts.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.features.to_csv(
        output_dir / "applications_features.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.dataset.to_csv(
        output_dir / "applications_with_expert_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    datasets.dataset_summary.to_csv(
        output_dir / "dataset_summary.csv", index=False, encoding="utf-8-sig"
    )
    datasets.split_summary.to_csv(
        output_dir / "split_summary.csv", index=False, encoding="utf-8-sig"
    )
    text_preview = datasets.dataset[
        [
            "id_app",
            "project_name",
            "text_full",
            "text_word_count",
            "text_length_chars",
        ]
    ].copy()
    text_preview.to_csv(
        output_dir / "text_full_preview.csv",
        index=False,
        encoding="utf-8-sig",
    )
    split_reference = datasets.dataset[
        ["id_app", "split", "total_score"]
    ].copy()
    split_reference.to_csv(
        output_dir / "colab_split_reference.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (output_dir / "feature_cols.json").open("w", encoding="utf-8") as file:
        json.dump(datasets.feature_cols, file, ensure_ascii=False, indent=2)
    with (output_dir / "text_columns.json").open("w", encoding="utf-8") as file:
        json.dump(datasets.text_columns, file, ensure_ascii=False, indent=2)
