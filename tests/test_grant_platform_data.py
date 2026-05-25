"""Тесты supervised-датасета грантовой платформы."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.config import PATHS
from ai_project_expertise.ml.data_grant_platform import TARGET_PREFIX


def load_processed_table(filename: str) -> pd.DataFrame:
    """Загружает обработанную таблицу нового контура.

    Args:
        filename: Имя CSV-файла в ``data/processed/grant_platform``.

    Returns:
        pd.DataFrame: Загруженная таблица.
    """

    return pd.read_csv(PATHS.data.processed_grant_platform / filename)


def test_grant_platform_dataset_has_expected_size_and_links() -> None:
    """Проверяет размерность и связность основного датасета.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    dataset = load_processed_table("applications_with_expert_scores.csv")
    dataset_summary = load_processed_table("dataset_summary.csv")
    reviews = load_processed_table("expert_reviews_clean.csv")
    scores = load_processed_table("review_scores_clean.csv")
    criteria_mapping = load_processed_table("criteria_mapping.csv")
    summary_counts = dict(zip(dataset_summary["object_type"], dataset_summary["objects_count"]))

    assert len(dataset) == 300
    assert len(reviews) == 300
    assert len(scores) == 8400
    assert len(criteria_mapping) == 28
    assert summary_counts["synthetic_applications"] == 50
    assert set(dataset["application_id"]) == set(reviews["application_id"])
    assert scores.groupby("application_id")["criterion_code"].nunique().eq(28).all()


def test_train_validation_test_split_has_no_leakage() -> None:
    """Проверяет отсутствие пересечений между train, validation и test.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    dataset = load_processed_table("applications_with_expert_scores.csv")
    split_counts = dataset["split"].value_counts().to_dict()
    train_ids = set(dataset.loc[dataset["split"] == "train", "application_id"])
    validation_ids = set(dataset.loc[dataset["split"] == "validation", "application_id"])
    test_ids = set(dataset.loc[dataset["split"] == "test", "application_id"])

    assert split_counts == {"train": 210, "validation": 45, "test": 45}
    assert not train_ids & validation_ids
    assert not train_ids & test_ids
    assert not validation_ids & test_ids
    assert dataset.loc[dataset["split"] == "test", "source_type"].eq("real").all()


def test_expert_scores_are_complete_and_in_scale() -> None:
    """Проверяет полноту экспертных целевых оценок.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    dataset = load_processed_table("applications_with_expert_scores.csv")
    target_columns = [column for column in dataset.columns if column.startswith(TARGET_PREFIX)]

    assert len(target_columns) == 28
    assert not dataset[target_columns].isna().any().any()
    assert dataset[target_columns].ge(0).all().all()
    assert dataset[target_columns].le(10).all().all()
    assert dataset["total_score"].between(0, 10).all()


def test_selected_model_outputs_have_no_invalid_numbers() -> None:
    """Проверяет числовую корректность результатов выбранной модели.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    ranking = load_processed_table("dss_ranking.csv")
    criteria_scores = load_processed_table("dss_criteria_scores.csv")

    assert ranking["final_dss_score"].between(0, 10).all()
    assert criteria_scores["model_criterion_score"].between(0, 10).all()
    assert not ranking.select_dtypes(include="number").isna().any().any()
    assert not criteria_scores.select_dtypes(include="number").isna().any().any()


def test_synthetic_stress_outputs_have_expected_size() -> None:
    """Проверяет размерность synthetic stress-test.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    summary = load_processed_table("synthetic_stress_test_summary.csv")
    ranking = load_processed_table("synthetic_stress_ranking.csv")
    criteria_scores = load_processed_table("synthetic_stress_criteria_scores.csv")

    assert int(summary.loc[0, "synthetic_applications"]) == 50
    assert len(ranking) == 50
    assert len(criteria_scores) == 50 * 28
    assert ranking["total_score"].isna().all()
    assert criteria_scores["expert_score"].isna().all()
