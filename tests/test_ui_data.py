"""Тесты подготовки данных нового supervised-интерфейса."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.frontend.ui_data import (
    build_criteria_table,
    build_dataset_views,
    build_decision_distribution,
    build_group_scores_table,
    build_metric_cards,
    build_project_options,
    dataframe_to_records,
    filter_by_dataset_view,
    filter_ranking,
    get_application_row,
    normalize_search_query,
    rename_ranking_columns_for_display,
    series_to_dict,
)


def build_test_ranking() -> pd.DataFrame:
    """Формирует тестовый DSS-рейтинг.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        pd.DataFrame: Таблица рейтинга.
    """

    return pd.DataFrame(
        [
            {
                "rank_overall": 1,
                "rank_within_split": 1,
                "application_id": 10,
                "raw_id": "10",
                "source_role": "grant_platform",
                "source_type": "real",
                "project_key": "ai-platform",
                "project_title": "ИИ-платформа мониторинга",
                "split": "train",
                "total_score": 8.4,
                "investment_decision": "recommend",
                "criteria_count": 28,
                "model_score": 8.2,
                "expert_criteria_mean_score": 8.3,
                "score_technical": 8.0,
                "score_implementation": 8.5,
                "score_team_resources": 7.2,
                "score_market_commerce": 8.8,
                "score_finance": 9.0,
                "score_risks": 7.4,
                "final_dss_score": 8.4,
                "decision_group": "Высокий приоритет",
                "recommended_action": "Рекомендовать",
                "absolute_limiting_block": "Команда и ресурсы",
                "relative_limiting_block": "Команда и ресурсы",
                "limiting_block": "Команда и ресурсы",
                "absolute_total_score_error": 0.2,
            },
            {
                "rank_overall": 2,
                "rank_within_split": 1,
                "application_id": 20,
                "raw_id": "20",
                "source_role": "grant_platform",
                "source_type": "real",
                "project_key": "market-service",
                "project_title": "Маркетинговый сервис",
                "split": "test",
                "total_score": 5.7,
                "investment_decision": "revise",
                "criteria_count": 28,
                "model_score": 5.8,
                "expert_criteria_mean_score": 5.9,
                "score_technical": 5.0,
                "score_implementation": 6.2,
                "score_team_resources": 5.4,
                "score_market_commerce": 5.8,
                "score_finance": 7.0,
                "score_risks": 5.5,
                "final_dss_score": 5.8,
                "decision_group": "Требует доработки",
                "recommended_action": "Доработать",
                "absolute_limiting_block": "Научно-технический блок",
                "relative_limiting_block": "Научно-технический блок",
                "limiting_block": "Научно-технический блок",
                "absolute_total_score_error": 0.1,
            },
        ]
    )


def build_test_criteria_scores() -> pd.DataFrame:
    """Формирует тестовую критериальную таблицу.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        pd.DataFrame: Таблица критериев.
    """

    return pd.DataFrame(
        [
            {
                "application_id": 10,
                "criterion_code": "X10",
                "criterion_name": "Команда",
                "criterion_group": "Команда и ресурсы",
                "expert_score": 7.0,
                "model_criterion_score": 7.2,
                "criterion_abs_error": 0.2,
            },
            {
                "application_id": 10,
                "criterion_code": "X2",
                "criterion_name": "План",
                "criterion_group": "План реализации",
                "expert_score": 8.0,
                "model_criterion_score": 8.5,
                "criterion_abs_error": 0.5,
            },
        ]
    )


def test_filter_ranking_uses_filters_and_search() -> None:
    """Проверяет фильтрацию рейтинга.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    filtered = filter_ranking(
        build_test_ranking(),
        dataset_view="train",
        source_types=["real"],
        decision_groups=["Высокий приоритет"],
        score_range=(8.0, 9.0),
        search_query="ии платформа",
    )

    assert len(filtered) == 1
    assert int(filtered.iloc[0]["application_id"]) == 10


def test_build_tables_for_application_card() -> None:
    """Проверяет таблицы карточки заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    ranking = build_test_ranking()
    application_row = get_application_row(ranking, 10)
    group_scores = build_group_scores_table(application_row)
    criteria = build_criteria_table(build_test_criteria_scores(), 10)

    assert group_scores.iloc[0]["Группа критериев"] == "Команда и ресурсы"
    assert criteria["Код"].tolist() == ["X2", "X10"]
    assert "Ошибка" in criteria.columns


def test_display_helpers_return_json_compatible_values() -> None:
    """Проверяет сериализацию UI-таблиц.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    ranking = build_test_ranking()
    display = rename_ranking_columns_for_display(ranking)
    records = dataframe_to_records(display)
    row_dict = series_to_dict(ranking.iloc[0])
    options = build_project_options(ranking)
    metrics = build_metric_cards(ranking)
    distribution = build_decision_distribution(ranking)
    dataset_views = build_dataset_views(ranking)

    assert records[0]["application_id"] == 10
    assert row_dict["raw_id"] == "10"
    assert len(options) == 2
    assert metrics["Заявок"] == "2"
    assert distribution["applications_count"].sum() == 2
    assert len(dataset_views) == 5
    assert normalize_search_query("ИИ-платформа!") == "ии платформа"


def test_filter_by_dataset_view_splits_rows_correctly() -> None:
    """Проверяет вкладки train/validation/test.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    ranking = build_test_ranking()

    assert len(filter_by_dataset_view(ranking, "all")) == 2
    assert len(filter_by_dataset_view(ranking, "train")) == 1
    assert len(filter_by_dataset_view(ranking, "validation")) == 0
    assert len(filter_by_dataset_view(ranking, "test")) == 1
    assert len(filter_by_dataset_view(ranking, "synthetic_stress")) == 0
