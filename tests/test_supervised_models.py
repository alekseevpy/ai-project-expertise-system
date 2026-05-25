"""Тесты расчета метрик supervised-моделей."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.ml.supervised_models import (
    calculate_map_at_k,
    calculate_model_metrics,
    compute_bootstrap_confidence_intervals,
)


def test_calculate_map_at_k_counts_top_matches() -> None:
    """Проверяет расчет MAP@k для верхней части рейтинга.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    expert_scores = pd.Series({1: 9.0, 2: 8.0, 3: 4.0})
    model_scores = pd.Series({1: 8.5, 2: 7.5, 3: 6.0})

    assert calculate_map_at_k(expert_scores, model_scores, 2) == 1.0


def test_calculate_model_metrics_returns_error_and_ranking_tables() -> None:
    """Проверяет расчет MAE/RMSE и ранговых метрик.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    predictions_long = pd.DataFrame(
        [
            {
                "model_name": "tabular_ridge",
                "application_id": 1,
                "split": "test",
                "criterion_code": "X1",
                "criterion_name": "Критерий 1",
                "criterion_group": "Научно-технический блок",
                "expert_score": 8.0,
                "predicted_score": 7.5,
            },
            {
                "model_name": "tabular_ridge",
                "application_id": 2,
                "split": "test",
                "criterion_code": "X1",
                "criterion_name": "Критерий 1",
                "criterion_group": "Научно-технический блок",
                "expert_score": 6.0,
                "predicted_score": 6.5,
            },
        ]
    )
    application_predictions = pd.DataFrame(
        [
            {
                "model_name": "tabular_ridge",
                "application_id": 1,
                "split": "test",
                "total_score": 8.0,
                "model_score": 7.5,
            },
            {
                "model_name": "tabular_ridge",
                "application_id": 2,
                "split": "test",
                "total_score": 6.0,
                "model_score": 6.5,
            },
        ]
    )

    comparison, criterion_metrics, ranking_metrics = calculate_model_metrics(
        predictions_long,
        application_predictions,
        "test",
    )

    assert float(comparison.loc[0, "criterion_mae"]) == 0.5
    assert float(comparison.loc[0, "total_score_mae"]) == 0.5
    assert criterion_metrics.loc[0, "criterion_code"] == "X1"
    assert int(ranking_metrics.loc[0, "top_5_overlap"]) == 2


def test_compute_bootstrap_confidence_intervals_returns_expected_metrics() -> None:
    """Проверяет bootstrap-ДИ для выбранного набора метрик.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждениями.
    """

    criterion_true = [[8.0, 7.0], [6.0, 5.0], [9.0, 8.0]]
    criterion_pred = [[7.5, 7.5], [6.5, 4.5], [8.5, 8.5]]
    total_true = [7.5, 5.5, 8.5]
    total_pred = [7.5, 5.5, 8.5]

    result = compute_bootstrap_confidence_intervals(
        criterion_true=criterion_true,
        criterion_pred=criterion_pred,
        total_true=total_true,
        total_pred=total_pred,
        n_bootstrap=200,
        confidence_level=0.95,
        random_state=42,
    )

    assert set(result["metric"]) == {
        "criterion_mae",
        "criterion_rmse",
        "total_score_mae",
        "spearman",
    }
    mae_row = result[result["metric"] == "criterion_mae"].iloc[0]
    total_mae_row = result[result["metric"] == "total_score_mae"].iloc[0]
    spearman_row = result[result["metric"] == "spearman"].iloc[0]

    assert float(mae_row["point_estimate"]) == 0.5
    assert float(total_mae_row["point_estimate"]) == 0.0
    assert float(spearman_row["point_estimate"]) == 1.0
    assert float(mae_row["ci_lower_95"]) <= float(mae_row["point_estimate"])
    assert float(mae_row["ci_upper_95"]) >= float(mae_row["point_estimate"])
    assert int(mae_row["n_bootstrap"]) == 200
