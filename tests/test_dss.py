"""Тесты DSS-модуля supervised-прототипа."""

from __future__ import annotations

import pandas as pd
import pytest

from ai_project_expertise.ml.dss import (
    DEFAULT_GROUP_WEIGHTS,
    assign_priority_band,
    build_dss_summary,
    build_top_projects,
    clamp_criteria_score,
    find_limiting_group,
    validate_weights,
)


def test_validate_weights_rejects_invalid_sum() -> None:
    """Проверяет отклонение весов с неверной суммой.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    with pytest.raises(ValueError, match="Сумма весов"):
        validate_weights({"a": 0.7, "b": 0.4}, expected_keys={"a", "b"})


def test_default_group_weights_are_valid() -> None:
    """Проверяет корректность весов критериальных блоков.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    validate_weights(DEFAULT_GROUP_WEIGHTS, expected_keys=set(DEFAULT_GROUP_WEIGHTS))


def test_priority_band_and_score_clamp() -> None:
    """Проверяет назначение группы решения и ограничение шкалы.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert clamp_criteria_score(-3) == 0.0
    assert clamp_criteria_score(12) == 10.0
    assert assign_priority_band(8.1).name == "Высокий приоритет"
    assert assign_priority_band(6.7).name == "Средний приоритет"
    assert assign_priority_band(5.2).name == "Требует доработки"
    assert assign_priority_band(4.9).name == "Низкий приоритет"


def test_find_limiting_group_returns_lowest_block() -> None:
    """Проверяет поиск ограничивающего блока заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    row = {
        "score_technical": 7.0,
        "score_implementation": 6.8,
        "score_team_resources": 5.1,
        "score_market_commerce": 6.3,
        "score_finance": 7.2,
        "score_risks": 5.9,
    }

    assert find_limiting_group(row) == "Команда и ресурсы"


def test_build_dss_summary_and_top_projects() -> None:
    """Проверяет сводку DSS и выделение верхней части рейтинга.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    ranking = pd.DataFrame(
        [
            {
                "application_id": 1,
                "source_type": "real",
                "decision_group": "Высокий приоритет",
                "final_dss_score": 8.2,
            },
            {
                "application_id": 2,
                "source_type": "real",
                "decision_group": "Требует доработки",
                "final_dss_score": 5.4,
            },
        ]
    )

    summary = build_dss_summary(ranking)
    top_projects = build_top_projects(ranking, limit=1)
    overall = summary.loc[summary["summary_level"] == "all"].iloc[0]

    assert overall["applications_count"] == 2
    assert overall["high_priority_count"] == 1
    assert overall["revision_count"] == 1
    assert len(top_projects) == 1
