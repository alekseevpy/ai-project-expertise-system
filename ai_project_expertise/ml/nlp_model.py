"""Общие настройки текстово-табличных supervised-моделей.

Модуль хранит список числовых признаков и функцию очистки входной таблицы.
Эти элементы используются моделями, которые обучаются на экспертных оценках
из таблиц грантовой платформы.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURE_COLUMNS = [
    "npv_value",
    "npv_is_parsed",
    "payback_months_value",
    "payback_months_is_valid",
    "profitability_index_value",
    "profitability_index_is_valid",
    "implementation_period_months",
    "readiness_percent",
    "readiness_percent_is_valid",
    "own_resources_percent",
    "attracted_resources_percent",
    "resource_shares_are_valid",
    "text_chars",
    "text_words",
    "filled_text_sections",
    "text_completeness_ratio",
    "words_general",
    "words_implementation",
    "words_technical",
    "words_team_resources",
    "words_market_commerce",
    "words_finance",
    "words_risks",
    "mentions_ip_protection",
    "mentions_no_ip_protection",
    "mentions_patent_or_license",
    "mentions_registration",
    "mentions_technological_risk",
    "mentions_market_risk",
    "mentions_financial_risk",
    "mentions_regulatory_risk",
    "mentions_staff_risk",
    "mentions_ai_or_ml",
    "mentions_digitalization",
]


NUMERIC_FEATURE_LIMITS = {
    "npv_value": (-50_000_000_000, 50_000_000_000),
    "payback_months_value": (0, 120),
    "profitability_index_value": (0, 1000),
    "implementation_period_months": (0, 120),
    "readiness_percent": (0, 100),
    "own_resources_percent": (0, 100),
    "attracted_resources_percent": (0, 100),
    "text_chars": (0, 100_000),
    "text_words": (0, 20_000),
    "filled_text_sections": (0, 30),
    "text_completeness_ratio": (0, 1),
    "words_general": (0, 5000),
    "words_implementation": (0, 5000),
    "words_technical": (0, 5000),
    "words_team_resources": (0, 5000),
    "words_market_commerce": (0, 5000),
    "words_finance": (0, 5000),
    "words_risks": (0, 5000),
}


def sanitize_numeric_features(model_inputs: pd.DataFrame) -> pd.DataFrame:
    """Очищает числовые признаки для устойчивого обучения модели.

    Args:
        model_inputs: Входной датасет модели.

    Returns:
        pd.DataFrame: Датасет с приведенными к числу и ограниченными
            признаками.
    """

    sanitized = model_inputs.copy()
    for column in NUMERIC_FEATURE_COLUMNS:
        if column not in sanitized.columns:
            sanitized[column] = np.nan
        values = pd.to_numeric(sanitized[column], errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)
        lower_bound, upper_bound = NUMERIC_FEATURE_LIMITS.get(
            column,
            (-1_000_000_000, 1_000_000_000),
        )
        sanitized[column] = values.clip(lower=lower_bound, upper=upper_bound)
    return sanitized
