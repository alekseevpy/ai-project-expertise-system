"""Тесты нормализации текстовых признаков."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.ml.features import (
    build_application_text,
    build_feature_dataset,
    build_text_dataset,
    contains_ai_or_ml_keyword,
    count_filled_text_sections,
    count_words,
    extract_percentages,
    normalize_key,
    normalize_text,
    parse_duration_months,
    parse_money_value,
    parse_number,
    parse_readiness_percent,
    parse_resource_shares,
)


def test_normalize_text_removes_extra_spaces() -> None:
    """Проверяет удаление лишних пробелов из текстового значения.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert normalize_text("  строка   с   пробелами  ") == "строка с пробелами"


def test_normalize_text_handles_nan() -> None:
    """Проверяет преобразование NaN в пустую строку.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert normalize_text(float("nan")) == ""


def test_normalize_key_removes_punctuation_noise() -> None:
    """Проверяет нормализацию ключа для дедупликации.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert normalize_key("Платформа «Цифровое наследие»!") == "платформа цифровое наследие"


def test_count_words_counts_russian_words_and_numbers() -> None:
    """Проверяет подсчет русских слов и числовых токенов.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert count_words("Проект на 12 месяцев, NPV 5000000 руб.") == 7


def test_build_application_text_adds_blocks_and_skips_empty_fields() -> None:
    """Проверяет формирование структурированного текста заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    row = {
        "project_title": "Цифровая платформа",
        "project_goals": "Автоматизация обработки заявок.",
        "regional_significance": "",
        "risks": "Технологический риск умеренный.",
    }

    application_text = build_application_text(row)

    assert "[Общие сведения]" in application_text
    assert "Название проекта: Цифровая платформа" in application_text
    assert "Цели проекта: Автоматизация обработки заявок." in application_text
    assert "Значимость проекта для региона" not in application_text
    assert "[Риски]" in application_text
    assert "Риски проекта: Технологический риск умеренный." in application_text


def test_count_filled_text_sections_counts_only_non_empty_sections() -> None:
    """Проверяет подсчет заполненных секций текста заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    row = {
        "project_title": "Цифровая платформа",
        "project_goals": "Автоматизация обработки заявок.",
        "regional_significance": "",
    }

    assert count_filled_text_sections(row) == 2


def test_build_text_dataset_returns_text_metrics() -> None:
    """Проверяет формирование датасета текстовых представлений.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    dataframe = pd.DataFrame(
        [
            {
                "raw_id": "1",
                "source_role": "real_stage",
                "source_type": "real",
                "project_key": "цифровая платформа",
                "project_title": "Цифровая платформа",
                "project_goals": "Автоматизация обработки заявок.",
                "risks": "Риски контролируемые.",
            }
        ]
    )

    text_dataset = build_text_dataset(dataframe)

    assert len(text_dataset) == 1
    assert text_dataset.iloc[0]["application_id"] == 1
    assert text_dataset.iloc[0]["text_chars"] > 0
    assert text_dataset.iloc[0]["text_words"] > 0
    assert text_dataset.iloc[0]["filled_text_sections"] == 3


def test_parse_number_extracts_numeric_value_from_text() -> None:
    """Проверяет извлечение числа из текстового финансового поля.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert parse_number("6 700 000 руб.") == 6700000.0
    assert parse_number("PI = 162,5 %") == 162.5
    assert parse_number("значение отсутствует") is None


def test_parse_money_value_handles_million_unit() -> None:
    """Проверяет извлечение денежного значения с учетом миллионов.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert parse_money_value("10.8 млн") == 10800000.0
    assert parse_money_value("6 700 000 руб.") == 6700000.0


def test_parse_duration_months_extracts_only_month_period() -> None:
    """Проверяет извлечение длительности проекта в месяцах.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert parse_duration_months("14 месяцев (май 2027 – июнь 2028)") == 14.0
    assert parse_duration_months("март 2026 – февраль 2027") is None


def test_extract_percentages_and_readiness_percent() -> None:
    """Проверяет извлечение процентов из текстового поля.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    text = "Готовность 40%, ожидаемый эффект 75,5%."

    assert extract_percentages(text) == [40.0, 75.5]
    assert parse_readiness_percent(text) == 40.0


def test_parse_resource_shares_handles_percentages_and_ratio() -> None:
    """Проверяет извлечение долей собственных и привлеченных ресурсов.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert parse_resource_shares("30% собственные / 70% привлеченные") == (
        30.0,
        70.0,
    )
    assert parse_resource_shares("30/70") == (30.0, 70.0)
    assert parse_resource_shares("нет данных") == (None, None)


def test_contains_ai_or_ml_keyword_uses_token_boundaries() -> None:
    """Проверяет корректный поиск упоминаний AI/ML.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    assert contains_ai_or_ml_keyword("Используются ИИ и ML-модели.") is True
    assert contains_ai_or_ml_keyword("Система машинного обучения.") is True
    assert contains_ai_or_ml_keyword("План реализации и коммерциализации.") is False


def test_build_feature_dataset_returns_structured_and_text_features() -> None:
    """Проверяет построение признакового пространства заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    dataframe = pd.DataFrame(
        [
            {
                "raw_id": "1",
                "source_role": "real_stage",
                "source_type": "real",
                "project_key": "цифровая платформа",
                "project_title": "Цифровая платформа",
                "project_goals": "Автоматизация обработки заявок.",
                "implementation_period": "12 месяцев",
                "current_readiness": "Готовность 40%.",
                "intellectual_property": "Планируется регистрация ПО для ЭВМ.",
                "npv": "6 700 000 руб.",
                "payback_months": "17",
                "profitability_index": "162",
                "risks": "Технологический и финансовый риск умеренный.",
                "resource_ratio": "30% собственные / 70% привлеченные",
                "implementation_methods": "Используются ИИ и цифровая платформа.",
            }
        ]
    )

    text_dataset = build_text_dataset(dataframe)
    feature_dataset = build_feature_dataset(dataframe, text_dataset)
    feature_row = feature_dataset.iloc[0]

    assert len(feature_dataset) == 1
    assert feature_row["npv_value"] == 6700000.0
    assert bool(feature_row["npv_is_parsed"]) is True
    assert feature_row["implementation_period_months"] == 12.0
    assert feature_row["readiness_percent"] == 40.0
    assert bool(feature_row["readiness_percent_is_valid"]) is True
    assert feature_row["own_resources_percent"] == 30.0
    assert feature_row["attracted_resources_percent"] == 70.0
    assert bool(feature_row["resource_shares_are_valid"]) is True
    assert bool(feature_row["mentions_registration"]) is True
    assert bool(feature_row["mentions_technological_risk"]) is True
    assert bool(feature_row["mentions_financial_risk"]) is True
    assert bool(feature_row["mentions_ai_or_ml"]) is True
    assert feature_row["text_words"] > 0
