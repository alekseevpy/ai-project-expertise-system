"""Слой формирования текстового представления и признаков заявок.

Модуль содержит функции нормализации текста, построения технических ключей,
формирования единого документа заявки и расчета базовых текстовых признаков,
которые используются последующими NLP- и DSS-модулями.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping

import pandas as pd


@dataclass(frozen=True)
class TextSection:
    """Описывает поле анкеты, включаемое в единый текст заявки.

    Args:
        column: Каноническое имя колонки в обработанном датасете.
        title: Человекочитаемый заголовок секции в итоговом тексте.
        block: Смысловой блок анкеты.

    Returns:
        TextSection: Экземпляр dataclass с описанием одной текстовой секции.
    """

    column: str
    title: str
    block: str


TEXT_SECTIONS = (
    TextSection("project_title", "Название проекта", "Общие сведения"),
    TextSection("project_goals", "Цели проекта", "Общие сведения"),
    TextSection(
        "regional_significance",
        "Значимость проекта для региона",
        "Общие сведения",
    ),
    TextSection(
        "implementation_period",
        "Период реализации",
        "План реализации",
    ),
    TextSection(
        "implementation_stages",
        "Этапы реализации",
        "План реализации",
    ),
    TextSection(
        "uniqueness", "Уникальность проекта", "Научно-технический блок"
    ),
    TextSection(
        "intellectual_property",
        "Интеллектуальная собственность",
        "Научно-технический блок",
    ),
    TextSection(
        "implementation_methods",
        "Методы и технологии реализации",
        "План реализации",
    ),
    TextSection(
        "current_readiness",
        "Текущая готовность проекта",
        "План реализации",
    ),
    TextSection(
        "team_qualification",
        "Квалификация команды",
        "Команда и ресурсы",
    ),
    TextSection("market_potential", "Потенциал рынка", "Рынок и коммерция"),
    TextSection("price_segment", "Ценовой сегмент", "Рынок и коммерция"),
    TextSection(
        "customer_satisfaction",
        "Ожидаемая удовлетворенность потребителей",
        "Рынок и коммерция",
    ),
    TextSection(
        "promotion_perspective",
        "Перспективы продвижения",
        "Рынок и коммерция",
    ),
    TextSection(
        "investment_metrics_description",
        "Описание инвестиционных показателей",
        "Финансовый блок",
    ),
    TextSection("npv", "NPV", "Финансовый блок"),
    TextSection("payback_months", "Срок окупаемости", "Финансовый блок"),
    TextSection("profitability_index", "Индекс доходности", "Финансовый блок"),
    TextSection(
        "competitiveness",
        "Конкурентоспособность",
        "Рынок и коммерция",
    ),
    TextSection("risks", "Риски проекта", "Риски"),
    TextSection(
        "resource_ratio",
        "Соотношение собственных и привлеченных ресурсов",
        "Команда и ресурсы",
    ),
    TextSection(
        "financing_infrastructure",
        "Финансирование и инфраструктура",
        "Команда и ресурсы",
    ),
    TextSection(
        "commercial_success",
        "Вероятность коммерческого успеха",
        "Рынок и коммерция",
    ),
)


BLOCK_FEATURE_NAMES = {
    "Общие сведения": "general",
    "План реализации": "implementation",
    "Научно-технический блок": "technical",
    "Команда и ресурсы": "team_resources",
    "Рынок и коммерция": "market_commerce",
    "Финансовый блок": "finance",
    "Риски": "risks",
}


FEATURE_OUTPUT_COLUMNS = [
    "application_id",
    "raw_id",
    "source_role",
    "source_type",
    "project_key",
    "project_title",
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


def normalize_text(value: object) -> str:
    """Нормализует текстовое поле без удаления предметно значимых данных.

    Args:
        value: Исходное значение текстового поля.

    Returns:
        str: Нормализованная строка без лишних пробелов.
    """

    if value is None:
        return ""
    try:
        if value != value:
            return ""
    except TypeError:
        pass
    return " ".join(str(value).strip().split())


def normalize_key(value: object) -> str:
    """Нормализует строку для технического сопоставления и дедупликации.

    Args:
        value: Исходное значение, которое нужно привести к ключу.

    Returns:
        str: Нормализованный ключ в нижнем регистре без пунктуационного шума.
    """

    text = normalize_text(value).lower().replace("ё", "е")
    text = re.sub(r"[^0-9a-zа-я]+", " ", text)
    return normalize_text(text)


def count_words(text: object) -> int:
    """Считает количество слов и числовых токенов в тексте.

    Args:
        text: Исходный текст.

    Returns:
        int: Количество найденных слов и числовых токенов.
    """

    normalized = normalize_text(text)
    return len(re.findall(r"[0-9a-zа-яё]+", normalized.lower()))


def parse_number(value: object) -> float | None:
    """Извлекает первое числовое значение из текстового поля.

    Args:
        value: Исходное значение, содержащее число или текст с числом.

    Returns:
        float | None: Первое найденное число или ``None``, если число не
            обнаружено.
    """

    text = normalize_text(value)
    match = re.search(r"[-+]?\d[\d\s]*(?:[,.]\d+)?", text)
    if not match:
        return None

    numeric_text = match.group(0).replace(" ", "").replace(",", ".")
    try:
        return float(numeric_text)
    except ValueError:
        return None


def parse_money_value(value: object) -> float | None:
    """Извлекает денежное значение с учетом записи в миллионах.

    Args:
        value: Текстовое поле с денежным показателем.

    Returns:
        float | None: Денежное значение в базовых единицах или ``None``, если
            число не найдено.
    """

    parsed_value = parse_number(value)
    if parsed_value is None:
        return None

    key = normalize_key(value)
    if "млн" in key and abs(parsed_value) < 10000:
        return parsed_value * 1_000_000

    return parsed_value


def parse_duration_months(value: object) -> float | None:
    """Извлекает длительность реализации проекта в месяцах.

    Args:
        value: Текстовое поле с периодом реализации проекта.

    Returns:
        float | None: Количество месяцев или ``None``, если длительность не
            найдена.
    """

    text = normalize_text(value).lower()
    match = re.search(
        r"(\d+(?:[,.]\d+)?)\s*(?:месяц|месяца|месяцев|мес)", text
    )
    if not match:
        return None
    return parse_number(match.group(1))


def extract_percentages(value: object) -> list[float]:
    """Извлекает процентные значения из текстового поля.

    Args:
        value: Текст, в котором могут присутствовать проценты.

    Returns:
        list[float]: Список найденных процентных значений.
    """

    text = normalize_text(value)
    percentages: list[float] = []
    for match in re.finditer(r"(\d+(?:[,.]\d+)?)\s*%", text):
        parsed_value = parse_number(match.group(1))
        if parsed_value is not None:
            percentages.append(parsed_value)
    return percentages


def parse_readiness_percent(value: object) -> float | None:
    """Извлекает процент готовности проекта из текстового описания.

    Args:
        value: Поле анкеты с описанием текущей готовности.

    Returns:
        float | None: Процент готовности или ``None``, если значение не найдено.
    """

    percentages = extract_percentages(value)
    return percentages[0] if percentages else None


def parse_resource_shares(value: object) -> tuple[float | None, float | None]:
    """Извлекает доли собственных и привлеченных ресурсов.

    Args:
        value: Текстовое поле с соотношением ресурсов.

    Returns:
        tuple[float | None, float | None]: Доля собственных ресурсов и доля
            привлеченных ресурсов.
    """

    text = normalize_text(value)
    percentages = extract_percentages(text)
    if len(percentages) >= 2:
        return percentages[0], percentages[1]

    ratio_match = re.search(r"(\d+(?:[,.]\d+)?)\s*/\s*(\d+(?:[,.]\d+)?)", text)
    if ratio_match:
        return parse_number(ratio_match.group(1)), parse_number(
            ratio_match.group(2)
        )

    return None, None


def is_between(value: float | None, lower: float, upper: float) -> bool:
    """Проверяет попадание числового значения в допустимый диапазон.

    Args:
        value: Проверяемое значение.
        lower: Нижняя граница диапазона.
        upper: Верхняя граница диапазона.

    Returns:
        bool: ``True``, если значение не пустое и находится в диапазоне.
    """

    return value is not None and lower <= value <= upper


def are_resource_shares_valid(
    own_resources_percent: float | None,
    attracted_resources_percent: float | None,
) -> bool:
    """Проверяет корректность долей собственных и привлеченных ресурсов.

    Args:
        own_resources_percent: Доля собственных ресурсов.
        attracted_resources_percent: Доля привлеченных ресурсов.

    Returns:
        bool: ``True``, если обе доли найдены и их сумма близка к 100%.
    """

    if own_resources_percent is None or attracted_resources_percent is None:
        return False

    total_percent = own_resources_percent + attracted_resources_percent
    return 95 <= total_percent <= 105


def is_npv_parsed(value: float | None) -> bool:
    """Проверяет, удалось ли извлечь NPV как число.

    Args:
        value: Извлеченное значение NPV.

    Returns:
        bool: ``True``, если значение NPV было извлечено.
    """

    return value is not None


def contains_any_keyword(value: object, keywords: tuple[str, ...]) -> bool:
    """Проверяет наличие хотя бы одного ключевого слова в тексте.

    Args:
        value: Исходный текст.
        keywords: Набор ключевых слов или фрагментов для поиска.

    Returns:
        bool: ``True``, если найдено хотя бы одно ключевое слово.
    """

    key = normalize_key(value)
    return any(keyword in key for keyword in keywords)


def contains_ai_or_ml_keyword(value: object) -> bool:
    """Проверяет наличие явного упоминания AI/ML-технологий.

    Args:
        value: Исходный текст заявки.

    Returns:
        bool: ``True``, если текст содержит явное упоминание ИИ, AI, ML,
            машинного обучения, нейросетей или искусственного интеллекта.
    """

    key = normalize_key(value)
    if contains_any_keyword(
        key,
        (
            "искусственн интеллект",
            "нейросет",
            "нейронн сет",
        ),
    ):
        return True
    if "машин" in key and "обуч" in key:
        return True

    return bool(re.search(r"(^|\s)(ии|ai|ml)(\s|$)", key))


def build_application_text(
    row: Mapping[str, object],
    sections: tuple[TextSection, ...] = TEXT_SECTIONS,
) -> str:
    """Формирует единое текстовое представление одной заявки.

    Args:
        row: Строка заявки в виде отображения ``колонка -> значение``.
        sections: Секции анкеты, включаемые в итоговый текст.

    Returns:
        str: Единый структурированный текст заявки.
    """

    text_parts: list[str] = []
    current_block = ""

    for section in sections:
        value = normalize_text(row.get(section.column, ""))
        if not value:
            continue

        if section.block != current_block:
            if text_parts:
                text_parts.append("")
            text_parts.append(f"[{section.block}]")
            current_block = section.block

        text_parts.append(f"{section.title}: {value}")

    return "\n".join(text_parts)


def count_filled_text_sections(
    row: Mapping[str, object],
    sections: tuple[TextSection, ...] = TEXT_SECTIONS,
) -> int:
    """Считает количество заполненных секций единого текста заявки.

    Args:
        row: Строка заявки в виде отображения ``колонка -> значение``.
        sections: Секции анкеты, проверяемые на заполненность.

    Returns:
        int: Количество секций с непустыми значениями.
    """

    return sum(
        1
        for section in sections
        if normalize_text(row.get(section.column, ""))
    )


def build_text_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Формирует датасет с единым текстовым представлением заявок.

    Args:
        dataframe: Финальный корпус заявок после загрузки и очистки.

    Returns:
        pd.DataFrame: Таблица с идентификаторами заявки, единым текстом и
            базовыми характеристиками текста.
    """

    records: list[dict[str, object]] = []
    for application_index, (_, row) in enumerate(
        dataframe.iterrows(), start=1
    ):
        row_dict = row.to_dict()
        application_text = build_application_text(row_dict)
        records.append(
            {
                "application_id": application_index,
                "raw_id": row_dict.get("raw_id", ""),
                "source_role": row_dict.get("source_role", ""),
                "source_type": row_dict.get("source_type", ""),
                "project_key": row_dict.get("project_key", ""),
                "project_title": row_dict.get("project_title", ""),
                "application_text": application_text,
                "text_chars": len(application_text),
                "text_words": count_words(application_text),
                "filled_text_sections": count_filled_text_sections(row_dict),
            }
        )

    return pd.DataFrame.from_records(records)


def count_block_words(row: Mapping[str, object], block: str) -> int:
    """Считает количество слов в смысловом блоке заявки.

    Args:
        row: Строка заявки в виде отображения ``колонка -> значение``.
        block: Название смыслового блока.

    Returns:
        int: Количество слов в полях указанного блока.
    """

    return sum(
        count_words(row.get(section.column, ""))
        for section in TEXT_SECTIONS
        if section.block == block
    )


def build_feature_dataset(
    applications: pd.DataFrame,
    text_dataset: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Формирует признаковое пространство заявок.

    Args:
        applications: Финальный корпус заявок после очистки и дедупликации.
        text_dataset: Датасет текстовых представлений. Если не передан,
            формируется автоматически.

    Returns:
        pd.DataFrame: Таблица структурированных и текстовых признаков.

    Raises:
        ValueError: Если число строк корпуса и текстового датасета не совпадает.
    """

    texts = (
        text_dataset
        if text_dataset is not None
        else build_text_dataset(applications)
    )
    if len(applications) != len(texts):
        raise ValueError(
            "Число строк корпуса и текстового датасета не совпадает: "
            f"{len(applications)} != {len(texts)}"
        )

    records: list[dict[str, object]] = []
    for application_index, (_, row) in enumerate(
        applications.iterrows(), start=1
    ):
        row_dict = row.to_dict()
        text_row = texts.iloc[application_index - 1].to_dict()
        npv_value = parse_money_value(row_dict.get("npv", ""))
        payback_months_value = parse_number(row_dict.get("payback_months", ""))
        profitability_index_value = parse_number(
            row_dict.get("profitability_index", "")
        )
        readiness_percent = parse_readiness_percent(
            row_dict.get("current_readiness", "")
        )
        own_resources_percent, attracted_resources_percent = (
            parse_resource_shares(row_dict.get("resource_ratio", ""))
        )

        record: dict[str, object] = {
            "application_id": application_index,
            "raw_id": row_dict.get("raw_id", ""),
            "source_role": row_dict.get("source_role", ""),
            "source_type": row_dict.get("source_type", ""),
            "project_key": row_dict.get("project_key", ""),
            "project_title": row_dict.get("project_title", ""),
            "npv_value": npv_value,
            "npv_is_parsed": is_npv_parsed(npv_value),
            "payback_months_value": payback_months_value,
            "payback_months_is_valid": is_between(
                payback_months_value, 1, 120
            ),
            "profitability_index_value": profitability_index_value,
            "profitability_index_is_valid": is_between(
                profitability_index_value,
                0,
                500,
            ),
            "implementation_period_months": parse_duration_months(
                row_dict.get("implementation_period", "")
            ),
            "readiness_percent": readiness_percent,
            "readiness_percent_is_valid": is_between(
                readiness_percent, 0, 100
            ),
            "own_resources_percent": own_resources_percent,
            "attracted_resources_percent": attracted_resources_percent,
            "resource_shares_are_valid": are_resource_shares_valid(
                own_resources_percent,
                attracted_resources_percent,
            ),
            "text_chars": text_row.get("text_chars", 0),
            "text_words": text_row.get("text_words", 0),
            "filled_text_sections": text_row.get("filled_text_sections", 0),
            "text_completeness_ratio": round(
                float(text_row.get("filled_text_sections", 0))
                / len(TEXT_SECTIONS),
                4,
            ),
            "mentions_ip_protection": contains_any_keyword(
                row_dict.get("intellectual_property", ""),
                ("патент", "лиценз", "регистрац", "товарн знак", "по для эвм"),
            ),
            "mentions_no_ip_protection": contains_any_keyword(
                row_dict.get("intellectual_property", ""),
                ("нет механизмов", "отсутств", "не предусмотр"),
            ),
            "mentions_patent_or_license": contains_any_keyword(
                row_dict.get("intellectual_property", ""),
                ("патент", "лиценз"),
            ),
            "mentions_registration": contains_any_keyword(
                row_dict.get("intellectual_property", ""),
                ("регистрац", "товарн знак", "по для эвм"),
            ),
            "mentions_technological_risk": contains_any_keyword(
                row_dict.get("risks", ""),
                ("технологическ", "техническ"),
            ),
            "mentions_market_risk": contains_any_keyword(
                row_dict.get("risks", ""),
                ("рыночн", "коммерческ", "спрос", "конкуренц"),
            ),
            "mentions_financial_risk": contains_any_keyword(
                row_dict.get("risks", ""),
                ("финансов", "инвестицион", "нехватка денег"),
            ),
            "mentions_regulatory_risk": contains_any_keyword(
                row_dict.get("risks", ""),
                ("норматив", "регулятор", "закон", "персональн данн"),
            ),
            "mentions_staff_risk": contains_any_keyword(
                row_dict.get("risks", ""),
                ("кадров", "персонал", "команд"),
            ),
            "mentions_ai_or_ml": contains_ai_or_ml_keyword(
                text_row.get("application_text", "")
            ),
            "mentions_digitalization": contains_any_keyword(
                text_row.get("application_text", ""),
                (
                    "цифров",
                    "платформ",
                    "информационн систем",
                    "мобильн прилож",
                ),
            ),
        }

        for block, feature_name in BLOCK_FEATURE_NAMES.items():
            record[f"words_{feature_name}"] = count_block_words(
                row_dict, block
            )

        records.append(record)

    features = pd.DataFrame.from_records(records)
    return features[FEATURE_OUTPUT_COLUMNS]
