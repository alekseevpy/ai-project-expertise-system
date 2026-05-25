"""DSS-модуль скоринга, ранжирования и группировки проектов.

Модуль содержит общие настройки критериальных блоков, веса блоков, правила
назначения управленческих групп и функции формирования сводок DSS. Итоговые
баллы рассчитываются поверх прогнозов выбранной supervised-модели.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd

CRITERIA_SCORE_MIN = 0.0
CRITERIA_SCORE_MAX = 10.0


GROUP_COLUMN_MAP = {
    "Научно-технический блок": "technical",
    "План реализации": "implementation",
    "Команда и ресурсы": "team_resources",
    "Рынок и коммерция": "market_commerce",
    "Финансовый блок": "finance",
    "Риски": "risks",
}


GROUP_LABELS = {
    "technical": "Научно-технический блок",
    "implementation": "План реализации",
    "team_resources": "Команда и ресурсы",
    "market_commerce": "Рынок и коммерция",
    "finance": "Финансовый блок",
    "risks": "Риски",
}


DEFAULT_GROUP_WEIGHTS = {
    "technical": 0.20,
    "implementation": 0.15,
    "team_resources": 0.15,
    "market_commerce": 0.20,
    "finance": 0.15,
    "risks": 0.15,
}


GROUP_SCORE_COLUMNS = [f"score_{group_key}" for group_key in GROUP_LABELS]


@dataclass(frozen=True)
class PriorityBand:
    """Описывает группу управленческого решения по итоговому баллу.

    Args:
        name: Название группы решения.
        min_score: Нижняя граница итогового балла.
        recommendation: Рекомендуемое действие по проекту.

    Returns:
        PriorityBand: Экземпляр dataclass с описанием группы решения.
    """

    name: str
    min_score: float
    recommendation: str


PRIORITY_BANDS = (
    PriorityBand(
        name="Высокий приоритет",
        min_score=7.5,
        recommendation="Рекомендовать к приоритетному рассмотрению",
    ),
    PriorityBand(
        name="Средний приоритет",
        min_score=6.5,
        recommendation="Рассмотреть при наличии ресурсов",
    ),
    PriorityBand(
        name="Требует доработки",
        min_score=5.0,
        recommendation="Направить на доработку",
    ),
    PriorityBand(
        name="Низкий приоритет",
        min_score=CRITERIA_SCORE_MIN,
        recommendation="Отклонить или вернуть на существенную переработку",
    ),
)


def clamp_criteria_score(value: float) -> float:
    """Ограничивает критериальный балл допустимым диапазоном 0-10.

    Args:
        value: Исходное значение балла.

    Returns:
        float: Значение в диапазоне экспертной шкалы.
    """

    return min(CRITERIA_SCORE_MAX, max(CRITERIA_SCORE_MIN, float(value)))


def validate_weights(
    weights: Mapping[str, float], expected_keys: set[str]
) -> None:
    """Проверяет корректность весов DSS-модуля.

    Args:
        weights: Проверяемый словарь весов.
        expected_keys: Ожидаемый набор ключей.

    Returns:
        None: Функция выполняет проверку и не возвращает значение.

    Raises:
        ValueError: Если набор ключей неверный, вес отрицательный или сумма
            весов не равна единице.
    """

    if set(weights) != expected_keys:
        raise ValueError(
            "Набор весов DSS-модуля не соответствует ожидаемым ключам."
        )
    if any(float(value) < 0 for value in weights.values()):
        raise ValueError("Веса DSS-модуля не могут быть отрицательными.")
    weights_sum = round(sum(float(value) for value in weights.values()), 6)
    if weights_sum != 1.0:
        raise ValueError("Сумма весов DSS-модуля должна быть равна 1.")


def assign_priority_band(final_score: float) -> PriorityBand:
    """Определяет управленческую группу заявки по итоговому баллу.

    Args:
        final_score: Итоговый DSS-балл заявки.

    Returns:
        PriorityBand: Найденная группа приоритета.
    """

    score = float(final_score)
    for band in PRIORITY_BANDS:
        if score >= band.min_score:
            return band
    return PRIORITY_BANDS[-1]


def find_limiting_group(row: Mapping[str, object]) -> str:
    """Находит критериальный блок с минимальной оценкой заявки.

    Args:
        row: Строка таблицы DSS-скоринга.

    Returns:
        str: Название блока, который сильнее всего ограничивает итоговый балл.
    """

    group_values: dict[str, float] = {}
    for group_key, group_label in GROUP_LABELS.items():
        value = row.get(f"score_{group_key}")
        if pd.notna(value):
            group_values[group_label] = float(value)
    if not group_values:
        return "Не определено"
    return min(group_values, key=group_values.get)


def build_summary_record(
    rows: pd.DataFrame,
    summary_level: str,
    summary_value: str,
) -> dict[str, object]:
    """Рассчитывает одну строку сводки DSS.

    Args:
        rows: Подмножество ранжированной таблицы.
        summary_level: Уровень сводки.
        summary_value: Значение уровня сводки.

    Returns:
        dict[str, object]: Словарь со статистиками DSS.
    """

    decision_counts = rows["decision_group"].value_counts()
    return {
        "summary_level": summary_level,
        "summary_value": summary_value,
        "applications_count": int(len(rows)),
        "mean_final_dss_score": round(
            float(rows["final_dss_score"].mean()), 3
        ),
        "min_final_dss_score": round(float(rows["final_dss_score"].min()), 3),
        "median_final_dss_score": round(
            float(rows["final_dss_score"].median()), 3
        ),
        "max_final_dss_score": round(float(rows["final_dss_score"].max()), 3),
        "high_priority_count": int(
            decision_counts.get("Высокий приоритет", 0)
        ),
        "medium_priority_count": int(
            decision_counts.get("Средний приоритет", 0)
        ),
        "revision_count": int(decision_counts.get("Требует доработки", 0)),
        "low_priority_count": int(decision_counts.get("Низкий приоритет", 0)),
    }


def build_dss_summary(ranking: pd.DataFrame) -> pd.DataFrame:
    """Формирует сводку DSS-ранжирования по выборке заявок.

    Args:
        ranking: Ранжированная таблица заявок.

    Returns:
        pd.DataFrame: Сводная таблица по всем заявкам и группам решения.
    """

    records = [
        build_summary_record(
            ranking,
            summary_level="all",
            summary_value="Все заявки",
        )
    ]
    for source_type, source_rows in ranking.groupby(
        "source_type", dropna=False
    ):
        records.append(
            build_summary_record(
                source_rows,
                summary_level="source_type",
                summary_value=str(source_type),
            )
        )
    for decision_group, group_rows in ranking.groupby(
        "decision_group", dropna=False
    ):
        records.append(
            build_summary_record(
                group_rows,
                summary_level="decision_group",
                summary_value=str(decision_group),
            )
        )
    return pd.DataFrame.from_records(records)


def build_top_projects(ranking: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    """Возвращает верхнюю часть ранжированного списка проектов.

    Args:
        ranking: Ранжированная таблица заявок.
        limit: Максимальное количество проектов.

    Returns:
        pd.DataFrame: Таблица первых ``limit`` проектов.
    """

    return ranking.head(limit).copy()
