"""DSS-скоринг поверх выбранной supervised-модели.

Модуль агрегирует предсказанные экспертные оценки по критериям в итоговый
DSS-балл, строит рейтинг заявок и назначает группы управленческого решения.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from ai_project_expertise.config import PATHS
from ai_project_expertise.ml.dss import (
    GROUP_COLUMN_MAP,
    GROUP_SCORE_COLUMNS,
    assign_priority_band,
    build_dss_summary,
)


def map_group_to_score_column(group_name: str) -> str:
    """Возвращает колонку DSS-балла для группы критериев.

    Args:
        group_name: Название группы критериев.

    Returns:
        str: Имя колонки группового балла.
    """

    return f"score_{GROUP_COLUMN_MAP.get(group_name, 'other')}"


def build_selected_model_criterion_scores(
    predictions_long: pd.DataFrame,
    selected_model_name: str,
) -> pd.DataFrame:
    """Выбирает критериальные прогнозы основной модели.

    Args:
        predictions_long: Прогнозы всех моделей.
        selected_model_name: Имя выбранной модели.

    Returns:
        pd.DataFrame: Прогнозы выбранной модели.
    """

    selected = predictions_long[
        predictions_long["model_name"] == selected_model_name
    ].copy()
    selected = selected.rename(
        columns={"predicted_score": "model_criterion_score"}
    )
    selected["criterion_abs_error"] = (
        (selected["model_criterion_score"] - selected["expert_score"])
        .abs()
        .round(3)
    )
    return selected.sort_values(
        ["application_id", "criterion_order"]
    ).reset_index(drop=True)


def build_application_dss_from_model(
    selected_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Агрегирует прогнозы выбранной модели до DSS-балла заявки.

    Args:
        selected_scores: Прогнозы выбранной модели по критериям.

    Returns:
        pd.DataFrame: DSS-баллы заявок.
    """

    id_columns = [
        "application_id",
        "raw_id",
        "source_role",
        "source_type",
        "project_key",
        "project_title",
        "split",
        "total_score",
        "investment_decision",
    ]
    base = (
        selected_scores.groupby(id_columns, dropna=False)[
            "model_criterion_score"
        ]
        .agg(criteria_count="count", model_score="mean")
        .reset_index()
    )
    expert_base = (
        selected_scores.groupby(id_columns, dropna=False)["expert_score"]
        .mean()
        .reset_index(name="expert_criteria_mean_score")
    )
    group_scores = (
        selected_scores.groupby(
            [*id_columns, "criterion_group"], dropna=False
        )["model_criterion_score"]
        .mean()
        .unstack("criterion_group")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    group_scores = group_scores.rename(
        columns={
            group_name: map_group_to_score_column(group_name)
            for group_name in GROUP_COLUMN_MAP
        }
    )
    result = base.merge(expert_base, on=id_columns, how="left").merge(
        group_scores, on=id_columns, how="left"
    )
    for column in GROUP_SCORE_COLUMNS:
        if column not in result.columns:
            result[column] = pd.NA
        result[column] = pd.to_numeric(result[column], errors="coerce").round(
            3
        )
    result["model_score"] = result["model_score"].round(3)
    result["expert_criteria_mean_score"] = result[
        "expert_criteria_mean_score"
    ].round(3)
    result["final_dss_score"] = result["model_score"].round(3)
    return result


def add_limiting_blocks(ranking: pd.DataFrame) -> pd.DataFrame:
    """Добавляет абсолютный и относительный ограничивающие блоки.

    Args:
        ranking: Таблица DSS-баллов с колонками блочных оценок.

    Returns:
        pd.DataFrame: Таблица с полями ``absolute_limiting_block``,
            ``relative_limiting_block`` и ``limiting_block``.
    """

    ranked = ranking.copy()
    group_scores = ranked[GROUP_SCORE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    labels = {
        "score_technical": "Научно-технический блок",
        "score_implementation": "План реализации",
        "score_team_resources": "Команда и ресурсы",
        "score_market_commerce": "Рынок и коммерция",
        "score_finance": "Финансовый блок",
        "score_risks": "Риски",
    }
    absolute_columns = group_scores.idxmin(axis=1)
    ranked["absolute_limiting_block"] = absolute_columns.map(labels)

    z_scores = group_scores.copy()
    for column in z_scores.columns:
        std = z_scores[column].std()
        if pd.isna(std) or float(std) == 0.0:
            z_scores[column] = 0.0
        else:
            z_scores[column] = (z_scores[column] - z_scores[column].mean()) / std
    relative_columns = z_scores.idxmin(axis=1)
    ranked["relative_limiting_block"] = relative_columns.map(labels)
    ranked["limiting_block"] = ranked["relative_limiting_block"]
    return ranked


def add_dss_ranking(application_scores: pd.DataFrame) -> pd.DataFrame:
    """Добавляет ранги, группы решения и рекомендации.

    Args:
        application_scores: DSS-баллы заявок.

    Returns:
        pd.DataFrame: Ранжированная таблица.
    """

    ranked = application_scores.sort_values(
        ["final_dss_score", "model_score", "application_id"],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranked["rank_overall"] = range(1, len(ranked) + 1)
    ranked["rank_within_split"] = (
        ranked.groupby("split")["final_dss_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    bands = ranked["final_dss_score"].map(assign_priority_band)
    ranked["decision_group"] = bands.map(lambda band: band.name)
    ranked["recommended_action"] = bands.map(lambda band: band.recommendation)
    ranked = add_limiting_blocks(ranked)
    ranked["absolute_total_score_error"] = (
        (
            pd.to_numeric(ranked["final_dss_score"], errors="coerce")
            - pd.to_numeric(ranked["total_score"], errors="coerce")
        )
        .abs()
        .round(3)
    )
    return ranked


def build_case_studies(ranking: pd.DataFrame) -> pd.DataFrame:
    """Выбирает примеры заявок высокого, среднего и низкого уровня.

    Args:
        ranking: DSS-рейтинг заявок.

    Returns:
        pd.DataFrame: Несколько кейсов для интерпретации.
    """

    records = []
    sorted_rows = ranking.sort_values(
        "final_dss_score", ascending=False, kind="stable"
    )
    samples = [
        ("high", sorted_rows.head(2)),
        (
            "medium",
            sorted_rows.iloc[
                max(0, len(sorted_rows) // 2 - 1) : len(sorted_rows) // 2 + 1
            ],
        ),
        ("low", sorted_rows.tail(2)),
    ]
    for case_type, rows in samples:
        for _, row in rows.iterrows():
            record = row.to_dict()
            record["case_type"] = case_type
            records.append(record)
    return pd.DataFrame.from_records(records)


def build_grant_dss_outputs(
    predictions_long: pd.DataFrame,
    selected_model_name: str,
    output_dir: Path = PATHS.data.processed_grant_platform,
) -> dict[str, pd.DataFrame]:
    """Строит и сохраняет DSS-артефакты.

    Args:
        predictions_long: Прогнозы всех моделей.
        selected_model_name: Имя выбранной модели.
        output_dir: Каталог сохранения.

    Returns:
        dict[str, pd.DataFrame]: Созданные DSS-таблицы.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_scores = build_selected_model_criterion_scores(
        predictions_long, selected_model_name
    )
    application_scores = build_application_dss_from_model(selected_scores)
    ranking = add_dss_ranking(application_scores)
    summary = build_dss_summary(
        ranking.rename(
            columns={"rank_within_split": "rank_within_source_type"}
        )
    )
    decision_groups = (
        ranking["decision_group"]
        .value_counts()
        .rename_axis("decision_group")
        .reset_index(name="applications_count")
    )
    case_studies = build_case_studies(ranking)
    selected_scores.to_csv(
        output_dir / "dss_criteria_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    ranking.to_csv(
        output_dir / "dss_ranking.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(
        output_dir / "dss_group_summary.csv", index=False, encoding="utf-8-sig"
    )
    decision_groups.to_csv(
        output_dir / "dss_decision_groups.csv",
        index=False,
        encoding="utf-8-sig",
    )
    case_studies.to_csv(
        output_dir / "case_studies_selected.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return {
        "selected_scores": selected_scores,
        "ranking": ranking,
        "summary": summary,
        "decision_groups": decision_groups,
        "case_studies": case_studies,
    }
