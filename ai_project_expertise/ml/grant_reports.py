"""Построение таблиц и графиков для supervised-версии третьей главы.

Модуль читает артефакты грантовой платформы и сохраняет визуализации в
``reports/figures``. Графики используются для разделов 3.2 и 3.3.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ai_project_expertise.config import PATHS
from ai_project_expertise.ml.data_grant_platform import (
    add_notebook_text_and_manual_features,
    clean_applications,
    find_synthetic_applications_path,
    parse_notebook_number,
    read_excel_single_sheet,
)
from ai_project_expertise.ml.grant_dss import (
    add_dss_ranking,
    build_application_dss_from_model,
)
from ai_project_expertise.ml.supervised_models import (
    MODEL_FILENAME,
    build_model_input,
    compute_bootstrap_confidence_intervals,
    load_feature_columns,
    predict_candidate,
)


def save_bar_chart(
    labels: pd.Series,
    values: pd.Series,
    title: str,
    ylabel: str,
    output_path: Path,
    rotation: int = 25,
) -> None:
    """Сохраняет простой столбчатый график.

    Args:
        labels: Подписи по оси X.
        values: Значения.
        title: Заголовок.
        ylabel: Подпись оси Y.
        output_path: Путь сохранения.
        rotation: Поворот подписей.

    Returns:
        None: Функция сохраняет PNG.
    """

    plt.figure(figsize=(10, 5))
    plt.bar(labels.astype(str), values.astype(float), color="#2f6f73")
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation, ha="right")
    for index, value in enumerate(values.astype(float)):
        plt.text(
            index, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8
        )
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_histogram(
    values: pd.Series, title: str, xlabel: str, output_path: Path
) -> None:
    """Сохраняет гистограмму распределения.

    Args:
        values: Числовые значения.
        title: Заголовок.
        xlabel: Подпись оси X.
        output_path: Путь сохранения.

    Returns:
        None: Функция сохраняет PNG.
    """

    plt.figure(figsize=(8, 5))
    plt.hist(
        pd.to_numeric(values, errors="coerce").dropna(),
        bins=18,
        color="#496a9a",
        edgecolor="white",
    )
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Количество")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_horizontal_bar_chart(
    labels: pd.Series,
    values: pd.Series,
    title: str,
    xlabel: str,
    output_path: Path,
) -> None:
    """Сохраняет горизонтальный столбчатый график.

    Args:
        labels: Подписи категорий.
        values: Значения.
        title: Заголовок.
        xlabel: Подпись оси X.
        output_path: Путь сохранения.

    Returns:
        None: Функция сохраняет PNG.
    """

    ordered = pd.DataFrame(
        {"label": labels.astype(str), "value": values.astype(float)}
    ).sort_values("value")
    plt.figure(figsize=(10, 7))
    plt.barh(ordered["label"], ordered["value"], color="#8a5a44")
    plt.title(title)
    plt.xlabel(xlabel)
    for index, value in enumerate(ordered["value"]):
        plt.text(value, index, f" {value:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_bootstrap_ci_figure(
    ci_table: pd.DataFrame,
    output_path: Path,
) -> None:
    """Сохраняет общий график доверительных интервалов по метрикам.

    Args:
        ci_table: Таблица bootstrap-доверительных интервалов.
        output_path: Путь сохранения PNG.

    Returns:
        None: Функция сохраняет график на диск.
    """

    label_map = {
        "criterion_mae": "MAE по критериям",
        "criterion_rmse": "RMSE по критериям",
        "total_score_mae": "MAE total_score",
        "spearman": "Spearman",
    }
    plot_table = ci_table.copy()
    plot_table["metric_label"] = plot_table["metric"].map(label_map)
    plot_table = plot_table.dropna(
        subset=["point_estimate", "ci_lower_95", "ci_upper_95"]
    )
    if plot_table.empty:
        return

    y_positions = np.arange(len(plot_table))[::-1]
    point_estimates = plot_table["point_estimate"].astype(float).to_numpy()
    lower_bounds = plot_table["ci_lower_95"].astype(float).to_numpy()
    upper_bounds = plot_table["ci_upper_95"].astype(float).to_numpy()
    x_errors = np.vstack(
        [point_estimates - lower_bounds, upper_bounds - point_estimates]
    )

    plt.figure(figsize=(9, 5))
    plt.errorbar(
        point_estimates,
        y_positions,
        xerr=x_errors,
        fmt="o",
        color="#2f6f73",
        ecolor="#496a9a",
        capsize=4,
        markersize=6,
    )
    plt.yticks(y_positions, plot_table["metric_label"])
    plt.xlabel("Значение метрики")
    plt.title(
        "Точечные оценки и 95% bootstrap-доверительные интервалы "
        "выбранной модели"
    )
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_main_mae_ci_figure(ci_table: pd.DataFrame, output_path: Path) -> None:
    """Сохраняет отдельный график ДИ для главной метрики MAE по критериям.

    Args:
        ci_table: Таблица bootstrap-доверительных интервалов.
        output_path: Путь сохранения PNG.

    Returns:
        None: Функция сохраняет график на диск.
    """

    mae_row = ci_table[ci_table["metric"] == "criterion_mae"]
    if mae_row.empty:
        return
    row = mae_row.iloc[0]
    point_estimate = float(row["point_estimate"])
    lower_bound = float(row["ci_lower_95"])
    upper_bound = float(row["ci_upper_95"])

    plt.figure(figsize=(8, 2.8))
    plt.errorbar(
        [point_estimate],
        [0],
        xerr=[[point_estimate - lower_bound], [upper_bound - point_estimate]],
        fmt="o",
        color="#2f6f73",
        ecolor="#496a9a",
        capsize=5,
        markersize=7,
    )
    plt.yticks([0], ["MAE по критериям"])
    plt.xlabel("Значение метрики")
    plt.title("95% bootstrap-ДИ для основной test-метрики")
    plt.text(
        upper_bound,
        0.08,
        (
            f"MAE = {point_estimate:.4f}, "
            f"95% ДИ [{lower_bound:.4f}; {upper_bound:.4f}]"
        ),
        fontsize=9,
        ha="right",
    )
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def build_selected_model_bootstrap_outputs(
    processed_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    selected_model_name: str,
    n_bootstrap: int = 2000,
) -> pd.DataFrame:
    """Считает bootstrap-ДИ выбранной модели и сохраняет артефакты.

    Args:
        processed_dir: Каталог processed/grant_platform.
        reports_dir: Каталог reports.
        figures_dir: Каталог reports/figures.
        selected_model_name: Имя выбранной модели.
        n_bootstrap: Количество bootstrap-итераций.

    Returns:
        pd.DataFrame: Таблица bootstrap-доверительных интервалов.
    """

    predictions_long = pd.read_csv(
        processed_dir / "model_predictions_criteria.csv"
    )
    application_predictions = pd.read_csv(
        processed_dir / "model_predictions_applications.csv"
    )
    selected_test_applications = application_predictions[
        (application_predictions["model_name"] == selected_model_name)
        & (application_predictions["split"] == "test")
    ].copy()
    if selected_test_applications.empty:
        return pd.DataFrame()

    selected_test_applications = selected_test_applications.sort_values(
        "application_id"
    ).reset_index(drop=True)
    ordered_ids = (
        selected_test_applications["application_id"].astype(int).tolist()
    )
    selected_test_criteria = predictions_long[
        (predictions_long["model_name"] == selected_model_name)
        & (predictions_long["split"] == "test")
        & (predictions_long["application_id"].isin(ordered_ids))
    ].copy()
    criterion_order = (
        selected_test_criteria[
            ["criterion_code", "criterion_order"]
        ].drop_duplicates()
        .sort_values("criterion_order")["criterion_code"]
        .tolist()
    )
    criterion_true = (
        selected_test_criteria.pivot(
            index="application_id",
            columns="criterion_code",
            values="expert_score",
        )
        .loc[ordered_ids, criterion_order]
        .to_numpy(dtype=float)
    )
    criterion_pred = (
        selected_test_criteria.pivot(
            index="application_id",
            columns="criterion_code",
            values="predicted_score",
        )
        .loc[ordered_ids, criterion_order]
        .to_numpy(dtype=float)
    )
    ci_table = compute_bootstrap_confidence_intervals(
        criterion_true=criterion_true,
        criterion_pred=criterion_pred,
        total_true=selected_test_applications["total_score"].to_numpy(
            dtype=float
        ),
        total_pred=selected_test_applications["model_score"].to_numpy(
            dtype=float
        ),
        n_bootstrap=n_bootstrap,
        confidence_level=0.95,
    )
    ci_table.to_csv(
        processed_dir / "selected_model_bootstrap_ci.csv",
        index=False,
        encoding="utf-8-sig",
    )

    md_lines = [
        "# Bootstrap-доверительные интервалы выбранной модели",
        "",
        f"- Выбранная модель: `{selected_model_name}`.",
        "- Bootstrap выполнялся по test-заявкам, а не по отдельным "
        "критериальным ячейкам.",
        f"- Размер test-выборки: {len(selected_test_applications)} заявок.",
        f"- Количество bootstrap-итераций: {n_bootstrap}.",
        "- Доверительный уровень: 95%.",
        "- Интерпретация: интервал показывает неопределённость точечной "
        "оценки качества на ограниченной test-выборке.",
        "",
        "| Метрика | Точечная оценка | Bootstrap mean | Bootstrap std | "
        "Нижняя граница 95% ДИ | Верхняя граница 95% ДИ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    display_names = {
        "criterion_mae": "MAE по критериям",
        "criterion_rmse": "RMSE по критериям",
        "total_score_mae": "MAE total_score",
        "spearman": "Spearman",
    }
    for _, row in ci_table.iterrows():
        md_lines.append(
            "| "
            + display_names.get(str(row["metric"]), str(row["metric"]))
            + f" | {row['point_estimate']:.4f}"
            + f" | {row['bootstrap_mean']:.4f}"
            + f" | {row['bootstrap_std']:.4f}"
            + f" | {row['ci_lower_95']:.4f}"
            + f" | {row['ci_upper_95']:.4f} |"
        )
    (reports_dir / "selected_model_bootstrap_ci.md").write_text(
        "\n".join(md_lines),
        encoding="utf-8",
    )
    save_bootstrap_ci_figure(
        ci_table, figures_dir / "selected_model_bootstrap_ci.png"
    )
    save_main_mae_ci_figure(
        ci_table, figures_dir / "selected_model_mae_ci.png"
    )
    return ci_table


def build_feature_importance_figure(
    processed_dir: Path, figures_dir: Path
) -> None:
    """Строит top-20 признаков выбранной линейной модели.

    Args:
        processed_dir: Каталог обработанных данных.
        figures_dir: Каталог графиков.

    Returns:
        None: Функция сохраняет CSV и PNG, если модель поддерживает коэффициенты.
    """

    selected_model = joblib.load(PATHS.models / MODEL_FILENAME)
    pipeline = selected_model.model
    if (
        "preprocessor" not in pipeline.named_steps
        or "regressor" not in pipeline.named_steps
    ):
        return
    regressor = pipeline.named_steps["regressor"]
    if not hasattr(regressor, "coef_"):
        return

    feature_names = pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    coefficients = np.asarray(regressor.coef_, dtype=float)
    if coefficients.ndim == 1:
        importance = np.abs(coefficients)
    else:
        importance = np.mean(np.abs(coefficients), axis=0)

    importance_table = (
        pd.DataFrame(
            {
                "feature": [
                    str(feature)
                    .replace("numeric__", "")
                    .replace("text__", "текст: ")
                    for feature in feature_names
                ],
                "mean_abs_coefficient": importance,
            }
        )
        .sort_values("mean_abs_coefficient", ascending=False)
        .head(20)
    )
    importance_table.to_csv(
        processed_dir / "feature_importance_top20.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_horizontal_bar_chart(
        importance_table["feature"],
        importance_table["mean_abs_coefficient"],
        "Top-20 признаков выбранной модели",
        "Средний модуль коэффициента",
        figures_dir / "feature_importance_top20.png",
    )


def build_data_figures(
    dataset: pd.DataFrame,
    dataset_summary: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Строит графики по составу данных и экспертным оценкам.

    Args:
        dataset: Главный датасет.
        dataset_summary: Сводка по данным.
        criteria_mapping: Справочник критериев.
        output_dir: Каталог графиков.

    Returns:
        None: Функция сохраняет PNG.
    """

    save_bar_chart(
        dataset_summary["object_type"],
        dataset_summary["objects_count"],
        "Состав исходных данных",
        "Количество объектов",
        output_dir / "dataset_source_counts.png",
    )
    save_histogram(
        dataset["total_score"],
        "Распределение итоговой экспертной оценки",
        "total_score",
        output_dir / "expert_total_score_distribution.png",
    )
    target_columns = criteria_mapping["target_column"].tolist()
    all_scores = dataset[target_columns].melt(value_name="score")["score"]
    save_histogram(
        all_scores,
        "Распределение экспертных оценок по критериям",
        "Оценка критерия",
        output_dir / "criteria_score_distribution.png",
    )
    means = (
        dataset[target_columns]
        .mean()
        .rename_axis("target_column")
        .reset_index(name="mean_score")
        .merge(
            criteria_mapping[["target_column", "criterion_code"]],
            on="target_column",
            how="left",
        )
        .sort_values("mean_score", ascending=False)
    )
    save_bar_chart(
        means["criterion_code"],
        means["mean_score"],
        "Средние экспертные оценки по критериям",
        "Средний балл",
        output_dir / "criteria_mean_scores.png",
    )
    plt.figure(figsize=(8, 5))
    for split, rows in dataset.groupby("split"):
        plt.hist(rows["total_score"], bins=12, alpha=0.55, label=split)
    plt.title("Распределение total_score по train/validation/test")
    plt.xlabel("total_score")
    plt.ylabel("Количество")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "train_val_test_split_distribution.png", dpi=160)
    plt.close()


def build_pipeline_architecture_figure(output_dir: Path) -> None:
    """Строит схему основного ML/DSS-пайплайна.

    Args:
        output_dir: Каталог сохранения графиков.

    Returns:
        None: Функция сохраняет PNG.
    """

    steps = [
        "Raw data\napplications + reviews + scores",
        "Cleaning\nи связывание таблиц",
        "Unified dataset\nс экспертными оценками",
        "text_full\n+ tabular features",
        "Train / validation / test",
        "Supervised models\nbaseline, tabular, TF-IDF, embeddings",
        "Model selection\nvalidation + CV + test",
        "DSS scoring\nрейтинг и группы решений",
        "API / UI\nи reports",
    ]
    fig, axis = plt.subplots(figsize=(18, 4))
    axis.axis("off")
    x_positions = np.linspace(0.04, 0.96, len(steps))
    for index, (x_position, step) in enumerate(zip(x_positions, steps)):
        axis.text(
            x_position,
            0.5,
            step,
            ha="center",
            va="center",
            fontsize=9,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#eef4f2",
                "edgecolor": "#2f6f73",
            },
        )
        if index < len(steps) - 1:
            axis.annotate(
                "",
                xy=(x_positions[index + 1] - 0.055, 0.5),
                xytext=(x_position + 0.055, 0.5),
                arrowprops={"arrowstyle": "->", "color": "#2f6f73"},
            )
    plt.tight_layout()
    plt.savefig(output_dir / "pipeline_architecture.png", dpi=160)
    plt.close(fig)


def build_model_figures(
    model_comparison_validation: pd.DataFrame,
    model_cross_validation: pd.DataFrame,
    model_comparison_test: pd.DataFrame,
    ranking_metrics: pd.DataFrame,
    criterion_metrics: pd.DataFrame,
    ranking: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Строит графики сравнения моделей и ошибок.

    Args:
        model_comparison_validation: Сводка моделей на validation.
        model_cross_validation: Сводка cross-validation.
        model_comparison_test: Сводка моделей на test.
        ranking_metrics: Ранговые метрики.
        criterion_metrics: Метрики по критериям.
        ranking: DSS-рейтинг.
        output_dir: Каталог графиков.

    Returns:
        None: Функция сохраняет PNG.
    """

    validation_ordered = model_comparison_validation.sort_values(
        "criterion_mae"
    )
    save_bar_chart(
        validation_ordered["model_name"],
        validation_ordered["criterion_mae"],
        "Сравнение моделей по MAE на validation",
        "MAE",
        output_dir / "model_mae_comparison_validation.png",
    )
    if not model_cross_validation.empty:
        cv_ordered = model_cross_validation.sort_values(
            "cv_criterion_mae_mean"
        )
        save_bar_chart(
            cv_ordered["model_name"],
            cv_ordered["cv_criterion_mae_mean"],
            "5-fold cross-validation: MAE по критериям",
            "CV MAE mean",
            output_dir / "model_cv_mae_comparison.png",
        )
        save_bar_chart(
            cv_ordered["model_name"],
            cv_ordered["cv_criterion_rmse_mean"],
            "5-fold cross-validation: RMSE по критериям",
            "CV RMSE mean",
            output_dir / "model_cv_rmse_comparison.png",
        )

    ordered = model_comparison_test.sort_values("criterion_mae")
    save_bar_chart(
        ordered["model_name"],
        ordered["criterion_mae"],
        "Сравнение моделей по MAE на test",
        "MAE",
        output_dir / "model_mae_comparison_test.png",
    )
    save_bar_chart(
        ordered["model_name"],
        ordered["criterion_rmse"],
        "Сравнение моделей по RMSE на test",
        "RMSE",
        output_dir / "model_rmse_comparison_test.png",
    )
    total_metrics = ordered.melt(
        id_vars="model_name",
        value_vars=["total_score_mae", "total_score_rmse"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(9, 5))
    for metric, rows in total_metrics.groupby("metric"):
        plt.plot(rows["model_name"], rows["value"], marker="o", label=metric)
    plt.title("Метрики итогового балла")
    plt.ylabel("Ошибка")
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "model_total_score_metrics.png", dpi=160)
    plt.close()
    save_bar_chart(
        ordered["model_name"],
        ordered["spearman_rho"],
        "Spearman относительно экспертного ранжирования",
        "Spearman rho",
        output_dir / "model_ranking_spearman_test.png",
    )
    test_ranking = ranking_metrics[ranking_metrics["split"] == "test"].copy()
    ranking_plot = test_ranking.melt(
        id_vars="model_name",
        value_vars=["ndcg_at_5", "ndcg_at_10", "map_at_5", "map_at_10"],
        var_name="metric",
        value_name="value",
    )
    plt.figure(figsize=(10, 5))
    for metric, rows in ranking_plot.groupby("metric"):
        plt.plot(rows["model_name"], rows["value"], marker="o", label=metric)
    plt.title("Ранговые метрики на test")
    plt.ylabel("Значение")
    plt.xticks(rotation=25, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ranking_metrics_ndcg_map.png", dpi=160)
    plt.close()
    test_criteria = criterion_metrics[
        criterion_metrics["split"] == "test"
    ].copy()
    pivot = test_criteria.pivot_table(
        index="criterion_code", columns="model_name", values="mae"
    )
    pivot.plot(kind="bar", figsize=(13, 5))
    plt.title("MAE по критериям для разных моделей")
    plt.ylabel("MAE")
    plt.tight_layout()
    plt.savefig(output_dir / "criterion_mae_by_model.png", dpi=160)
    plt.close()
    plt.figure(figsize=(10, 7))
    matrix = pivot.fillna(0).to_numpy()
    plt.imshow(matrix, aspect="auto", cmap="viridis")
    plt.colorbar(label="MAE")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(
        range(len(pivot.columns)), pivot.columns, rotation=25, ha="right"
    )
    plt.title("Heatmap ошибок по критериям")
    plt.tight_layout()
    plt.savefig(output_dir / "criterion_mae_heatmap.png", dpi=160)
    plt.close()
    selected_name = (
        ranking["selected_model_name"].iloc[0]
        if "selected_model_name" in ranking.columns
        else None
    )
    selected_errors = (
        test_criteria[test_criteria["model_name"] == selected_name]
        if selected_name
        else test_criteria
    )
    selected_errors.to_csv(
        PATHS.data.processed_grant_platform
        / "criterion_metrics_test_selected_model.csv",
        index=False,
        encoding="utf-8-sig",
    )
    worst = selected_errors.sort_values("mae", ascending=False).head(10)
    worst.to_csv(
        PATHS.data.processed_grant_platform / "worst_criteria_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_bar_chart(
        worst["criterion_code"],
        worst["mae"],
        "Критерии с максимальной ошибкой выбранной модели",
        "MAE",
        output_dir / "worst_predicted_criteria.png",
    )
    test_ranking_rows = ranking[ranking["split"] == "test"].copy()
    test_errors = test_ranking_rows[
        [
            "application_id",
            "project_title",
            "total_score",
            "final_dss_score",
            "absolute_total_score_error",
        ]
    ].copy()
    test_errors["total_score_error"] = (
        test_errors["final_dss_score"] - test_errors["total_score"]
    ).round(3)
    test_errors.to_csv(
        PATHS.data.processed_grant_platform
        / "test_application_errors_selected_model.csv",
        index=False,
        encoding="utf-8-sig",
    )
    worst_total = test_errors.sort_values(
        "absolute_total_score_error", ascending=False
    ).head(10)
    worst_total.to_csv(
        PATHS.data.processed_grant_platform / "worst_total_score_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )
    overestimated = test_errors.sort_values(
        "total_score_error", ascending=False
    ).head(10)
    underestimated = test_errors.sort_values("total_score_error").head(10)
    overestimated.to_csv(
        PATHS.data.processed_grant_platform / "overestimated_applications.csv",
        index=False,
        encoding="utf-8-sig",
    )
    underestimated.to_csv(
        PATHS.data.processed_grant_platform / "underestimated_applications.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_bar_chart(
        worst_total["application_id"].astype(str),
        worst_total["absolute_total_score_error"],
        "Заявки с максимальной ошибкой итогового балла",
        "Абсолютная ошибка",
        output_dir / "worst_applications_total_error.png",
        rotation=25,
    )
    plt.figure(figsize=(6, 6))
    plt.scatter(
        test_ranking_rows["total_score"],
        test_ranking_rows["final_dss_score"],
        color="#2f6f73",
        alpha=0.75,
    )
    plt.xlabel("Экспертный total_score")
    plt.ylabel("Модельный DSS-балл")
    plt.title("Экспертный и модельный итоговый балл")
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_vs_expert_total_score.png", dpi=160)
    plt.close()
    residuals = (
        test_ranking_rows["final_dss_score"] - test_ranking_rows["total_score"]
    )
    save_histogram(
        residuals,
        "Ошибки итогового DSS-балла на test",
        "DSS - экспертный total_score",
        output_dir / "residuals_total_score.png",
    )


def build_dss_figures(
    ranking: pd.DataFrame, criteria_scores: pd.DataFrame, output_dir: Path
) -> None:
    """Строит DSS-графики и интерпретационные визуализации.

    Args:
        ranking: DSS-рейтинг.
        criteria_scores: Критериальные прогнозы выбранной модели.
        output_dir: Каталог графиков.

    Returns:
        None: Функция сохраняет PNG.
    """

    save_histogram(
        ranking["final_dss_score"],
        "Распределение DSS-баллов",
        "DSS-балл",
        output_dir / "dss_score_distribution.png",
    )
    decision_counts = ranking["decision_group"].value_counts().reset_index()
    decision_counts.columns = ["decision_group", "applications_count"]
    save_bar_chart(
        decision_counts["decision_group"],
        decision_counts["applications_count"],
        "Распределение заявок по группам решения",
        "Количество заявок",
        output_dir / "dss_decision_groups.png",
    )
    group_columns = [
        column for column in ranking.columns if column.startswith("score_")
    ]
    group_means = ranking[group_columns].mean().reset_index()
    group_means.columns = ["group", "mean_score"]
    save_bar_chart(
        group_means["group"],
        group_means["mean_score"],
        "Средние DSS-баллы по блокам критериев",
        "Средний балл",
        output_dir / "dss_group_scores.png",
    )
    limiting = ranking["limiting_block"].value_counts().reset_index()
    limiting.columns = ["limiting_block", "applications_count"]
    save_bar_chart(
        limiting["limiting_block"],
        limiting["applications_count"],
        "Распределение ограничивающих блоков",
        "Количество заявок",
        output_dir / "limiting_blocks_distribution.png",
    )
    for column, filename, title in [
        (
            "absolute_limiting_block",
            "absolute_limiting_blocks_distribution.png",
            "Абсолютные ограничивающие блоки",
        ),
        (
            "relative_limiting_block",
            "relative_limiting_blocks_distribution.png",
            "Относительные ограничивающие блоки после нормировки",
        ),
    ]:
        if column in ranking.columns:
            counts = ranking[column].value_counts().reset_index()
            counts.columns = [column, "applications_count"]
            save_bar_chart(
                counts[column],
                counts["applications_count"],
                title,
                "Количество заявок",
                output_dir / filename,
            )
    group_score_columns = [
        ("score_technical", "Научно-технический блок"),
        ("score_implementation", "План реализации"),
        ("score_team_resources", "Команда и ресурсы"),
        ("score_market_commerce", "Рынок и коммерция"),
        ("score_finance", "Финансовый блок"),
        ("score_risks", "Риски"),
    ]
    group_influence = []
    for column_name, display_name in group_score_columns:
        if column_name not in ranking.columns:
            continue
        rows = ranking[[column_name, "total_score"]].dropna()
        if rows.empty:
            continue
        correlation = rows[column_name].corr(
            rows["total_score"], method="spearman"
        )
        if pd.notna(correlation):
            group_influence.append(
                {
                    "group_name": display_name,
                    "spearman_with_total": float(correlation),
                }
            )
    group_influence_table = pd.DataFrame.from_records(
        group_influence
    ).sort_values(
        "spearman_with_total",
        ascending=False,
    )
    save_bar_chart(
        group_influence_table["group_name"],
        group_influence_table["spearman_with_total"],
        "Влияние блоков критериев на итоговую экспертную оценку",
        "Spearman rho",
        output_dir / "group_influence_spearman.png",
        rotation=20,
    )
    criterion_corr = (
        criteria_scores.groupby(
            ["criterion_code", "criterion_name"], dropna=False
        )
        .apply(
            lambda rows: rows["model_criterion_score"].corr(
                rows["total_score"], method="spearman"
            )
        )
        .reset_index(name="spearman_with_total")
        .dropna()
        .sort_values("spearman_with_total", ascending=False)
        .head(15)
    )
    save_bar_chart(
        criterion_corr["criterion_code"],
        criterion_corr["spearman_with_total"],
        "Критерии, сильнее всего связанные с total_score",
        "Spearman rho",
        output_dir / "top_criteria_influence.png",
    )


def build_synthetic_stress_test(
    output_dir: Path = PATHS.data.processed_grant_platform,
) -> pd.DataFrame:
    """Проверяет прохождение синтетических заявок через выбранную модель.

    Args:
        output_dir: Каталог обработанных данных.

    Returns:
        pd.DataFrame: Сводка stress-test.
    """

    synthetic_path = find_synthetic_applications_path(
        PATHS.data.synthetic_platform
    )
    if synthetic_path is None:
        return pd.DataFrame(
            [{"synthetic_applications": 0, "status": "not_found"}]
        )
    selected_model = joblib.load(PATHS.models / MODEL_FILENAME)
    criteria_mapping = pd.read_csv(
        output_dir / "criteria_mapping.csv"
    ).sort_values("criterion_order")
    raw_synthetic = read_excel_single_sheet(synthetic_path)
    synthetic = clean_applications(
        raw_synthetic, source_type="synthetic_stress"
    )
    synthetic["application_id"] = (
        synthetic["application_id"].astype(int) + 100000
    )
    synthetic["id_review"] = pd.NA
    synthetic["project_name"] = synthetic["project_title"]
    synthetic["id"] = synthetic["application_id"]
    synthetic["npv_value"] = synthetic["npv"].apply(parse_notebook_number)
    synthetic["pb_value"] = synthetic["payback_months"].apply(parse_notebook_number)
    synthetic["pi_value"] = synthetic["profitability_index"].apply(
        parse_notebook_number
    )
    source_application_columns = [
        column
        for column in synthetic.columns
        if column
        not in {
            "application_id",
            "id_app",
            "raw_id",
            "source_role",
            "source_type",
            "project_key",
        }
    ]
    synthetic, _, _ = add_notebook_text_and_manual_features(
        synthetic,
        source_application_columns=source_application_columns,
        criterion_columns=[],
    )
    synthetic["split"] = "synthetic_stress"
    feature_columns = load_feature_columns(output_dir)
    model_inputs = build_model_input(synthetic, feature_columns)
    predictions = predict_candidate(selected_model.model, model_inputs)
    prediction_records: list[dict[str, object]] = []
    metadata = model_inputs.set_index("application_id")[
        [
            "raw_id",
            "source_role",
            "source_type",
            "project_key",
            "project_title",
        ]
    ]
    ordered_ids = model_inputs["application_id"].astype(int).tolist()
    for row_index, application_id in enumerate(ordered_ids):
        app_metadata = metadata.loc[application_id].to_dict()
        for criterion_index, criterion in criteria_mapping.reset_index(
            drop=True
        ).iterrows():
            prediction_records.append(
                {
                    "model_name": selected_model.model_name,
                    "application_id": application_id,
                    **app_metadata,
                    "split": "synthetic_stress",
                    "total_score": pd.NA,
                    "investment_decision": "нет экспертной оценки",
                    "criterion_code": criterion["criterion_code"],
                    "criterion_order": int(criterion["criterion_order"]),
                    "criterion_name": criterion["criterion_name"],
                    "criterion_group": criterion["criterion_group"],
                    "expert_score": pd.NA,
                    "model_criterion_score": round(
                        float(predictions[row_index, criterion_index]), 3
                    ),
                    "criterion_abs_error": pd.NA,
                }
            )
    synthetic_scores = pd.DataFrame.from_records(prediction_records)
    synthetic_ranking = add_dss_ranking(
        build_application_dss_from_model(synthetic_scores)
    )
    synthetic_scores.to_csv(
        output_dir / "synthetic_stress_criteria_scores.csv",
        index=False,
        encoding="utf-8-sig",
    )
    synthetic_ranking.to_csv(
        output_dir / "synthetic_stress_ranking.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = pd.DataFrame(
        [
            {
                "synthetic_applications": len(synthetic),
                "criteria_count": len(selected_model.criterion_codes),
                "mean_predicted_score": round(float(np.mean(predictions)), 3),
                "min_predicted_score": round(float(np.min(predictions)), 3),
                "max_predicted_score": round(float(np.max(predictions)), 3),
                "status": "passed",
            }
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        output_dir / "synthetic_stress_test_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    save_bar_chart(
        pd.Series(["min", "mean", "max"]),
        pd.Series(
            [
                summary.loc[0, "min_predicted_score"],
                summary.loc[0, "mean_predicted_score"],
                summary.loc[0, "max_predicted_score"],
            ]
        ),
        "Stress-test на синтетических заявках",
        "Предсказанный балл",
        PATHS.figures / "synthetic_stress_test_summary.png",
        rotation=0,
    )
    save_histogram(
        synthetic_ranking["final_dss_score"],
        "Распределение DSS-баллов synthetic stress-test",
        "DSS-балл",
        PATHS.figures / "synthetic_dss_score_distribution.png",
    )
    return summary


def build_application_error_tables(
    ranking: pd.DataFrame,
    criteria_scores: pd.DataFrame,
    processed_dir: Path,
) -> None:
    """Сохраняет таблицы ошибок выбранной модели по заявкам.

    Args:
        ranking: DSS-рейтинг.
        criteria_scores: Критериальные прогнозы выбранной модели.
        processed_dir: Каталог processed/grant_platform.

    Returns:
        None: Функция сохраняет CSV-файлы.
    """

    test_ranking = ranking[ranking["split"] == "test"].copy()
    profile_errors = (
        criteria_scores[criteria_scores["split"] == "test"]
        .groupby("application_id", dropna=False)
        .agg(
            mean_abs_criterion_error=("criterion_abs_error", "mean"),
            max_abs_criterion_error=("criterion_abs_error", "max"),
        )
        .reset_index()
    )
    profile_errors = profile_errors.merge(
        test_ranking[
            [
                "application_id",
                "project_title",
                "total_score",
                "final_dss_score",
                "absolute_total_score_error",
            ]
        ],
        on="application_id",
        how="left",
    ).sort_values("mean_abs_criterion_error", ascending=False)
    profile_errors.to_csv(
        processed_dir / "worst_profile_errors.csv",
        index=False,
        encoding="utf-8-sig",
    )


def build_grant_report_figures(
    processed_dir: Path = PATHS.data.processed_grant_platform,
    figures_dir: Path = PATHS.figures,
) -> None:
    """Строит все графики для новой третьей главы.

    Args:
        processed_dir: Каталог processed/grant_platform.
        figures_dir: Каталог графиков.

    Returns:
        None: Функция сохраняет PNG-файлы.
    """

    figures_dir.mkdir(parents=True, exist_ok=True)
    dataset = pd.read_csv(
        processed_dir / "applications_with_expert_scores.csv"
    )
    dataset_summary = pd.read_csv(processed_dir / "dataset_summary.csv")
    criteria_mapping = pd.read_csv(processed_dir / "criteria_mapping.csv")
    model_comparison_validation = pd.read_csv(
        processed_dir / "model_comparison_validation.csv"
    )
    model_cross_validation_path = processed_dir / "model_cross_validation.csv"
    model_cross_validation = (
        pd.read_csv(model_cross_validation_path)
        if model_cross_validation_path.exists()
        else pd.DataFrame()
    )
    model_comparison_test = pd.read_csv(
        processed_dir / "model_comparison_test.csv"
    )
    ranking_metrics = pd.read_csv(processed_dir / "ranking_metrics_test.csv")
    criterion_metrics = pd.read_csv(
        processed_dir / "criterion_metrics_test.csv"
    )
    ranking = pd.read_csv(processed_dir / "dss_ranking.csv")
    selected_model = pd.read_csv(processed_dir / "selected_model.csv").loc[
        0, "selected_model"
    ]
    ranking["selected_model_name"] = selected_model
    criteria_scores = pd.read_csv(processed_dir / "dss_criteria_scores.csv")
    build_selected_model_bootstrap_outputs(
        processed_dir=processed_dir,
        reports_dir=PATHS.reports,
        figures_dir=figures_dir,
        selected_model_name=str(selected_model),
    )
    build_pipeline_architecture_figure(figures_dir)
    build_data_figures(dataset, dataset_summary, criteria_mapping, figures_dir)
    build_model_figures(
        model_comparison_validation,
        model_cross_validation,
        model_comparison_test,
        ranking_metrics,
        criterion_metrics,
        ranking,
        figures_dir,
    )
    build_dss_figures(ranking, criteria_scores, figures_dir)
    build_application_error_tables(ranking, criteria_scores, processed_dir)
    build_feature_importance_figure(processed_dir, figures_dir)
    build_synthetic_stress_test(processed_dir)
