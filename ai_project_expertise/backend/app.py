"""FastAPI-приложение backend-части прототипа цифровой экспертизы.

Backend отдает статический JavaScript-интерфейс и JSON API для просмотра
результатов DSS-ранжирования, фильтрации заявок и детализации оценок проекта.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ai_project_expertise import __version__
from ai_project_expertise.frontend.ui_data import (
    UiDatasets,
    build_criteria_table,
    build_decision_distribution,
    build_group_scores_table,
    build_metric_cards,
    build_source_distribution,
    dataframe_to_records,
    filter_ranking,
    get_application_row,
    load_ui_datasets,
    rename_ranking_columns_for_display,
    series_to_dict,
)

FRONTEND_ROOT = Path(__file__).resolve().parent.parent / "frontend"
FRONTEND_STATIC_DIR = FRONTEND_ROOT / "static"
FRONTEND_TEMPLATES_DIR = FRONTEND_ROOT / "templates"


app = FastAPI(
    title="AI-система цифровой экспертизы проектов",
    description="API для цифровой экспертизы, скоринга и ранжирования проектных заявок.",
    version=__version__,
)


app.mount("/static", StaticFiles(directory=FRONTEND_STATIC_DIR), name="static")


@lru_cache(maxsize=1)
def get_ui_datasets() -> UiDatasets:
    """Загружает и кэширует датасеты интерфейса.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        UiDatasets: Набор таблиц для API пользовательского интерфейса.
    """

    return load_ui_datasets()


@app.get("/")
def index() -> FileResponse:
    """Возвращает главную страницу JavaScript-интерфейса.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        FileResponse: HTML-файл пользовательского интерфейса.
    """

    return FileResponse(FRONTEND_TEMPLATES_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    """Проверяет доступность backend API.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        dict[str, str]: Статус backend API и версия приложения.
    """

    return {"status": "ok", "version": __version__}


@app.get("/api/filters")
def filters() -> dict[str, object]:
    """Возвращает доступные значения фильтров интерфейса.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        dict[str, object]: Значения источников, групп решений и диапазона баллов.
    """

    datasets = get_ui_datasets()
    ranking = datasets.ranking
    return {
        "source_types": sorted(
            ranking["source_type"].dropna().unique().tolist()
        ),
        "decision_groups": sorted(
            ranking["decision_group"].dropna().unique().tolist()
        ),
        "score_min": float(ranking["final_dss_score"].min()),
        "score_max": float(ranking["final_dss_score"].max()),
        "dataset_views": dataframe_to_records(datasets.dataset_views),
    }


@app.get("/api/overview")
def overview(dataset_view: str = "all") -> dict[str, object]:
    """Возвращает сводные показатели DSS-экспертизы.

    Args:
        dataset_view: Ключ режима данных интерфейса.

    Returns:
        dict[str, object]: Карточки показателей, распределения и сводка.
    """

    datasets = get_ui_datasets()
    try:
        filtered_ranking = filter_ranking(
            datasets.ranking, dataset_view=dataset_view
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    active_view_rows = datasets.dataset_views.loc[
        datasets.dataset_views["key"] == dataset_view
    ]
    if active_view_rows.empty:
        raise HTTPException(
            status_code=400, detail="Неизвестный режим данных."
        )
    active_view = active_view_rows.iloc[0]
    return {
        "metrics": build_metric_cards(filtered_ranking),
        "decision_distribution": dataframe_to_records(
            build_decision_distribution(filtered_ranking)
        ),
        "source_distribution": dataframe_to_records(
            build_source_distribution(filtered_ranking)
        ),
        "summary": dataframe_to_records(datasets.summary),
        "active_view": series_to_dict(active_view),
    }


@app.get("/api/ranking")
def ranking(
    dataset_view: str = "all",
    source_type: list[str] | None = Query(default=None),
    decision_group: list[str] | None = Query(default=None),
    min_score: float | None = Query(default=None, ge=0, le=10),
    max_score: float | None = Query(default=None, ge=0, le=10),
    search: str = "",
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, object]:
    """Возвращает отфильтрованный рейтинг заявок.

    Args:
        dataset_view: Ключ режима данных интерфейса.
        source_type: Список типов источников.
        decision_group: Список групп управленческого решения.
        min_score: Нижняя граница DSS-балла.
        max_score: Верхняя граница DSS-балла.
        search: Строка поиска по названию проекта.
        limit: Максимальное количество строк в ответе.

    Returns:
        dict[str, object]: Количество найденных заявок и строки рейтинга.
    """

    datasets = get_ui_datasets()
    score_range = None
    if min_score is not None or max_score is not None:
        lower_bound = 0.0 if min_score is None else min_score
        upper_bound = 10.0 if max_score is None else max_score
        score_range = (lower_bound, upper_bound)

    try:
        filtered = filter_ranking(
            datasets.ranking,
            dataset_view=dataset_view,
            source_types=source_type,
            decision_groups=decision_group,
            score_range=score_range,
            search_query=search,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    display = rename_ranking_columns_for_display(filtered.head(limit))
    return {
        "total": int(len(filtered)),
        "rows": dataframe_to_records(display),
    }


@app.get("/api/applications/{application_id}")
def application_detail(application_id: int) -> dict[str, object]:
    """Возвращает карточку выбранной заявки и детализацию оценок.

    Args:
        application_id: Идентификатор заявки.

    Returns:
        dict[str, object]: Карточка заявки, групповые баллы и критерии.

    Raises:
        HTTPException: Если заявка не найдена.
    """

    datasets = get_ui_datasets()
    try:
        application_row = get_application_row(datasets.ranking, application_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    return {
        "application": series_to_dict(application_row),
        "group_scores": dataframe_to_records(
            build_group_scores_table(application_row)
        ),
        "criteria": dataframe_to_records(
            build_criteria_table(datasets.criteria_scores, application_id)
        ),
    }


def main() -> None:
    """Запускает локальный backend-сервер.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция запускает сервер и не возвращает значение.
    """

    import uvicorn

    uvicorn.run(
        "ai_project_expertise.backend.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
