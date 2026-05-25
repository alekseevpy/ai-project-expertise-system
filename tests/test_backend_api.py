"""Тесты FastAPI backend и JSON API пользовательского интерфейса."""

from __future__ import annotations

from fastapi.testclient import TestClient

from ai_project_expertise.backend.app import app, get_ui_datasets


def test_health_endpoint_returns_version() -> None:
    """Проверяет endpoint состояния backend.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_frontend_index_is_served() -> None:
    """Проверяет выдачу главной страницы JS-интерфейса.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    client = TestClient(app)
    response = client.get("/")

    assert response.status_code == 200
    assert "Рейтинг проектных заявок" in response.text


def test_overview_and_filters_endpoints_return_data() -> None:
    """Проверяет API сводки и фильтров интерфейса.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    get_ui_datasets.cache_clear()
    client = TestClient(app)

    filters_response = client.get("/api/filters")
    overview_response = client.get("/api/overview")

    assert filters_response.status_code == 200
    assert overview_response.status_code == 200
    assert "real" in filters_response.json()["source_types"]
    assert len(filters_response.json()["dataset_views"]) == 5
    assert int(overview_response.json()["metrics"]["Заявок"]) > 0
    assert overview_response.json()["active_view"]["key"] == "all"


def test_ranking_and_application_detail_endpoints_return_rows() -> None:
    """Проверяет API рейтинга и карточки заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    client = TestClient(app)
    ranking_response = client.get(
        "/api/ranking",
        params={
            "dataset_view": "test",
            "source_type": "real",
            "decision_group": "Высокий приоритет",
            "limit": 3,
        },
    )

    assert ranking_response.status_code == 200
    ranking_payload = ranking_response.json()
    assert ranking_payload["total"] >= 1
    application_id = ranking_payload["rows"][0]["application_id"]

    detail_response = client.get(f"/api/applications/{application_id}")
    detail_payload = detail_response.json()

    assert detail_response.status_code == 200
    assert detail_payload["application"]["application_id"] == application_id
    assert detail_payload["application"]["split"] == "test"
    assert len(detail_payload["group_scores"]) == 6
    assert len(detail_payload["criteria"]) == 28


def test_application_detail_returns_404_for_unknown_id() -> None:
    """Проверяет ошибку для несуществующей заявки.

    Args:
        None: Тест не принимает аргументы.

    Returns:
        None: Тест выполняет проверку утверждением.
    """

    client = TestClient(app)
    response = client.get("/api/applications/999999")

    assert response.status_code == 404
