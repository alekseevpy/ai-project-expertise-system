"""Точка запуска web-интерфейса цифровой экспертизы.

Модуль оставлен как удобная команда запуска frontend-части. Сам интерфейс
реализован на HTML, CSS и JavaScript, а данные получает через FastAPI backend.
"""

from __future__ import annotations


def main() -> None:
    """Запускает web-интерфейс через FastAPI backend.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция передает управление backend-приложению.
    """

    from ai_project_expertise.backend.app import main as run_backend

    run_backend()


if __name__ == "__main__":
    main()
