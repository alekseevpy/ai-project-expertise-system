"""Пайплайн DSS-ранжирования по выбранной supervised-модели."""

from __future__ import annotations

import pandas as pd

from ai_project_expertise.config import PATHS, ensure_runtime_dirs
from ai_project_expertise.ml.grant_dss import build_grant_dss_outputs


def main() -> None:
    """Строит DSS-рейтинг и сохраняет артефакты.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        None: Функция сохраняет DSS-таблицы.
    """

    ensure_runtime_dirs()
    processed_dir = PATHS.data.processed_grant_platform
    predictions = pd.read_csv(processed_dir / "model_predictions_criteria.csv")
    selected_model = pd.read_csv(processed_dir / "selected_model.csv").loc[
        0, "selected_model"
    ]
    outputs = build_grant_dss_outputs(
        predictions, selected_model, processed_dir
    )
    print("DSS-рейтинг построен.")
    print("Выбранная модель:", selected_model)
    print(outputs["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
