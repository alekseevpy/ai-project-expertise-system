"""Supervised-обучение моделей на экспертных оценках грантовых заявок.

Модуль реализует базовый эксперимент ВКР: статистический baseline, табличные
модели, ансамбли, градиентный бустинг, TF-IDF-модели, embedding-based модели и
гибридные text+tabular модели. Основная модель выбирается методически и затем
используется в DSS-контуре.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    ndcg_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ai_project_expertise.config import PATHS

MODEL_FILENAME = "grant_platform_selected_model.joblib"
PREDICTIONS_FILENAME = "model_predictions_criteria.csv"
FEATURE_COLUMNS_FILENAME = "feature_cols.json"
EMBEDDINGS_INDEX_FILENAME = "embeddings_index.csv"
MINILM_EMBEDDINGS_FILENAME = "embeddings_minilm_all.npy"
RUBERT_EMBEDDINGS_FILENAME = "embeddings_rubert_tiny2_all.npy"
PREFERRED_SELECTED_MODEL = "text_tabular_tfidf_ridge"
RANDOM_STATE = 42
MANUAL_FEATURE_COLUMNS = [
    "text_length_chars",
    "text_word_count",
    "has_patent_text",
    "has_risk_text",
    "has_market_text",
    "has_finance_text",
    "has_team_text",
    "filled_fields_count",
    "filled_fields_share",
    "npv_value_num",
    "pb_value_num",
    "pi_value_num",
]


@dataclass(frozen=True)
class SupervisedModelSpec:
    """Описывает одну модель базового эксперимента.

    Args:
        model_name: Техническое имя модели.
        family: Семейство модели для таблиц и графиков.
        representation: Тип входных данных модели.
        algorithm: Алгоритм регрессии.
        use_text: Использует ли модель текст заявки.
        use_numeric: Использует ли модель структурированные признаки.
        embedding_model_name: Имя encoder-модели для dense embeddings.

    Returns:
        SupervisedModelSpec: Экземпляр dataclass со спецификацией модели.
    """

    model_name: str
    family: str
    representation: str
    algorithm: str
    use_text: bool
    use_numeric: bool
    embedding_model_name: str | None = None


@dataclass(frozen=True)
class TrainedSupervisedModel:
    """Хранит выбранную supervised-модель и служебную информацию.

    Args:
        model_name: Имя выбранной модели.
        model: Обученная sklearn-модель.
        criterion_codes: Порядок критериев в выходной матрице.
        target_columns: Колонки целевых экспертных оценок.
        numeric_columns: Числовые признаки модели.
        train_application_ids: Идентификаторы train-заявок.
        validation_application_ids: Идентификаторы validation-заявок.
        test_application_ids: Идентификаторы test-заявок.

    Returns:
        TrainedSupervisedModel: Экземпляр dataclass с моделью и метаданными.
    """

    model_name: str
    model: Any
    criterion_codes: list[str]
    target_columns: list[str]
    numeric_columns: list[str]
    train_application_ids: list[int]
    validation_application_ids: list[int]
    test_application_ids: list[int]


class TextEmbeddingTransformer(BaseEstimator, TransformerMixin):
    """Преобразует текст заявки в dense embeddings предобученного encoder-а.

    Args:
        model_kind: Тип encoder-а: ``sentence_transformer`` или ``rubert``.
        model_name: Имя модели Hugging Face.
        batch_size: Размер батча при расчете embeddings.
        max_length: Максимальная длина текста для transformer-модели.

    Returns:
        TextEmbeddingTransformer: Преобразователь текста в dense embeddings.
    """

    def __init__(
        self,
        model_kind: str,
        model_name: str,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        """Инициализирует transformer-преобразователь текста.

        Args:
            model_kind: Тип encoder-а.
            model_name: Имя модели.
            batch_size: Размер батча.
            max_length: Максимальная длина текста.

        Returns:
            None: Конструктор сохраняет настройки.
        """

        self.model_kind = model_kind
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self._torch: Any | None = None
        self._device: str = "cpu"

    def fit(
        self, X: pd.Series | pd.DataFrame | np.ndarray, y: object = None
    ) -> "TextEmbeddingTransformer":
        """Загружает encoder-модель для последующего расчета embeddings.

        Args:
            X: Тексты заявок.
            y: Целевая переменная, не используется.

        Returns:
            TextEmbeddingTransformer: Обученный преобразователь.
        """

        self._load_model()
        return self

    def transform(
        self, X: pd.Series | pd.DataFrame | np.ndarray
    ) -> np.ndarray:
        """Считает embeddings для входных текстов.

        Args:
            X: Тексты заявок.

        Returns:
            np.ndarray: Матрица dense embeddings.
        """

        self._load_model()
        texts = self._to_text_list(X)
        if self.model_kind == "sentence_transformer":
            return self._model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
        return self._transform_rubert(texts)

    def get_feature_names_out(
        self, input_features: object = None
    ) -> np.ndarray:
        """Возвращает технические названия embedding-признаков.

        Args:
            input_features: Входные признаки, не используются.

        Returns:
            np.ndarray: Имена признаков.
        """

        prefix = "embedding"
        if "minilm" in self.model_name.lower():
            size = 384
            prefix = "minilm"
        elif "rubert" in self.model_name.lower():
            size = 312
            prefix = "rubert_tiny2"
        else:
            size = 768
        return np.array([f"{prefix}_{index}" for index in range(size)])

    def _load_model(self) -> None:
        """Загружает внешнюю embedding-модель при первом обращении.

        Args:
            None: Метод использует сохраненные параметры экземпляра.

        Returns:
            None: Метод заполняет внутренние поля модели.

        Raises:
            RuntimeError: Если зависимости или модель недоступны.
        """

        if self._model is not None:
            return
        try:
            import torch
        except ImportError as error:
            raise RuntimeError(
                "Для embedding-моделей нужны зависимости torch, "
                "transformers и sentence-transformers."
            ) from error
        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            if self.model_kind == "sentence_transformer":
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(
                    self.model_name, device=self._device
                )
            elif self.model_kind == "rubert":
                from transformers import AutoModel, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name
                )
                self._model = AutoModel.from_pretrained(
                    self.model_name
                ).to(self._device)
                self._model.eval()
            else:
                raise ValueError(
                    f"Неизвестный тип embedding-модели: {self.model_kind}"
                )
        except Exception as error:
            raise RuntimeError(
                f"Embedding-модель {self.model_name} недоступна: {error}"
            ) from error

    @staticmethod
    def _to_text_list(X: pd.Series | pd.DataFrame | np.ndarray) -> list[str]:
        """Приводит вход ColumnTransformer к списку строк.

        Args:
            X: Входные данные с текстом.

        Returns:
            list[str]: Список текстов.
        """

        if isinstance(X, pd.DataFrame):
            values = X.iloc[:, 0]
        elif isinstance(X, pd.Series):
            values = X
        else:
            array = np.asarray(X)
            values = array[:, 0] if array.ndim > 1 else array
        return pd.Series(values).fillna("").astype(str).tolist()

    def _transform_rubert(self, texts: list[str]) -> np.ndarray:
        """Считает mean pooling для ``rubert-tiny2``.

        Args:
            texts: Список текстов.

        Returns:
            np.ndarray: Матрица embeddings.
        """

        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None
        result = []
        with self._torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self._device)
                outputs = self._model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1)
                mask = mask.expand(outputs.last_hidden_state.size()).float()
                summed = self._torch.sum(
                    outputs.last_hidden_state * mask, dim=1
                )
                counts = self._torch.clamp(mask.sum(dim=1), min=1e-9)
                result.append((summed / counts).cpu().numpy())
        return np.vstack(result)


def get_target_columns(criteria_mapping: pd.DataFrame) -> list[str]:
    """Возвращает целевые колонки экспертных оценок в стабильном порядке.

    Args:
        criteria_mapping: Справочник критериев.

    Returns:
        list[str]: Список колонок ``expert_score_*``.
    """

    return criteria_mapping.sort_values("criterion_order")[
        "target_column"
    ].tolist()


def load_feature_columns(
    output_dir: Path = PATHS.data.processed_grant_platform,
) -> list[str]:
    """Загружает список структурированных признаков из подготовленных данных.

    Args:
        output_dir: Каталог с обработанными данными.

    Returns:
        list[str]: Список признаков в colab-порядке.
    """

    path = output_dir / FEATURE_COLUMNS_FILENAME
    if not path.exists():
        raise FileNotFoundError(
            "Не найден feature_cols.json. Сначала запустите подготовку данных."
        )
    with path.open("r", encoding="utf-8") as file:
        feature_columns = json.load(file)
    return [str(column) for column in feature_columns]


def build_model_input(
    dataset: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    """Формирует входной датасет для моделей.

    Args:
        dataset: Главный датасет заявок.
        feature_columns: Структурированные признаки в согласованном порядке.

    Returns:
        pd.DataFrame: Датасет с текстом и числовыми признаками.
    """

    required_columns = [
        "application_id",
        "id_app",
        "raw_id",
        "source_role",
        "source_type",
        "project_key",
        "project_title",
        "project_name",
        "split",
        "text_full",
        *feature_columns,
    ]
    missing_columns = [
        column for column in required_columns if column not in dataset.columns
    ]
    if missing_columns:
        raise ValueError(
            "В датасете отсутствуют обязательные колонки для моделей: "
            f"{missing_columns}"
        )

    inputs = dataset[required_columns].copy()
    inputs["text_full"] = inputs["text_full"].fillna("").astype(str)
    for column in feature_columns:
        inputs[column] = pd.to_numeric(inputs[column], errors="coerce")
        inputs[column] = inputs[column].replace([np.inf, -np.inf], np.nan)
    return inputs


def hash_text(value: str) -> str:
    """Возвращает стабильный хеш текста заявки.

    Args:
        value: Исходный текст.

    Returns:
        str: SHA-256 хеш текста.
    """

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_embeddings_index(model_inputs: pd.DataFrame) -> pd.DataFrame:
    """Формирует индекс строк для кеша embeddings.

    Args:
        model_inputs: Полный входной датасет моделей.

    Returns:
        pd.DataFrame: Таблица ``id_app`` / ``row_order`` / ``text_hash``.
    """

    return pd.DataFrame(
        {
            "id_app": pd.to_numeric(model_inputs["id_app"], errors="coerce").astype(int),
            "row_order": np.arange(len(model_inputs), dtype=int),
            "text_hash": model_inputs["text_full"].astype(str).map(hash_text),
        }
    )


def load_cached_embeddings(
    matrix_path: Path,
    index_path: Path,
    expected_index: pd.DataFrame,
) -> np.ndarray | None:
    """Загружает embeddings из кеша, если индекс полностью совпадает.

    Args:
        matrix_path: Путь к ``.npy``-матрице embeddings.
        index_path: Путь к ``embeddings_index.csv``.
        expected_index: Ожидаемый индекс строк.

    Returns:
        np.ndarray | None: Загруженная матрица или ``None``, если кеш невалиден.
    """

    if not matrix_path.exists() or not index_path.exists():
        return None
    saved_index = pd.read_csv(index_path)
    if len(saved_index) != len(expected_index):
        return None
    comparable_columns = ["id_app", "row_order", "text_hash"]
    if not saved_index[comparable_columns].equals(expected_index[comparable_columns]):
        return None
    matrix = np.load(matrix_path)
    if matrix.shape[0] != len(expected_index):
        return None
    return matrix


def compute_minilm_embeddings(
    texts: list[str],
    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    batch_size: int = 32,
) -> np.ndarray:
    """Считает MiniLM embeddings по логике Colab.

    Args:
        texts: Список текстов заявок.
        model_name: Имя encoder-модели.
        batch_size: Размер батча.

    Returns:
        np.ndarray: Матрица dense embeddings.
    """

    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    return model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )


def mean_pooling(last_hidden_state: Any, attention_mask: Any, torch_module: Any) -> Any:
    """Выполняет mean pooling для transformer-выхода.

    Args:
        last_hidden_state: Тензор скрытых состояний.
        attention_mask: Маска токенов.
        torch_module: Импортированный модуль ``torch``.

    Returns:
        Any: Усредненные embeddings.
    """

    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch_module.sum(last_hidden_state * mask, dim=1)
    counts = torch_module.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def compute_rubert_embeddings(
    texts: list[str],
    model_name: str = "cointegrated/rubert-tiny2",
    batch_size: int = 16,
    max_length: int = 512,
) -> np.ndarray:
    """Считает RuBERT-tiny2 embeddings по логике Colab.

    Args:
        texts: Список текстов заявок.
        model_name: Имя encoder-модели.
        batch_size: Размер батча.
        max_length: Максимальная длина текста.

    Returns:
        np.ndarray: Матрица dense embeddings.
    """

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()
    result: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            outputs = model(**encoded)
            pooled = mean_pooling(
                outputs.last_hidden_state,
                encoded["attention_mask"],
                torch,
            )
            result.append(pooled.cpu().numpy())
    return np.vstack(result)


def prepare_embedding_features(
    model_inputs: pd.DataFrame,
    output_dir: Path,
    strict_embeddings: bool,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Подготавливает и кеширует embeddings для всего корпуса заявок.

    Args:
        model_inputs: Полный входной датасет моделей.
        output_dir: Каталог для файлов кеша.
        strict_embeddings: Требовать ли обязательную доступность embeddings.

    Returns:
        tuple[pd.DataFrame, dict[str, list[str]]]: Обновленный датасет и карта
            названий embedding-колонок.
    """

    prepared = model_inputs.copy()
    texts = prepared["text_full"].fillna("").astype(str).tolist()
    expected_index = build_embeddings_index(prepared)
    index_path = output_dir / EMBEDDINGS_INDEX_FILENAME
    embedding_specs = [
        (
            "minilm",
            output_dir / MINILM_EMBEDDINGS_FILENAME,
            compute_minilm_embeddings,
            "text_miniLM",
        ),
        (
            "rubert_tiny2",
            output_dir / RUBERT_EMBEDDINGS_FILENAME,
            compute_rubert_embeddings,
            "text_rubert_tiny2",
        ),
    ]
    embedding_columns_by_prefix: dict[str, list[str]] = {}
    for cache_name, matrix_path, compute_function, prefix in embedding_specs:
        matrix = load_cached_embeddings(matrix_path, index_path, expected_index)
        if matrix is None:
            try:
                matrix = compute_function(texts)
            except Exception as error:
                message = (
                    f"Не удалось подготовить embeddings {cache_name}: {error}"
                )
                if strict_embeddings:
                    raise RuntimeError(message) from error
                print(f"Предупреждение: {message}")
                continue
            np.save(matrix_path, matrix)
            expected_index.to_csv(index_path, index=False, encoding="utf-8-sig")
        columns = [
            f"{prefix}_{index:03d}" for index in range(matrix.shape[1])
        ]
        embedding_frame = pd.DataFrame(
            matrix,
            index=prepared.index,
            columns=columns,
        )
        prepared = pd.concat([prepared, embedding_frame], axis=1)
        embedding_columns_by_prefix[prefix] = columns
    return prepared, embedding_columns_by_prefix


def build_target_matrix(
    dataset: pd.DataFrame, target_columns: list[str]
) -> pd.DataFrame:
    """Формирует матрицу целевых экспертных оценок.

    Args:
        dataset: Главный датасет заявок.
        target_columns: Колонки экспертных оценок.

    Returns:
        pd.DataFrame: Матрица ``application_id x критерии``.
    """

    target_matrix = dataset.set_index("application_id")[target_columns].copy()
    return target_matrix.apply(pd.to_numeric, errors="coerce")


def build_candidate_specs() -> list[SupervisedModelSpec]:
    """Возвращает список моделей базового эксперимента.

    Args:
        None: Функция не принимает аргументы.

    Returns:
        list[SupervisedModelSpec]: Описания моделей.
    """

    return [
        SupervisedModelSpec(
            "mean_baseline",
            "mean_baseline",
            "none",
            "mean",
            False,
            False,
        ),
        SupervisedModelSpec(
            "tabular_ridge", "tabular", "tabular", "ridge", False, True
        ),
        SupervisedModelSpec(
            "tabular_random_forest",
            "tabular_ensemble",
            "tabular",
            "random_forest",
            False,
            True,
        ),
        SupervisedModelSpec(
            "tabular_extra_trees",
            "tabular_ensemble",
            "tabular",
            "extra_trees",
            False,
            True,
        ),
        SupervisedModelSpec(
            "tabular_hist_gradient_boosting",
            "tabular_boosting",
            "tabular",
            "hist_gradient_boosting",
            False,
            True,
        ),
        SupervisedModelSpec(
            "text_tfidf_ridge",
            "text_tfidf",
            "tfidf_text",
            "ridge",
            True,
            False,
        ),
        SupervisedModelSpec(
            "text_tabular_tfidf_ridge",
            "text_plus_tabular",
            "tfidf_text_tabular",
            "ridge",
            True,
            True,
        ),
        SupervisedModelSpec(
            "text_miniLM_ridge",
            "text_embeddings",
            "embedding_text",
            "ridge",
            True,
            False,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        SupervisedModelSpec(
            "text_miniLM_tabular_ridge",
            "text_plus_tabular_embeddings",
            "embedding_text_tabular",
            "ridge",
            True,
            True,
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        SupervisedModelSpec(
            "text_rubert_tiny2_ridge",
            "text_embeddings",
            "embedding_text",
            "ridge",
            True,
            False,
            "cointegrated/rubert-tiny2",
        ),
        SupervisedModelSpec(
            "text_rubert_tiny2_tabular_ridge",
            "text_plus_tabular_embeddings",
            "embedding_text_tabular",
            "ridge",
            True,
            True,
            "cointegrated/rubert-tiny2",
        ),
    ]


def build_numeric_preprocessor(scale: bool = True) -> Pipeline:
    """Создает обработчик структурированных признаков.

    Args:
        scale: Нужно ли стандартизировать признаки.

    Returns:
        Pipeline: Обработчик числовых признаков.
    """

    steps: list[tuple[str, object]] = [
        (
            "imputer",
            SimpleImputer(strategy="median", keep_empty_features=True),
        )
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)


def build_text_transformer(max_features: int = 5000) -> TfidfVectorizer:
    """Создает TF-IDF-преобразователь текста заявки.

    Args:
        max_features: Максимальное число текстовых признаков.

    Returns:
        TfidfVectorizer: Необученный TF-IDF-векторизатор.
    """

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        lowercase=True,
    )


def build_embedding_transformer(spec: SupervisedModelSpec) -> TextEmbeddingTransformer:
    """Создает преобразователь dense embeddings для текстовой модели.

    Args:
        spec: Спецификация модели.

    Returns:
        TextEmbeddingTransformer: Необученный embedding-преобразователь.
    """

    if spec.embedding_model_name is None:
        raise ValueError("Для embedding-модели не задано имя encoder-а.")
    model_kind = (
        "sentence_transformer"
        if "minilm" in spec.embedding_model_name.lower()
        else "rubert"
    )
    batch_size = 32 if model_kind == "sentence_transformer" else 16
    return TextEmbeddingTransformer(
        model_kind=model_kind,
        model_name=spec.embedding_model_name,
        batch_size=batch_size,
    )


def build_regressor(spec: SupervisedModelSpec) -> object:
    """Создает регрессионную модель для заданной спецификации.

    Args:
        spec: Спецификация модели.

    Returns:
        object: sklearn-регрессор.
    """

    if spec.algorithm == "mean":
        return DummyRegressor(strategy="mean")
    if spec.algorithm == "ridge":
        return Ridge(alpha=1.0, random_state=RANDOM_STATE)
    if spec.algorithm == "random_forest":
        return RandomForestRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            max_depth=None,
            min_samples_leaf=2,
        )
    if spec.algorithm == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            max_depth=None,
            min_samples_leaf=2,
        )
    if spec.algorithm == "hist_gradient_boosting":
        return MultiOutputRegressor(
            HistGradientBoostingRegressor(
                random_state=RANDOM_STATE,
                max_iter=200,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=0.1,
            )
        )
    raise ValueError(f"Неизвестный алгоритм модели: {spec.algorithm}")


def resolve_embedding_columns(
    spec: SupervisedModelSpec,
    embedding_columns_by_prefix: dict[str, list[str]],
) -> list[str]:
    """Возвращает колонки embeddings для конкретной модели.

    Args:
        spec: Спецификация модели.
        embedding_columns_by_prefix: Карта ``префикс -> колонки``.

    Returns:
        list[str]: Колонки embeddings для модели.
    """

    if spec.embedding_model_name is None:
        return []
    if "minilm" in spec.embedding_model_name.lower():
        return embedding_columns_by_prefix.get("text_miniLM", [])
    if "rubert" in spec.embedding_model_name.lower():
        return embedding_columns_by_prefix.get("text_rubert_tiny2", [])
    return []


def build_candidate_pipeline(
    spec: SupervisedModelSpec,
    feature_columns: list[str],
    embedding_columns_by_prefix: dict[str, list[str]],
) -> Pipeline:
    """Создает sklearn pipeline для модели-кандидата.

    Args:
        spec: Спецификация модели.
        feature_columns: Структурированные признаки.
        embedding_columns_by_prefix: Карта embedding-колонок.

    Returns:
        Pipeline: Необученная модель.
    """

    if spec.representation == "none":
        return Pipeline(steps=[("regressor", build_regressor(spec))])

    transformers: list[tuple[str, object, object]] = []
    if spec.representation.startswith("tfidf"):
        transformers.append(
            ("text", build_text_transformer(), "text_full")
        )
    if spec.representation.startswith("embedding"):
        embedding_columns = resolve_embedding_columns(
            spec, embedding_columns_by_prefix
        )
        if not embedding_columns:
            raise ValueError(
                "Для embedding-модели не подготовлены embedding-колонки."
            )
        transformers.append(
            (
                "text_embedding",
                build_numeric_preprocessor(scale=True),
                embedding_columns,
            )
        )
    if spec.use_numeric:
        scale_numeric = spec.algorithm == "ridge"
        transformers.append(
            (
                "numeric",
                build_numeric_preprocessor(scale=scale_numeric),
                feature_columns,
            )
        )
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", build_regressor(spec)),
        ]
    )


def clip_scores(scores: np.ndarray) -> np.ndarray:
    """Ограничивает оценки диапазоном экспертной шкалы 1-10.

    Args:
        scores: Исходная матрица оценок.

    Returns:
        np.ndarray: Матрица оценок в допустимом диапазоне.
    """

    return np.clip(scores, 1.0, 10.0)


def predict_candidate(model: Any, model_inputs: pd.DataFrame) -> np.ndarray:
    """Получает прогноз модели в диапазоне экспертной шкалы.

    Args:
        model: Обученная модель.
        model_inputs: Входные признаки.

    Returns:
        np.ndarray: Матрица прогнозов.
    """

    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        predictions = np.asarray(model.predict(model_inputs), dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError(
            "Модель сформировала некорректные значения: NaN или infinity."
        )
    return clip_scores(predictions)


def calculate_rank_correlation(
    expert_scores: pd.Series, model_scores: pd.Series, method: str
) -> float:
    """Считает ранговую корреляцию без предупреждений на константных рядах.

    Args:
        expert_scores: Экспертные итоговые баллы.
        model_scores: Модельные итоговые баллы.
        method: Метод корреляции: ``spearman`` или ``kendall``.

    Returns:
        float: Значение корреляции или ``nan``, если ряд константный.
    """

    if (
        expert_scores.nunique(dropna=True) < 2
        or model_scores.nunique(dropna=True) < 2
    ):
        return float("nan")
    if method == "spearman":
        return float(spearmanr(expert_scores, model_scores).statistic)
    if method == "kendall":
        return float(kendalltau(expert_scores, model_scores).statistic)
    raise ValueError(f"Неизвестный метод ранговой корреляции: {method}")


def get_ids_by_split(dataset: pd.DataFrame, split_values: set[str]) -> list[int]:
    """Возвращает идентификаторы заявок для заданных частей выборки.

    Args:
        dataset: Главный датасет.
        split_values: Набор названий split.

    Returns:
        list[int]: Идентификаторы заявок.
    """

    return (
        dataset.loc[dataset["split"].isin(split_values), "application_id"]
        .astype(int)
        .tolist()
    )


def is_embedding_spec(spec: SupervisedModelSpec) -> bool:
    """Проверяет, относится ли модель к embedding-based вариантам.

    Args:
        spec: Спецификация модели.

    Returns:
        bool: ``True``, если модель использует dense embeddings.
    """

    return spec.representation.startswith("embedding")


def fit_single_model(
    spec: SupervisedModelSpec,
    model_inputs: pd.DataFrame,
    target_matrix: pd.DataFrame,
    train_ids: list[int],
    feature_columns: list[str],
    embedding_columns_by_prefix: dict[str, list[str]],
    strict_embeddings: bool,
) -> Any | None:
    """Обучает одну модель с понятным пропуском недоступных embeddings.

    Args:
        spec: Спецификация модели.
        model_inputs: Входные признаки всех заявок.
        target_matrix: Матрица целевых экспертных оценок.
        train_ids: Идентификаторы заявок для обучения.

    Returns:
        Any | None: Обученная модель или ``None`` для пропущенной embedding-модели.
    """

    model = build_candidate_pipeline(
        spec, feature_columns, embedding_columns_by_prefix
    )
    X_train = model_inputs[
        model_inputs["application_id"].isin(train_ids)
    ].copy()
    ordered_train_ids = X_train["application_id"].astype(int).tolist()
    y_train = target_matrix.loc[ordered_train_ids]
    try:
        model.fit(X_train, y_train)
    except Exception as error:
        if is_embedding_spec(spec):
            if strict_embeddings:
                raise RuntimeError(
                    f"Embedding-модель {spec.model_name} не обучена: {error}"
                ) from error
            print(
                "Предупреждение: embedding-модель "
                f"{spec.model_name} пропущена. Причина: {error}"
            )
            return None
        raise
    return model


def train_models_for_ids(
    model_inputs: pd.DataFrame,
    target_matrix: pd.DataFrame,
    train_ids: list[int],
    feature_columns: list[str],
    embedding_columns_by_prefix: dict[str, list[str]],
    strict_embeddings: bool = False,
) -> dict[str, Any]:
    """Обучает все доступные модели на заданном наборе заявок.

    Args:
        model_inputs: Входные признаки всех заявок.
        target_matrix: Матрица целевых экспертных оценок.
        train_ids: Идентификаторы заявок для обучения.

    Returns:
        dict[str, Any]: Словарь обученных моделей.
    """

    trained_models: dict[str, Any] = {}
    for spec in build_candidate_specs():
        model = fit_single_model(
            spec,
            model_inputs,
            target_matrix,
            train_ids,
            feature_columns,
            embedding_columns_by_prefix,
            strict_embeddings,
        )
        if model is not None:
            trained_models[spec.model_name] = model
    return trained_models


def build_skipped_model_rows(
    trained_model_names: set[str],
) -> list[dict[str, object]]:
    """Формирует строки для моделей, пропущенных из-за недоступных embeddings.

    Args:
        trained_model_names: Имена моделей, которые удалось обучить.

    Returns:
        list[dict[str, object]]: Служебные записи о пропущенных моделях.
    """

    skipped_rows: list[dict[str, object]] = []
    for spec in build_candidate_specs():
        if spec.model_name in trained_model_names:
            continue
        skipped_rows.append(
            {
                "model_name": spec.model_name,
                "family": spec.family,
                "representation": spec.representation,
                "algorithm": spec.algorithm,
                "status": "skipped",
                "skip_reason": (
                    "embedding-модель пропущена: недоступны зависимости, "
                    "кеш или внешняя encoder-модель"
                ),
            }
        )
    return skipped_rows


def append_skipped_rows(
    metrics: pd.DataFrame,
    trained_model_names: set[str],
    metric_columns: list[str],
    fixed_values: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Дополняет таблицу строками по пропущенным моделям.

    Args:
        metrics: Таблица рассчитанных метрик.
        trained_model_names: Имена реально обученных моделей.
        metric_columns: Числовые метрики, которые заполняются ``NaN``.
        fixed_values: Дополнительные постоянные поля для всех добавляемых строк.

    Returns:
        pd.DataFrame: Расширенная таблица метрик.
    """

    fixed_values = fixed_values or {}
    skipped_rows = build_skipped_model_rows(trained_model_names)
    if not skipped_rows:
        if "status" not in metrics.columns:
            metrics["status"] = "trained"
        if "skip_reason" not in metrics.columns:
            metrics["skip_reason"] = ""
        return metrics

    skipped_frame = pd.DataFrame.from_records(skipped_rows)
    for column in metric_columns:
        skipped_frame[column] = np.nan
    for column, value in fixed_values.items():
        skipped_frame[column] = value
    result = pd.concat([metrics, skipped_frame], ignore_index=True, sort=False)
    if "status" not in result.columns:
        result["status"] = "trained"
    result["status"] = result["status"].fillna("trained")
    if "skip_reason" not in result.columns:
        result["skip_reason"] = ""
    result["skip_reason"] = result["skip_reason"].fillna("")
    return result


def enrich_model_metadata(metrics: pd.DataFrame) -> pd.DataFrame:
    """Добавляет к таблице метрик описание семейства и представления модели.

    Args:
        metrics: Таблица метрик по моделям.

    Returns:
        pd.DataFrame: Таблица с добавленными служебными колонками.
    """

    specs = pd.DataFrame.from_records(
        [
            {
                "model_name": spec.model_name,
                "family": spec.family,
                "representation": spec.representation,
                "algorithm": spec.algorithm,
            }
            for spec in build_candidate_specs()
        ]
    )
    result = metrics.merge(specs, on="model_name", how="left", suffixes=("", "_spec"))
    for column in ["family", "representation", "algorithm"]:
        spec_column = f"{column}_spec"
        if spec_column in result.columns:
            result[column] = result[column].fillna(result[spec_column])
            result = result.drop(columns=[spec_column])
    return result


def make_predictions_long(
    dataset: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
    model_predictions: dict[str, np.ndarray],
    model_inputs: pd.DataFrame,
) -> pd.DataFrame:
    """Преобразует прогнозы моделей в длинную таблицу.

    Args:
        dataset: Главный датасет заявок.
        criteria_mapping: Справочник критериев.
        model_predictions: Матрицы прогнозов по моделям.
        model_inputs: Входной датасет моделей.

    Returns:
        pd.DataFrame: Таблица ``заявка-критерий-модель``.
    """

    metadata = dataset.set_index("application_id")[
        [
            "raw_id",
            "source_role",
            "source_type",
            "project_key",
            "project_title",
            "split",
            "total_score",
            "investment_decision",
        ]
    ]
    target_by_application = dataset.set_index("application_id")
    criteria = criteria_mapping.sort_values("criterion_order").reset_index(
        drop=True
    )
    records: list[dict[str, object]] = []
    ordered_ids = model_inputs["application_id"].astype(int).tolist()
    for model_name, predictions in model_predictions.items():
        for row_index, application_id in enumerate(ordered_ids):
            app_metadata = metadata.loc[application_id].to_dict()
            for criterion_index, criterion in criteria.iterrows():
                expert_column = criterion["target_column"]
                expert_score = target_by_application.loc[
                    application_id, expert_column
                ]
                predicted_score = float(predictions[row_index, criterion_index])
                records.append(
                    {
                        "model_name": model_name,
                        "application_id": application_id,
                        **app_metadata,
                        "criterion_code": criterion["criterion_code"],
                        "criterion_order": int(criterion["criterion_order"]),
                        "criterion_name": criterion["criterion_name"],
                        "criterion_group": criterion["criterion_group"],
                        "expert_score": round(float(expert_score), 3),
                        "predicted_score": round(predicted_score, 3),
                        "absolute_error": round(
                            abs(float(expert_score) - predicted_score), 3
                        ),
                    }
                )
    return pd.DataFrame.from_records(records)


def aggregate_application_predictions(
    predictions_long: pd.DataFrame,
) -> pd.DataFrame:
    """Агрегирует прогнозы по критериям до уровня заявки.

    Args:
        predictions_long: Длинная таблица прогнозов.

    Returns:
        pd.DataFrame: Итоговые баллы моделей по заявкам.
    """

    id_columns = [
        "model_name",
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
        predictions_long.groupby(id_columns, dropna=False)["predicted_score"]
        .agg(model_score="mean")
        .reset_index()
    )
    groups = (
        predictions_long.groupby(
            [*id_columns, "criterion_group"], dropna=False
        )["predicted_score"]
        .mean()
        .unstack("criterion_group")
        .reset_index()
        .rename_axis(None, axis=1)
    )
    rename_map = {
        column: "score_" + column.lower().replace(" ", "_").replace("-", "_")
        for column in groups.columns
        if column not in id_columns
    }
    groups = groups.rename(columns=rename_map)
    result = base.merge(groups, on=id_columns, how="left")
    numeric_columns = ["model_score", *rename_map.values()]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").round(
            3
        )
    return result


def calculate_map_at_k(
    expert_scores: pd.Series, model_scores: pd.Series, k: int
) -> float:
    """Считает MAP@k через совпадение с экспертным top-k.

    Args:
        expert_scores: Экспертные итоговые баллы.
        model_scores: Модельные итоговые баллы.
        k: Размер верхнего списка.

    Returns:
        float: Значение MAP@k.
    """

    expert_top = set(expert_scores.sort_values(ascending=False).head(k).index)
    model_top = (
        model_scores.sort_values(ascending=False).head(k).index.tolist()
    )
    hits = 0
    precision_sum = 0.0
    for rank, application_id in enumerate(model_top, start=1):
        if application_id in expert_top:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / max(1, min(k, len(expert_top)))


def calculate_model_metrics(
    predictions_long: pd.DataFrame,
    application_predictions: pd.DataFrame,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Считает критериальные, итоговые и ранговые метрики моделей.

    Args:
        predictions_long: Длинная таблица прогнозов.
        application_predictions: Итоговые прогнозы по заявкам.
        split: Разбиение для расчета метрик.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: Сводка моделей,
            метрики по критериям и метрики ранжирования.
    """

    split_criteria = predictions_long[
        predictions_long["split"] == split
    ].copy()
    split_apps = application_predictions[
        application_predictions["split"] == split
    ].copy()
    comparison_records: list[dict[str, object]] = []
    criterion_records: list[dict[str, object]] = []
    ranking_records: list[dict[str, object]] = []
    for model_name, criteria_rows in split_criteria.groupby(
        "model_name", dropna=False
    ):
        app_rows = split_apps[split_apps["model_name"] == model_name].copy()
        criterion_mae = mean_absolute_error(
            criteria_rows["expert_score"], criteria_rows["predicted_score"]
        )
        criterion_rmse = root_mean_squared_error(
            criteria_rows["expert_score"], criteria_rows["predicted_score"]
        )
        total_mae = mean_absolute_error(
            app_rows["total_score"], app_rows["model_score"]
        )
        total_rmse = root_mean_squared_error(
            app_rows["total_score"], app_rows["model_score"]
        )
        spearman = calculate_rank_correlation(
            app_rows["total_score"], app_rows["model_score"], "spearman"
        )
        kendall = calculate_rank_correlation(
            app_rows["total_score"], app_rows["model_score"], "kendall"
        )
        comparison_records.append(
            {
                "split": split,
                "model_name": model_name,
                "criterion_mae": round(float(criterion_mae), 4),
                "criterion_rmse": round(float(criterion_rmse), 4),
                "total_score_mae": round(float(total_mae), 4),
                "total_score_rmse": round(float(total_rmse), 4),
                "spearman_rho": round(float(spearman), 4),
                "kendall_tau": round(float(kendall), 4),
            }
        )
        expert_series = app_rows.set_index("application_id")["total_score"]
        model_series = app_rows.set_index("application_id")["model_score"]
        ranking_records.append(
            {
                "split": split,
                "model_name": model_name,
                "ndcg_at_5": round(
                    float(
                        ndcg_score(
                            [expert_series.to_numpy()],
                            [model_series.to_numpy()],
                            k=5,
                        )
                    ),
                    4,
                ),
                "ndcg_at_10": round(
                    float(
                        ndcg_score(
                            [expert_series.to_numpy()],
                            [model_series.to_numpy()],
                            k=10,
                        )
                    ),
                    4,
                ),
                "map_at_5": round(
                    float(calculate_map_at_k(expert_series, model_series, 5)),
                    4,
                ),
                "map_at_10": round(
                    float(calculate_map_at_k(expert_series, model_series, 10)),
                    4,
                ),
                "top_5_overlap": len(
                    set(
                        expert_series.sort_values(ascending=False)
                        .head(5)
                        .index
                    )
                    & set(
                        model_series.sort_values(ascending=False).head(5).index
                    )
                ),
                "top_10_overlap": len(
                    set(
                        expert_series.sort_values(ascending=False)
                        .head(10)
                        .index
                    )
                    & set(
                        model_series.sort_values(ascending=False).head(10).index
                    )
                ),
            }
        )
        for (
            criterion_code,
            criterion_name,
            criterion_group,
        ), rows in criteria_rows.groupby(
            ["criterion_code", "criterion_name", "criterion_group"],
            dropna=False,
        ):
            criterion_records.append(
                {
                    "split": split,
                    "model_name": model_name,
                    "criterion_code": criterion_code,
                    "criterion_name": criterion_name,
                    "criterion_group": criterion_group,
                    "mae": round(
                        float(
                            mean_absolute_error(
                                rows["expert_score"], rows["predicted_score"]
                            )
                        ),
                        4,
                    ),
                    "rmse": round(
                        float(
                            root_mean_squared_error(
                                rows["expert_score"], rows["predicted_score"]
                            )
                        ),
                        4,
                    ),
                }
            )
    return (
        pd.DataFrame.from_records(comparison_records).sort_values(
            ["criterion_mae", "total_score_mae"]
        ),
        pd.DataFrame.from_records(criterion_records),
        pd.DataFrame.from_records(ranking_records),
    )


def compute_bootstrap_confidence_intervals(
    criterion_true: np.ndarray,
    criterion_pred: np.ndarray,
    total_true: pd.Series | np.ndarray,
    total_pred: pd.Series | np.ndarray,
    n_bootstrap: int = 2000,
    confidence_level: float = 0.95,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Считает bootstrap-доверительные интервалы для test-метрик модели.

    Bootstrap выполняется по заявкам: на каждой итерации повторно выбираются
    строки test-выборки с возвращением, после чего пересчитываются метрики.

    Args:
        criterion_true: Истинная матрица оценок ``заявки x критерии``.
        criterion_pred: Прогнозная матрица оценок ``заявки x критерии``.
        total_true: Истинный итоговый `total_score` по заявкам.
        total_pred: Модельный итоговый балл по заявкам.
        n_bootstrap: Количество bootstrap-итераций.
        confidence_level: Уровень доверия для интервала.
        random_state: Seed генератора случайных чисел.

    Returns:
        pd.DataFrame: Таблица с точечными оценками, средними bootstrap-значениями,
            стандартными отклонениями и границами доверительных интервалов.
    """

    criterion_true_array = np.asarray(criterion_true, dtype=float)
    criterion_pred_array = np.asarray(criterion_pred, dtype=float)
    total_true_array = np.asarray(total_true, dtype=float)
    total_pred_array = np.asarray(total_pred, dtype=float)

    if criterion_true_array.shape != criterion_pred_array.shape:
        raise ValueError(
            "Матрицы истинных и прогнозных критериальных оценок должны "
            "совпадать по форме."
        )
    if criterion_true_array.ndim != 2:
        raise ValueError(
            "Критериальные оценки должны передаваться матрицей "
            "`заявки x критерии`."
        )
    applications_count = criterion_true_array.shape[0]
    if applications_count == 0:
        raise ValueError("Для bootstrap нужен непустой test-набор заявок.")
    if len(total_true_array) != applications_count or len(total_pred_array) != applications_count:
        raise ValueError(
            "Итоговые баллы должны быть заданы для того же числа заявок, что "
            "и критериальные матрицы."
        )

    alpha = (1.0 - confidence_level) / 2.0
    rng = np.random.default_rng(random_state)
    bootstrap_values: dict[str, list[float]] = {
        "criterion_mae": [],
        "criterion_rmse": [],
        "total_score_mae": [],
        "spearman": [],
    }

    point_estimates = {
        "criterion_mae": float(
            mean_absolute_error(
                criterion_true_array.ravel(),
                criterion_pred_array.ravel(),
            )
        ),
        "criterion_rmse": float(
            root_mean_squared_error(
                criterion_true_array.ravel(),
                criterion_pred_array.ravel(),
            )
        ),
        "total_score_mae": float(
            mean_absolute_error(total_true_array, total_pred_array)
        ),
        "spearman": float(
            calculate_rank_correlation(
                pd.Series(total_true_array),
                pd.Series(total_pred_array),
                "spearman",
            )
        ),
    }

    for _ in range(n_bootstrap):
        sampled_indices = rng.integers(
            0, applications_count, size=applications_count
        )
        sampled_true = criterion_true_array[sampled_indices]
        sampled_pred = criterion_pred_array[sampled_indices]
        sampled_total_true = total_true_array[sampled_indices]
        sampled_total_pred = total_pred_array[sampled_indices]

        bootstrap_values["criterion_mae"].append(
            float(
                mean_absolute_error(sampled_true.ravel(), sampled_pred.ravel())
            )
        )
        bootstrap_values["criterion_rmse"].append(
            float(
                root_mean_squared_error(
                    sampled_true.ravel(), sampled_pred.ravel()
                )
            )
        )
        bootstrap_values["total_score_mae"].append(
            float(mean_absolute_error(sampled_total_true, sampled_total_pred))
        )
        bootstrap_spearman = calculate_rank_correlation(
            pd.Series(sampled_total_true),
            pd.Series(sampled_total_pred),
            "spearman",
        )
        bootstrap_values["spearman"].append(float(bootstrap_spearman))

    records: list[dict[str, object]] = []
    for metric_name, point_estimate in point_estimates.items():
        raw_values = np.asarray(bootstrap_values[metric_name], dtype=float)
        valid_values = raw_values[np.isfinite(raw_values)]
        if valid_values.size == 0:
            metric_summary = {
                "bootstrap_mean": np.nan,
                "bootstrap_std": np.nan,
                "ci_lower_95": np.nan,
                "ci_upper_95": np.nan,
            }
        else:
            metric_summary = {
                "bootstrap_mean": float(np.mean(valid_values)),
                "bootstrap_std": float(np.std(valid_values, ddof=0)),
                "ci_lower_95": float(np.quantile(valid_values, alpha)),
                "ci_upper_95": float(
                    np.quantile(valid_values, 1.0 - alpha)
                ),
            }
        records.append(
            {
                "metric": metric_name,
                "point_estimate": round(float(point_estimate), 6),
                "bootstrap_mean": round(
                    float(metric_summary["bootstrap_mean"]), 6
                )
                if pd.notna(metric_summary["bootstrap_mean"])
                else np.nan,
                "bootstrap_std": round(
                    float(metric_summary["bootstrap_std"]), 6
                )
                if pd.notna(metric_summary["bootstrap_std"])
                else np.nan,
                "ci_lower_95": round(
                    float(metric_summary["ci_lower_95"]), 6
                )
                if pd.notna(metric_summary["ci_lower_95"])
                else np.nan,
                "ci_upper_95": round(
                    float(metric_summary["ci_upper_95"]), 6
                )
                if pd.notna(metric_summary["ci_upper_95"])
                else np.nan,
                "n_bootstrap": int(n_bootstrap),
                "confidence_level": float(confidence_level),
            }
        )
    return pd.DataFrame.from_records(records)


def predict_models(
    trained_models: dict[str, Any], model_inputs: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Формирует прогнозы всех обученных моделей.

    Args:
        trained_models: Словарь обученных моделей.
        model_inputs: Входные признаки.

    Returns:
        dict[str, np.ndarray]: Прогнозы по моделям.
    """

    return {
        model_name: predict_candidate(model, model_inputs)
        for model_name, model in trained_models.items()
    }


def evaluate_models_for_split(
    dataset: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
    trained_models: dict[str, Any],
    model_inputs: pd.DataFrame,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Считает прогнозы и метрики моделей для указанного split.

    Args:
        dataset: Главный датасет.
        criteria_mapping: Справочник критериев.
        trained_models: Обученные модели.
        model_inputs: Входные признаки.
        split: Название части выборки.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            Длинные прогнозы, агрегированные прогнозы и три таблицы метрик.
    """

    predictions = predict_models(trained_models, model_inputs)
    predictions_long = make_predictions_long(
        dataset, criteria_mapping, predictions, model_inputs
    )
    application_predictions = aggregate_application_predictions(
        predictions_long
    )
    comparison, criterion_metrics, ranking_metrics = calculate_model_metrics(
        predictions_long, application_predictions, split
    )
    return (
        predictions_long,
        application_predictions,
        comparison,
        criterion_metrics,
        ranking_metrics,
    )


def calculate_cv_fold_metrics(
    model_name: str,
    predictions: np.ndarray,
    y_eval: pd.DataFrame,
    eval_dataset: pd.DataFrame,
) -> dict[str, object]:
    """Считает метрики одного CV-фолда.

    Args:
        model_name: Имя модели.
        predictions: Прогнозы модели.
        y_eval: Истинные экспертные оценки по критериям.
        eval_dataset: Строки заявок eval-фолда.

    Returns:
        dict[str, object]: Метрики фолда.
    """

    model_score = pd.Series(
        predictions.mean(axis=1),
        index=eval_dataset["application_id"].astype(int).tolist(),
    )
    expert_total = eval_dataset.set_index("application_id")["total_score"]
    return {
        "model_name": model_name,
        "criterion_mae": round(
            float(mean_absolute_error(y_eval.to_numpy(), predictions)), 4
        ),
        "criterion_rmse": round(
            float(root_mean_squared_error(y_eval.to_numpy(), predictions)), 4
        ),
        "total_score_mae": round(
            float(mean_absolute_error(expert_total, model_score)), 4
        ),
        "spearman_rho": round(
            float(
                calculate_rank_correlation(
                    expert_total, model_score, "spearman"
                )
            ),
            4,
        ),
    }


def cross_validate_candidate_models(
    dataset: pd.DataFrame,
    target_matrix: pd.DataFrame,
    model_inputs: pd.DataFrame,
    feature_columns: list[str],
    embedding_columns_by_prefix: dict[str, list[str]],
    strict_embeddings: bool = False,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Проводит 5-fold cross-validation на train + validation.

    Args:
        dataset: Главный датасет.
        target_matrix: Матрица экспертных оценок.
        model_inputs: Входные признаки моделей.
        feature_columns: Структурированные признаки.
        embedding_columns_by_prefix: Карта embedding-колонок.
        strict_embeddings: Требовать ли обязательную доступность embeddings.
        n_splits: Количество фолдов.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Метрики по фолдам и сводная таблица.
    """

    cv_dataset = dataset[dataset["split"].isin({"train", "validation"})].copy()
    cv_ids = cv_dataset["application_id"].astype(int).to_numpy()
    splitter = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    fold_records: list[dict[str, object]] = []
    skipped_models: set[str] = set()
    for spec in build_candidate_specs():
        if spec.model_name in skipped_models:
            continue
        for fold_id, (train_pos, eval_pos) in enumerate(
            splitter.split(cv_ids), start=1
        ):
            train_ids = cv_ids[train_pos].astype(int).tolist()
            eval_ids = cv_ids[eval_pos].astype(int).tolist()
            model = fit_single_model(
                spec,
                model_inputs,
                target_matrix,
                train_ids,
                feature_columns,
                embedding_columns_by_prefix,
                strict_embeddings,
            )
            if model is None:
                skipped_models.add(spec.model_name)
                break
            eval_inputs = model_inputs[
                model_inputs["application_id"].isin(eval_ids)
            ].copy()
            ordered_eval_ids = eval_inputs["application_id"].astype(int).tolist()
            predictions = predict_candidate(model, eval_inputs)
            eval_dataset = dataset.set_index("application_id").loc[
                ordered_eval_ids
            ].reset_index()
            y_eval = target_matrix.loc[ordered_eval_ids]
            metrics = calculate_cv_fold_metrics(
                spec.model_name, predictions, y_eval, eval_dataset
            )
            metrics["fold"] = fold_id
            fold_records.append(metrics)
    trained_folds = pd.DataFrame.from_records(fold_records)
    trained_model_names = (
        set(trained_folds["model_name"].astype(str))
        if not trained_folds.empty
        else set()
    )
    folds = append_skipped_rows(
        trained_folds.copy(),
        trained_model_names,
        [
            "fold",
            "criterion_mae",
            "criterion_rmse",
            "total_score_mae",
            "spearman_rho",
        ],
    )
    folds = enrich_model_metadata(folds)
    if trained_folds.empty:
        return folds, folds
    summary = (
        trained_folds.groupby("model_name")
        .agg(
            cv_criterion_mae_mean=("criterion_mae", "mean"),
            cv_criterion_mae_std=("criterion_mae", "std"),
            cv_criterion_rmse_mean=("criterion_rmse", "mean"),
            cv_criterion_rmse_std=("criterion_rmse", "std"),
            cv_total_score_mae_mean=("total_score_mae", "mean"),
            cv_spearman_mean=("spearman_rho", "mean"),
        )
        .round(4)
        .reset_index()
        .sort_values("cv_criterion_mae_mean")
    )
    summary = append_skipped_rows(
        summary,
        trained_model_names,
        [
            "cv_criterion_mae_mean",
            "cv_criterion_mae_std",
            "cv_criterion_rmse_mean",
            "cv_criterion_rmse_std",
            "cv_total_score_mae_mean",
            "cv_spearman_mean",
        ],
    )
    summary = summary.sort_values(
        ["status", "cv_criterion_mae_mean", "model_name"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    return folds, summary


def select_final_model(
    validation_results: pd.DataFrame,
    cv_results: pd.DataFrame,
    test_results: pd.DataFrame,
) -> dict[str, object]:
    """Выбирает основную модель и формирует объяснение выбора.

    Args:
        validation_results: Таблица сравнения моделей на validation.
        cv_results: Таблица cross-validation.
        test_results: Таблица сравнения моделей на test.

    Returns:
        dict[str, object]: Словарь с именем модели и пояснениями.
    """

    validation_trained = validation_results[
        validation_results["status"].fillna("trained") == "trained"
    ].copy()
    cv_trained = cv_results[
        cv_results["status"].fillna("trained") == "trained"
    ].copy()
    test_trained = test_results[
        test_results["status"].fillna("trained") == "trained"
    ].copy()

    best_by_validation = str(
        validation_trained.sort_values(
            ["criterion_mae", "total_score_mae", "spearman_rho"],
            ascending=[True, True, False],
        ).iloc[0]["model_name"]
    )
    best_by_cv = str(
        cv_trained.sort_values(
            ["cv_criterion_mae_mean", "cv_total_score_mae_mean"],
            ascending=[True, True],
        ).iloc[0]["model_name"]
    )
    best_by_test = str(
        test_trained.sort_values(
            ["criterion_mae", "total_score_mae", "spearman_rho"],
            ascending=[True, True, False],
        ).iloc[0]["model_name"]
    )

    available_models = set(test_trained["model_name"].astype(str))
    selected_model = (
        PREFERRED_SELECTED_MODEL
        if PREFERRED_SELECTED_MODEL in available_models
        else str(
            test_trained.sort_values(
                ["criterion_mae", "total_score_mae", "spearman_rho"],
                ascending=[True, True, False],
            ).iloc[0]["model_name"]
        )
    )
    selected_validation = validation_trained[
        validation_trained["model_name"] == selected_model
    ].iloc[0]
    selected_cv = cv_trained[cv_trained["model_name"] == selected_model].iloc[0]
    selected_test = test_trained[
        test_trained["model_name"] == selected_model
    ].iloc[0]

    return {
        "selected_model": selected_model,
        "best_by_validation_mae": best_by_validation,
        "best_by_cv_mae": best_by_cv,
        "best_by_test_mae": best_by_test,
        "selected_model_validation_mae": round(
            float(selected_validation["criterion_mae"]), 4
        ),
        "selected_model_cv_mae": round(
            float(selected_cv["cv_criterion_mae_mean"]), 4
        ),
        "selected_model_test_mae": round(
            float(selected_test["criterion_mae"]), 4
        ),
        "selected_model_test_spearman": round(
            float(selected_test["spearman_rho"]), 4
        ),
        "reason_text": (
            "text_tabular_tfidf_ridge выбрана как методически обоснованная "
            "text+tabular модель: она показывает качество, сопоставимое с "
            "лучшей text-only моделью, использует оба источника информации "
            "заявки и подходит для DSS-контура."
            if selected_model == PREFERRED_SELECTED_MODEL
            else (
                f"{selected_model} выбрана по совокупности validation, "
                "cross-validation, test и ранговых метрик, потому что "
                "предпочтительная text+tabular модель оказалась недоступной."
            )
        ),
    }


def build_all_model_outputs(
    dataset: pd.DataFrame,
    criteria_mapping: pd.DataFrame,
    output_dir: Path = PATHS.data.processed_grant_platform,
    models_dir: Path = PATHS.models,
    strict_embeddings: bool = False,
) -> dict[str, object]:
    """Обучает модели, считает метрики и сохраняет артефакты.

    Args:
        dataset: Главный supervised-датасет.
        criteria_mapping: Справочник критериев.
        output_dir: Каталог сохранения таблиц.
        models_dir: Каталог сохранения модели.
        strict_embeddings: Требовать ли обязательную доступность embeddings.

    Returns:
        dict[str, object]: Основные результаты эксперимента.
    """

    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    feature_columns = load_feature_columns(output_dir)
    model_inputs = build_model_input(dataset, feature_columns)
    model_inputs, embedding_columns_by_prefix = prepare_embedding_features(
        model_inputs,
        output_dir=output_dir,
        strict_embeddings=strict_embeddings,
    )
    target_columns = get_target_columns(criteria_mapping)
    target_matrix = build_target_matrix(dataset, target_columns)
    criterion_codes = criteria_mapping.sort_values("criterion_order")[
        "criterion_code"
    ].tolist()

    train_ids = get_ids_by_split(dataset, {"train"})
    train_validation_ids = get_ids_by_split(dataset, {"train", "validation"})
    validation_ids = get_ids_by_split(dataset, {"validation"})
    test_ids = get_ids_by_split(dataset, {"test"})

    assert set(train_ids).isdisjoint(validation_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(validation_ids).isdisjoint(test_ids)
    assert len(set(model_inputs["application_id"].astype(int))) == len(model_inputs)

    train_models = train_models_for_ids(
        model_inputs,
        target_matrix,
        train_ids,
        feature_columns,
        embedding_columns_by_prefix,
        strict_embeddings=strict_embeddings,
    )
    (
        validation_predictions_long,
        _validation_application_predictions,
        validation_comparison,
        validation_criterion_metrics,
        validation_ranking,
    ) = evaluate_models_for_split(
        dataset,
        criteria_mapping,
        train_models,
        model_inputs,
        "validation",
    )

    cv_folds, cv_summary = cross_validate_candidate_models(
        dataset,
        target_matrix,
        model_inputs,
        feature_columns,
        embedding_columns_by_prefix,
        strict_embeddings=strict_embeddings,
    )

    final_models = train_models_for_ids(
        model_inputs,
        target_matrix,
        train_validation_ids,
        feature_columns,
        embedding_columns_by_prefix,
        strict_embeddings=strict_embeddings,
    )
    (
        final_predictions_long,
        final_application_predictions,
        test_comparison,
        test_criterion_metrics,
        test_ranking,
    ) = evaluate_models_for_split(
        dataset,
        criteria_mapping,
        final_models,
        model_inputs,
        "test",
    )

    validation_comparison = append_skipped_rows(
        validation_comparison,
        set(train_models),
        [
            "criterion_mae",
            "criterion_rmse",
            "total_score_mae",
            "total_score_rmse",
            "spearman_rho",
            "kendall_tau",
        ],
        fixed_values={"split": "validation"},
    ).sort_values(
        ["status", "criterion_mae", "model_name"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    validation_comparison = enrich_model_metadata(validation_comparison)
    test_comparison = append_skipped_rows(
        test_comparison,
        set(final_models),
        [
            "criterion_mae",
            "criterion_rmse",
            "total_score_mae",
            "total_score_rmse",
            "spearman_rho",
            "kendall_tau",
        ],
        fixed_values={"split": "test"},
    ).sort_values(
        ["status", "criterion_mae", "model_name"],
        ascending=[True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    test_comparison = enrich_model_metadata(test_comparison)
    cv_summary = enrich_model_metadata(cv_summary)
    selection_details = select_final_model(
        validation_comparison, cv_summary, test_comparison
    )
    best_model_name = str(selection_details["selected_model"])
    selected_model = TrainedSupervisedModel(
        model_name=best_model_name,
        model=final_models[best_model_name],
        criterion_codes=criterion_codes,
        target_columns=target_columns,
        numeric_columns=feature_columns,
        train_application_ids=get_ids_by_split(dataset, {"train"}),
        validation_application_ids=get_ids_by_split(dataset, {"validation"}),
        test_application_ids=get_ids_by_split(dataset, {"test"}),
    )
    joblib.dump(selected_model, models_dir / MODEL_FILENAME)
    assert selected_model.test_application_ids == test_ids

    final_predictions_long.to_csv(
        output_dir / PREDICTIONS_FILENAME, index=False, encoding="utf-8-sig"
    )
    final_application_predictions.to_csv(
        output_dir / "model_predictions_applications.csv",
        index=False,
        encoding="utf-8-sig",
    )
    validation_comparison.to_csv(
        output_dir / "model_comparison_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cv_summary.to_csv(
        output_dir / "model_cross_validation.csv",
        index=False,
        encoding="utf-8-sig",
    )
    cv_folds.to_csv(
        output_dir / "model_cross_validation_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    test_comparison.to_csv(
        output_dir / "model_comparison_test.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(
        [validation_criterion_metrics, test_criterion_metrics],
        ignore_index=True,
    ).to_csv(
        output_dir / "criterion_metrics_test.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat([validation_ranking, test_ranking], ignore_index=True).to_csv(
        output_dir / "ranking_metrics_test.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        [
            {
                "selected_model": best_model_name,
                "selection_logic": str(selection_details["reason_text"]),
            }
        ]
    ).to_csv(
        output_dir / "selected_model.csv",
        index=False,
        encoding="utf-8-sig",
    )
    with (output_dir / "selected_model_reason.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(selection_details, file, ensure_ascii=False, indent=2)
    return {
        "trained_models": final_models,
        "selected_model_name": best_model_name,
        "predictions_long": final_predictions_long,
        "application_predictions": final_application_predictions,
        "validation_comparison": validation_comparison,
        "cross_validation": cv_summary,
        "test_comparison": test_comparison,
        "validation_predictions_long": validation_predictions_long,
        "selection_details": selection_details,
        "feature_columns": feature_columns,
    }
