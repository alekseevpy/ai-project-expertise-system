# Данные проекта

После клонирования репозитория необходимо положить исходные `.xlsx` файлы в каталог `data/raw/`.

Проект ожидает следующую структуру:

```text
data/
  raw/
    grant_platform/
      applications.xlsx
      expert_reviews.xlsx
      review_scores.xlsx
    synthetic/
      applications_50_synthetic.xlsx
      expert_reviews_50_synthetic.xlsx
      review_scores_50_synthetic.xlsx
  processed/
    grant_platform/
```

## Назначение директорий

### `data/raw/grant_platform/`

Основной корпус реальных данных грантовой платформы. Эти файлы обязательны для работы пайплайна.

Сюда нужно положить:

| Файл | Что должно быть внутри |
|---|---|
| `applications.xlsx` | 300 реальных проектных заявок |
| `expert_reviews.xlsx` | 300 итоговых экспертных заключений по заявкам |
| `review_scores.xlsx` | 8400 экспертных оценок по 28 критериальным показателям |

### `data/raw/synthetic/`

Синтетические данные для технического stress test. Эти файлы не участвуют в
обучении, validation и test, а используются только для проверки, что пайплайн
умеет обрабатывать внешний набор заявок в том же формате.

Сюда нужно положить:

| Файл | Что должно быть внутри |
|---|---|
| `applications_50_synthetic.xlsx` | 50 синтетических заявок |
| `expert_reviews_50_synthetic.xlsx` | синтетические итоговые заключения |
| `review_scores_50_synthetic.xlsx` | синтетические оценки по критериям |

Если synthetic stress test не нужен, можно не использовать эти файлы. Однако
для полного воспроизведения всех артефактов проекта их лучше положить в
указанный каталог.

### `data/processed/grant_platform/`

Каталог автоматически заполняется пайплайном. Пользователь вручную ничего сюда не кладет.

Здесь появляются:

| Файл | Назначение |
|---|---|
| `applications_clean.csv` | очищенные реальные заявки |
| `expert_reviews_clean.csv` | очищенные экспертные заключения |
| `review_scores_clean.csv` | очищенные критериальные оценки в long формате |
| `review_scores_wide.csv` | критериальные оценки в wide формате |
| `applications_with_expert_scores.csv` | основной supervised датасет |
| `criteria_mapping.csv` | справочник 28 критериев |
| `feature_cols.json` | список структурированных признаков |
| `split_summary.csv` | сводка по train, validation и test |
| `model_comparison_validation.csv` | метрики моделей на validation |
| `model_cross_validation.csv` | метрики 5 fold cross validation |
| `model_comparison_test.csv` | финальные метрики моделей на test |
| `selected_model.csv` | имя выбранной модели |
| `selected_model_reason.json` | объяснение выбора модели |
| `selected_model_bootstrap_ci.csv` | bootstrap доверительные интервалы выбранной модели |
| `dss_ranking.csv` | итоговый DSS рейтинг |
| `dss_criteria_scores.csv` | критериальные прогнозы выбранной модели |

## Что требуется для основного запуска

Минимально обязательны три файла:

- `data/raw/grant_platform/applications.xlsx`
- `data/raw/grant_platform/expert_reviews.xlsx`
- `data/raw/grant_platform/review_scores.xlsx`

Без них пайплайн не сможет подготовить основной датасет и обучить модели.

## Что требуется для полного запуска со всеми артефактами

Для полного воспроизведения проекта, включая synthetic stress test, должны быть
доступны все шесть файлов:

- `data/raw/grant_platform/applications.xlsx`
- `data/raw/grant_platform/expert_reviews.xlsx`
- `data/raw/grant_platform/review_scores.xlsx`
- `data/raw/synthetic/applications_50_synthetic.xlsx`
- `data/raw/synthetic/expert_reviews_50_synthetic.xlsx`
- `data/raw/synthetic/review_scores_50_synthetic.xlsx`

## Разбиение основного корпуса

После запуска `prepare_grant_platform_data` основной корпус автоматически
делится так:

| Набор | Заявок | Назначение |
|---|---:|---|
| `train` | 210 | обучение моделей |
| `validation` | 45 | выбор основной модели |
| `test` | 45 | финальная независимая проверка |

## Команды, после которых появятся обработанные данные

```bash
python -m ai_project_expertise.pipelines.prepare_grant_platform_data
python -m ai_project_expertise.pipelines.train_models --strict-embeddings
python -m ai_project_expertise.pipelines.run_dss
python -m ai_project_expertise.pipelines.build_reports
```

После этих команд каталог `data/processed/grant_platform/` будет заполнен
актуальными CSV артефактами проекта.
