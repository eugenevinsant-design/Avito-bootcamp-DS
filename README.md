# Avito DS Bootcamp — Ranking FINAL PRO

End-to-end ML-система ранжирования объявлений в поисковой выдаче. Проект объединяет классический Learning-to-Rank, Data Intelligence, NLP, временные кодировки, CatBoost, LightGBM и Ranking Transformer.

## Результаты предыдущего обучения

| Валидационный день | pCTR | FINAL PRO |
|---|---:|---:|
| 2 | 0.281075 | 0.308205 |
| 3 | 0.262061 | 0.295250 |
| 4 | 0.263564 | 0.299291 |

Прирост на дне 4 относительно pCTR: 13.55%. Первый запуск дал 0.299357. Это исторические результаты до реорганизации репозитория, а не новые измерения. GPU CatBoost не гарантирует побайтовой воспроизводимости. День 4 ранее использовался в исследованиях и не является независимым holdout. Доверительный интервал прироста над контрольным CatBoost включает ноль. Результат скрытого теста Stepik не установлен.

## Архитектура

Исходный набор: 3 241 272 обучающих и 979 632 тестовых кандидатов. До 192 признаков: текстовая релевантность, BM25, TF-IDF, контекст выдачи, история действий, характеристики объявлений и purged Target Encoding.

```mermaid
flowchart TD
    A[Raw CSV datasets] --> B[Schema checks and daily partitions]
    B --> C[Base and lexical features]
    C --> D[Temporal encodings]
    B --> E[Data Intelligence features]
    D --> F[Temporal folds]
    E --> F
    F --> G[CatBoost and LightGBM]
    F --> H[Ranking Transformer]
    G --> I[Rank normalization and ensemble]
    H --> I
    I --> J[NDCG validation and test inference]
    J --> K[Stepik submission]
```

### Девять вариантов моделей

| Модель | Назначение |
|---|---|
| reference | Контрольный CatBoost PairLogit |
| v8_ref | LightGBM normalized gain |
| transformer_ref | Listwise Ranking Transformer |
| cat_full | CatBoost с расширенными признаками |
| cat_robust | CatBoost с устойчивыми признаками |
| cat_nohist | CatBoost без чувствительной истории |
| gain_recent | LightGBM с весами давности |
| lambda_robust | LightGBM LambdaRank |
| actions | Классификация действий и контактов |

Исторические веса ансамбля: reference 42.1875%, cat_robust 25%, v8_ref 18.75%, transformer_ref 14.0625%. При новом обучении веса вычисляются заново.

## Валидация

| Fold | Train days | Validation days |
|---|---|---|
| d2 | 0 | 2 |
| d3 | 0–1 | 3 |
| d4 | 0–2 | 4 |
| test | 0–4 | 8–12 |

IDF обучается на разрешённых train-днях. Target Encoding использует метки только из допустимых дней не позднее d−2. Веса ансамбля подбираются на d2/d3. День 4 используется для описательной оценки.

NDCG@10: линейные gains 0, 1, 3; discount log2(rank+1); при равных score применяется лексикографический item_id. В среднее включаются только выдачи с положительным IDCG.

## Структура репозитория

```text
src/          Общие признаки, метрики, модели и ML pipeline
experiments/  Исторические версии V2–V12
notebooks/    Два Jupyter Notebook для EDA
scripts/      EDA CLI и упаковщик Stepik
tests/        Unit и integration tests
docs/         Историческая документация
data/         Локальные исходные датасеты (не публикуются)
artifacts/    Локальные модели, кеш и результаты (не публикуются)
run_final.py  Главная точка входа
```

## Установка

Python 3.13.2 использовался для локального тестирования. Рекомендуется отдельное виртуальное окружение.

```bash
python -m venv .venv
python -m pip install -r requirements-dev.txt
```

Перед установкой активируйте созданное окружение. Для GPU используйте подходящую сборку PyTorch и совместимый драйвер NVIDIA. LightGBM в основном пайплайне работает на CPU; контрольный CatBoost также использует CPU.

## Данные и запуск

Поместите официальные train.csv.gz, test.csv.gz и sample_submission.csv в data/. Допускается внешний каталог через --data. Данные не входят в Git.

Быстрая валидация на полных поисковых группах:

```bash
python -u run_final.py --data data --device cpu --sample-groups 1000 --iter-scale 0.1 --validate-only
```

Полное обучение и подготовка submission:

```bash
python -u run_final.py --data data --device auto
```

Для Windows при проблемах сохранения модели используйте путь без кириллицы. Результаты сохраняются в artifacts/final_pro_results/<hash>/. Кеш зависит от исходных данных, кода и настроек. Старые артефакты до рефакторинга автоматически не переиспользуются.

## Exploratory Data Analysis

- notebooks/deep_eda.ipynb — глубокий анализ распределений, пропусков, drift, NDCG, Recall, oracle, bootstrap.
- notebooks/eda_ranking.ipynb — схема данных, математические проверки метрики, диагностика потенциальных утечек и проверка упаковки.
- scripts/deep_eda.py — исходный CLI-вариант глубокого EDA.

Откройте notebook из корня проекта через VS Code или Jupyter. Для deep_eda установите SAMPLE_GROUPS=1000 для пробного анализа. Notebook хранятся без результатов выполнения и требуют локальных датасетов.

## Тестирование

```bash
python -m pytest -m "not integration"
python -m pytest -m integration -v
```

Unit-тесты проверяют метрики, лексические признаки, временные ограничения Target Encoding, схему моделей и формат Stepik. Интеграционный тест предназначен для проверки полного пайплайна на синтетических данных, а не для оценки качества модели на реальном соревновании.

## Исторические эксперименты

V2–V4 сохранены для истории исследований и не являются основной точкой входа. Их прежние результаты и протоколы валидации не следует смешивать с FINAL PRO. Для V5–V12 доступен legacy runner:

```bash
python -m experiments.legacy_run --classic --data data --sample-groups 1000
```

V9/V11 требуют отсутствующего в репозитории neural_text.py и не заявляются как воспроизводимые. Дополнительные исторические сведения находятся в docs/.

Автор решения: Eugene Vinsant.
