# Avito DS Bootcamp — Ranking FINAL PRO

Решение задачи ранжирования объявлений в рамках DS Bootcamp Classic ML + LLM. Цель — максимизировать NDCG@10 внутри поисковой выдачи на основе исторических действий покупателей.

## Результаты

Повторное локальное обучение на исходных данных:

| Валидационный день | pCTR | FINAL PRO |
|---|---:|---:|
| 2 | 0.281075 | 0.308205 |
| 3 | 0.262061 | 0.295250 |
| 4 | 0.263564 | 0.299291 |

На первом запуске день 4: 0.299357. Повторный запуск: 0.299291 (+13,55% относительно pCTR). GPU-обучение CatBoost не гарантирует побайтовой воспроизводимости. Метрика скрытого теста Stepik не указана; день 4 ранее использовался в исследованиях и не является независимым holdout. Доверительный интервал прироста над контрольным CatBoost включает ноль.

## Архитектура

- 3 241 272 обучающих и 979 632 тестовых объявлений.
- До 192 признаков: текстовое совпадение, цена, возраст объявления, pCTR, контекст выдачи, история просмотров и временные кодировки.
- Девять обучаемых вариантов; финальный ансамбль из четырёх моделей.

| Модель | Вес |
|---|---:|
| CatBoost Reference | 42.1875% |
| CatBoost Robust GPU | 25% |
| LightGBM V8 Robust | 18.75% |
| Ranking Transformer | 14.0625% |

Временная валидация: обучение на днях 0 → проверка 2; 0–1 → 3; 0–2 → 4. Между обучением и валидацией оставлен день разрыва. IDF обучается на разрешённых обучающих днях, target encoding использует только допустимое прошлое. Веса ансамбля подбираются на днях 2 и 3. Финальное обучение — дни 0–4, тест — 8–12.

NDCG@10 рассчитывается с линейными весами target (0, 1, 3), скидкой log2(rank + 1), лексикографическим разрешением равенства score по item_id и усреднением только по выдачам с положительными действиями.

## Воспроизведение

1. Получите официальные файлы соревнования и поместите в корень репозитория: `train.csv.gz`, `test.csv.gz`, `sample_submission.csv`. Исходные данные и тестовые прогнозы не публикуются.
2. Установите зависимости в отдельном Python-окружении:

```bash
python -m pip install -r ranking_final_pro/requirements-classic.txt
python -m pip install torch notebook ipykernel matplotlib
```

Для CUDA установите подходящую сборку PyTorch. LightGBM и контрольный CatBoost работают на CPU. Новые CatBoost-модели используют GPU при наличии совместимого устройства.

3. Из корня репозитория выполните:

```bash
python -u ranking_final_pro/run_final.py --data . --device auto
```

Для Windows предпочтителен путь без кириллицы. Если LightGBM не может записать модель, используйте обходной способ, проверенный при локальном обучении:

```powershell
python -u -c "import sys, runpy, lightgbm as lgb; from pathlib import Path; lgb.Booster.save_model = lambda self, filename, *a, **kw: (Path(filename).write_bytes(self.model_to_string(*a, **kw).encode('utf-8')), self)[1]; sys.path.insert(0, str(Path('ranking_final_pro').resolve())); runpy.run_path('ranking_final_pro/run_final.py', run_name='__main__')" --data . --device auto
```

Быстрая проверка на подвыборке без submission:

```bash
python -u ranking_final_pro/run_final.py --data . --device cpu --sample-groups 1000 --iter-scale 0.1 --validate-only
```

## Выходные файлы

В `final_pro_results/<hash>/` автоматически создаются `metrics.csv`, `ensemble.json`, модели, `submission_final_pro.csv` и `submission-final-pro-top10.txt` (официальная упаковка для Stepik). Повторный запуск с теми же параметрами использует завершённые результаты из кеша.

## Исследование данных

Ноутбук `deep_eda.ipynb` предназначен для анализа распределений, пропусков, сдвига Train/Test, ранжирования, Recall и bootstrap. Открывайте через Jupyter или VS Code, из корня проекта. Полный EDA требует исходных датасетов; для пробного запуска установите SAMPLE_GROUPS = 1000.

## Исходный код

- `ranking_final_pro/run_final.py` — обучение, валидация, ансамбль и прогноз.
- `ranking_final_pro/features.py`, `pro_features.py` — признаки.
- `ranking_final_pro/models.py`, `pro_transformer.py` — модели.
- `ranking_final_pro/pack_submission.py` — упаковка ответа.
- `ranking_final_pro/README_RU.md` — дополнительное описание.

Автор решения: Eugene Vinsant.
