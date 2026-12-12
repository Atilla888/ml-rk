# Digital Patient Twins: синтетические пациенты и модель риска ИБС

RK2, Machine Learning II, проект 4.

**Тезис:** синтетические пациенты приватны, только если бесполезны.
**Данные:** [UCI Heart Disease](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data), 920 пациентов из 4 клиник, публичные и анонимизированные.

## Структура

```
data/                         исходные и очищенные данные, train/test, синтетика
notebooks/01_clustering       этап 1: подгруппы пациентов
notebooks/02_generative       этап 2: VAE и WGAN-GP, TSTR, приватность
notebooks/03_fairness_privacy этап 3: справедливость, атака на членство
notebooks/04_drift_monitoring этап 4: симуляция дрейфа (PSI, KS)
src/features.py               кодировка пациента
src/train.py                  обучение модели + MLflow + архив версий
src/drift.py                  PSI, KS-тест, отчёт о дрейфе
app/main.py                   FastAPI: /health, /predict
tests/                        pytest: API, валидация, дрейф
models/                       текущая модель, meta.json, эталон для дрейфа, archive/
reports/                      графики, Model Card
```

## Запуск

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# ноутбуки по порядку: каждый читает данные, сохранённые предыдущим
cd notebooks
for nb in 01_clustering 02_generative 03_fairness_privacy 04_drift_monitoring; do
  jupyter nbconvert --to notebook --execute --inplace $nb.ipynb
done
cd ..

# обучение модели (результаты пишутся в MLflow: ./mlruns)
python -m src.train

# API
uvicorn app.main:app --reload            # документация: http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"age":58,"sex":"Male","cp":"asymptomatic","trestbps":140,"chol":260,"fbs":false,"restecg":"normal","thalch":120,"exang":true,"oldpeak":2.0}'

# тесты и линтер
pytest -q
ruff check src app tests

# Docker
docker build -t heart-risk-api .
docker run -p 8000:8000 heart-risk-api

# проверка дрейфа на новой партии пациентов (CSV с age, trestbps, chol, thalch, oldpeak, score)
python -m src.drift new_batch.csv
```

CI (`.github/workflows/ci.yml`): ruff → pytest → docker build + запрос к `/health`.

## Мониторинг

- Основной сигнал — PSI выхода модели (вероятности) на партии пациентов против эталона train. Тревога, если PSI > 0.2. Метки для этого не нужны.
- PSI и KS-тест по признакам (`python -m src.drift`) показывают, какой признак сдвинулся.
- В симуляции (ноутбук 04) тревога по выходу модели срабатывает на месяце 5.0 ± 0.7, когда доля пациентов Switzerland и VA в партии около 63% (в train их 33%).
- Внешняя проверка (ноутбук 04, ячейка 5): модель, обученная только на Cleveland и Hungary, даёт AUC 0.892 [0.845; 0.934] на своих клиниках и 0.737 [0.656; 0.809] на Switzerland и VA.

## План отката

Каждый запуск `python -m src.train` копирует текущую модель в `models/archive/model_<версия>.joblib` вместе с `meta_<версия>.json`. Версия видна в `/health` и в каждом ответе `/predict`.

**Когда откатываться:** новая модель хуже прошлой по AUC или по разнице TPR между мужчинами и женщинами (метрики есть в `meta.json` и MLflow), либо после выката PSI выхода модели > 0.2 на том же потоке пациентов.

**Как откатиться:**
1. Найти прошлую версию: `ls models/archive/` или сравнить запуски в MLflow.
2. Вернуть её:
   ```bash
   cp models/archive/model_<версия>.joblib models/model.joblib
   cp models/archive/meta_<версия>.json models/meta.json
   ```
3. Пересобрать и перезапустить контейнер. Либо, если образы помечены версиями, запустить предыдущий образ: `docker run -p 8000:8000 heart-risk-api:<прошлая версия>`.
4. Проверить, что `/health` показывает нужную версию, а тесты проходят (`pytest -q`).

Если причина в данных (например, холестерин пришёл нулями), откат модели не поможет. Сначала нужно исправить входные данные.

## Ограничения

См. `reports/model_card.md`. Это учебная модель, не диагноз.
