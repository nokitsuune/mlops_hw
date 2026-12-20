## Задача и данные

Регрессия: прогноз цены объявления price по характеристикам жилья

Числовые признаки: latitude, longitude, accommodates, bathrooms, bedrooms, beds, minimum_nights
Категориальные признаки: neighbourhood_cleansed, property_type, room_type
listing_id и snapshot_date не используются

Точные дубликаты удаляются, данные делятся по listing_id через GroupShuffleSplit: 80% объявлений в train и 20% в test, random_state=42
Все снимки одного объявления попадают только в одну выборку

Числовые пропуски заполняются медианой, категориальные - модой, затем применяется OneHotEncoder
Предобработка обучается только на train, неизвестные категории допускаются при предсказании

Метрики на test:

| Модель | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| RandomForest | 110.18 | 417.48 | -0.1068 |
| Медиана train | 150.19 | 404.54 | -0.0392 |

У модели ниже MAE, но выше RMSE относительно baseline

## Настройка S3

Создать в корне проекта файл .env и подставить ключи

```dotenv
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
```

## Запуск через Docker Compose

Из корня проекта с заполненным .env выполнить:

```bash
docker compose up --build
```

train читает S3, обучает Pipeline, выводит метрики, сохраняет /models/model.pkl в volume model_data и завершается с кодом 0



Проверка во втором терминале:

```bash
docker compose ps -a
curl --fail http://127.0.0.1:8000/health
```

У train должен быть статус Exited (0), у api — Up и healthy
Остановка с сохранением модели:

```bash
docker compose down
```

## Локальный запуск

Python 3.10

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebooks.txt
```



Для запуска обучения и API без Docker:

```bash
python -m ml_project.train
python -m uvicorn ml_project.api:app --host 127.0.0.1 --port 8000
```


## Пример запроса


```bash
curl --fail http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records":[{
    "latitude":52.37,
    "longitude":4.89,
    "accommodates":2,
    "bathrooms":1,
    "bedrooms":1,
    "beds":1,
    "minimum_nights":2,
    "neighbourhood_cleansed":"Centrum-West",
    "property_type":"Entire rental unit",
    "room_type":"Entire home/apt"
  }]}'
```

Формат ответа, числовое значение зависит от модели:

```json
{"predictions":[123.45]}
```


## MLflow

После настройки S3 и установки зависимостей выполнить все ячейки [03_mlflow.ipynb](notebooks/03_mlflow.ipynb)

Ноутбук сравнивает два варианта RandomForest на одном разбиении по listing_id и сохраняет параметры, метрики и обученные Pipeline в artifacts/mlruns

## Тесты

```bash
pip install -r requirements-tests.txt
pytest
```

## Streamlit

```bash
pip install -r requirements-streamlit.txt
streamlit run app.py
```

В examples лежат два CSV по 200 прогнозов на тестовых данных за 21 марта и 17 сентября 2026 года. Приложение открывает их без S3 и API

Для сравнения своих выборок загрузите базовый и новый CSV в боковой панели. Одна строка соответствует одному прогнозу, столбец prediction выбирается автоматически
