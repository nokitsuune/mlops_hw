# Прогноз цены жилья

Модель предсказывает цену объявления по району, координатам и характеристикам жилья. Данные из listings.csv загружаются через boto3 из Yandex Object Storage

В notebooks лежат обучение (01), сохранение sklearn Pipeline (02) и сравнение экспериментов MLflow (03). В ml_project находятся подготовка данных, обучение и FastAPI

## S3 и Docker

Для обучения нужен доступ на чтение CSV. В корне проекта создайте .env со своими ключами

```dotenv
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
AWS_DEFAULT_REGION=ru-central1
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
```

```bash
docker compose up --build
```

Сервис train сохраняет model.pkl в общий том model_data. После завершения обучения api загружает модель на порту 8000

Пример запроса во втором терминале

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"latitude":52.37,"longitude":4.89,"accommodates":2,
    "bathrooms":1,"bedrooms":1,"beds":1,"minimum_nights":2,
    "neighbourhood_cleansed":"Centrum-West",
    "property_type":"Entire rental unit","room_type":"Entire home/apt"}]}'
```

## Ноутбуки и MLflow

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements-notebooks.txt
```

[03_mlflow.ipynb](notebooks/03_mlflow.ipynb) сравнивает два RandomForest на одном разбиении по listing_id. Параметры, MAE, RMSE, R² и обученные Pipeline сохраняются в artifacts/mlruns без отдельного сервера
