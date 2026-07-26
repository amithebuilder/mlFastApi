# ML Churn Prediction Service

FastAPI-сервис для предсказания оттока клиентов (churn) на основе scikit-learn.

## Датасет

Файл `data/churn_dataset.csv` содержит 2000 строк со следующими признаками:

| Признак | Тип | Описание |
|---------|-----|----------|
| monthly_fee | float | Ежемесячная стоимость тарифа |
| usage_hours | float | Часы использования за месяц |
| support_requests | int | Обращения в техподдержку |
| account_age_months | int | Возраст аккаунта (месяцы) |
| failed_payments | int | Неудачные платежи |
| region | str | Регион (europe, asia, america, africa) |
| device_type | str | Устройство (mobile, desktop, tablet) |
| payment_method | str | Способ оплаты (card, paypal, crypto) |
| autopay_enabled | int | Автосписание (0/1) |
| churn | int | Целевой признак (1 = ушёл, 0 = остался) |

## Запуск локально

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Документация API: http://localhost:8000/docs

## Запуск в Docker

```bash
docker build -t churn-service .
docker run -p 8000:8000 churn-service
```

## API эндпоинты

### Общие
- `GET /` — проверка работы сервиса
- `GET /health` — состояние сервиса (модель, датасет)

### Датасет
- `GET /dataset/preview?n=5` — первые N строк датасета
- `GET /dataset/info` — информация о датасете
- `GET /dataset/split-info` — размеры train/test и распределение churn

### Модель
- `POST /model/train` — обучить модель
- `GET /model/status` — статус текущей модели
- `GET /model/metrics` — история обучений и метрики
- `GET /model/schema` — схема признаков

### Предсказание
- `POST /predict` — предсказание churn для клиента(ов)

## Примеры запросов

### Обучение модели

```bash
curl -X POST http://localhost:8000/model/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "logreg", "hyperparameters": {"max_iter": 200}}'
```

### Предсказание

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '[{
    "monthly_fee": 29.99,
    "usage_hours": 15.5,
    "support_requests": 2,
    "account_age_months": 12,
    "failed_payments": 0,
    "region": "europe",
    "device_type": "mobile",
    "payment_method": "card",
    "autopay_enabled": 1
  }]'
```

## Тесты

```bash
pytest tests/ -v
```
