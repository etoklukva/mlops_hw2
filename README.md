# Hotel Booking MLOps


## Локальный UI MLflow

```powershell
mlflow ui --host 127.0.0.1 --port 5000
```

http://127.0.0.1:5000. Новые эксперименты скрипт обучения автоматически записывает в локальный `mlruns/`.


## Запуск API

```powershell
uvicorn app.main:app --reload --port 8000
```

- Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health
- Prometheus metrics: http://127.0.0.1:8000/metrics

Пример тела POST `/predict`:

```json
{
  "hotel": "Resort Hotel",
  "lead_time": 45,
  "arrival_date_year": 2017,
  "arrival_date_month": "July",
  "arrival_date_week_number": 28,
  "arrival_date_day_of_month": 15,
  "stays_in_weekend_nights": 1,
  "stays_in_week_nights": 3,
  "adults": 2,
  "children": 0,
  "babies": 0,
  "meal": "BB",
  "country": "PRT",
  "market_segment": "Online TA",
  "distribution_channel": "TA/TO",
  "is_repeated_guest": 0,
  "previous_cancellations": 0,
  "previous_bookings_not_canceled": 0,
  "reserved_room_type": "A",
  "deposit_type": "No Deposit",
  "agent": "9",
  "customer_type": "Transient",
  "adr": 120.0,
  "required_car_parking_spaces": 0,
  "total_of_special_requests": 1
}
```


## Запуск через Docker Desktop

```powershell
docker compose up --build -d
docker compose ps
```

- API Swagger: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin / admin123)

В Grafana автоматически загружается дашборд `Hotel Booking API`.

## Дрейф данных

Два CSV с колонкой `lead_time`:

- `data/train_reference.csv` — эталонная выборка из обучающих данных;
- `data/current_batch.csv` — текущая партия входящих бронирований.

Проверка:

```powershell
python -m scripts.drift_check --reference data/train_reference.csv --current data/current_batch.csv
```

Интерпретация: `< 0.10` — нет существенного сдвига; `0.10–0.25` — предупреждение; `>= 0.25` — сильный сдвиг. Текущая реализация измеряет только `lead_time`; для конечного продукта следует мониторить все важные признаки и качество по размеченным данным.

## Условия переобучения

Baseline: F1 ~ **0.7100**, ROC-AUC ~ **0.9017** 

Операционные пороги проекта:

1. **Качество:** F1 на свежей размеченной временной holdout-выборке ниже 0.68 — запустить обучение кандидата.
2. **Регрессия:** F1 снизился более чем на 0.03 относительно baseline 0.71 — провести внеплановую оценку и при подтверждении обучить кандидата.
3. **Дрейф:** PSI `lead_time` >= 0.25 — инициировать проверку качества и сбор актуальных меток; один PSI не является достаточным основанием для автоматической замены модели.
4. **Планово:** ежемесячно проверять качество на новых размеченных данных.

## Сценарий обновления модели и обратная связь

1. API получает бронирование, возвращает `is_canceled` и `p_cancel`, записывает вход и предсказание в `logs/predictions.jsonl`.
2. После наступления даты заезда/окончательного статуса из PMS/CRM поступает фактическая метка `is_canceled`.
3. Входные признаки и истинная метка объединяются в накопительный датасет. Повторные и некорректные записи проверяются; утечки целевого признака исключаются.
4. Периодически рассчитываются PSI для входных признаков и F1/ROC-AUC на свежей временной holdout-выборке.
5. При выполнении критериев из раздела 10 запускается `scripts.train.py` (команда выше). Кандидат сохраняется отдельно в `artifacts/candidate/`, не перезаписывая production.
6. Кандидат и текущая модель оцениваются на одном и том же holdout-периоде. Проверяются F1, ROC-AUC, precision/recall, ошибки по сегментам и совместимость схемы признаков.
7. Кандидат продвигается в продакшн только если F1 лучше действующей модели (или восстановлен выше минимального порога 0.68), ROC-AUC не имеет существенной регрессии, а тесты проходят.
8. Параметры, метрики и кандидат сохраняются в MLflow; Git commit фиксирует версию кода, данных и артефактов.
9. После promotion собирается новый Docker image и выполняется развертывание. После тестов проверяется мониторинг.
10. Если после обновления ошибки или качество ухудшились, выполняется rollback: предыдущие артефакты восстанавливаются из Git commit, затем пересобирается и перезапускается Docker image.
