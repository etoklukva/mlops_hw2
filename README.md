# Hotel Booking MLOps

End-to-end MLOps-проект для бинарной классификации отмен гостиничных бронирований (`is_canceled`). Проект продолжает ДЗ №1: feature engineering и исходная модель взяты из `mlops_1.ipynb`.

## Состав проекта

- **DVC + Git** — DVC фиксирует версии данных и описывает pipeline; поскольку внешний DVC remote не используется, исходные CSV и базовые артефакты дополнительно хранятся непосредственно в GitHub. Локальный DVC cache не синхронизируется между компьютерами.
- **MLflow** — параметры, метрики и артефакты каждого нового обучения.
- **FastAPI** — HTTP-сервис `/predict`, `/health`, `/metrics`.
- **Docker Compose** — запуск API, Prometheus и Grafana.
- **Мониторинг** — логи предсказаний JSONL, задержка, доля ошибок, запросы и PSI для `lead_time`.
- **GitHub Actions** — запуск тестов при push и pull request.

## 1. Подготовка файлов ДЗ №1

Распакуй проект и скопируй свои готовые файлы в соответствующие папки:

```text
artifacts/
  hotel_cancellation_model.joblib
  hotel_cancellation_metadata.json
  test_predictions.csv
  final_metrics.json

data/
  hotel_bookings.csv
```

Эти файлы не включены в шаблонный архив: они находятся на твоём компьютере и должны быть скопированы в папки проекта. Не запускай обучение до сохранения резервной копии исходных артефактов.

В `hotel_cancellation_metadata.json` должен присутствовать `expected_engineered_columns`. Он создаётся ячейкой сохранения в ноутбуке ДЗ №1. API использует этот список, чтобы передавать признаки модели в правильном порядке.

**Ограничение GitHub:** обычный GitHub не принимает отдельные файлы больше 100 MB. Проверь размер `hotel_bookings.csv`. Если он больше 100 MB, используй Git LFS (это по-прежнему хранение в GitHub). Не коммить файл, превышающий лимит.

## 2. Установка в VS Code (Windows PowerShell)

Открой папку проекта в VS Code (`File → Open Folder`), затем `Terminal → New Terminal`.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Если PowerShell запрещает активацию окружения, выполни для текущего терминала:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 3. Проверка артефактов и тесты

```powershell
python -c "import json; from pathlib import Path; p=Path('artifacts'); required=['hotel_cancellation_model.joblib','hotel_cancellation_metadata.json','test_predictions.csv','final_metrics.json']; print({x:(p/x).exists() for x in required}); m=json.loads((p/'hotel_cancellation_metadata.json').read_text(encoding='utf-8')); print('expected_engineered_columns:', len(m.get('expected_engineered_columns', [])))"
pytest -q
```

Тесты проверяют feature engineering и доступность API/метрик. Для реального `/predict` нужны `joblib` и metadata из ДЗ №1.

## 4. DVC без внешнего remote

В этом варианте содержимое датасета и базовой модели коммитится в GitHub. DVC хранит `.dvc`-указатели и описание pipeline, но его cache остаётся локальным. Поэтому после клонирования репозитория не выполняй `dvc pull`: remote не настроен. Перенос содержимого между машинами обеспечивается GitHub commit с самими файлами.

```powershell
git init
dvc init
dvc add data/hotel_bookings.csv
git add data/hotel_bookings.csv.dvc
git add -f data/hotel_bookings.csv
dvc add artifacts/hotel_cancellation_model.joblib
git add artifacts/hotel_cancellation_model.joblib.dvc
git add -f artifacts/hotel_cancellation_model.joblib
git add .dvc .gitignore
```

Добавь остальные исходные артефакты и код:

```powershell
git add README.md requirements.txt Dockerfile docker-compose.yml app scripts tests monitoring .github dvc.yaml params.yaml params.json .dockerignore
git add artifacts/hotel_cancellation_metadata.json artifacts/test_predictions.csv artifacts/final_metrics.json
git status
```

**Важно:** `dvc add` добавляет строку в `.gitignore`, чтобы Git не отслеживал сам файл. Поэтому для выбранной схемы GitHub-only мы специально используем `git add -f` для датасета и joblib. Сам `.dvc`-указатель также коммитится. DVC cache не является удалённой резервной копией.

После установки зависимостей DVC pipeline можно запустить командой:

```powershell
dvc repro
```

Она обучит candidate-модель и сохранит состояние pipeline в `dvc.lock`. Поскольку DVC remote не настроен, локальный cache не попадёт в GitHub; для GitHub-only сценария коммить исходные данные и production-артефакты как обычные Git-файлы. При необходимости candidate тоже добавь принудительно: `git add -f artifacts/candidate/`.

## 5. MLflow

Запусти локальный UI MLflow:

```powershell
mlflow ui --host 127.0.0.1 --port 5000
```

Открой http://127.0.0.1:5000. Новые эксперименты скрипт обучения автоматически записывает в локальный `mlruns/`.

## 6. Обучение новой модели (candidate)

Исходная модель из ДЗ №1 остаётся в `artifacts/`. Новая модель записывается отдельно в `artifacts/candidate/`:

```powershell
python -m scripts.train --data data/hotel_bookings.csv --artifacts artifacts/candidate
```

Скрипт повторяет очистку, генерацию признаков, стратифицированную выборку до 45 000 строк, split 80/20, CV и Random Forest с аугментацией меньшего класса. Гиперпараметры заданы в `params.json`. Результат логируется в MLflow.

Сравни метрики кандидата с исходным baseline:

```powershell
python scripts/evaluate.py
```

Скрипт читает `artifacts/candidate/test_predictions.csv` и сравнивает вычисленные метрики с `artifacts/final_metrics.json`.

**Promotion вручную:** если кандидат прошёл критерии из раздела «Обновление модели», сначала сохрани резервную копию текущих файлов `artifacts/`, затем скопируй содержимое `artifacts/candidate/` в `artifacts/`, проверь `/health` и `/predict`, закоммить новую версию. Не перезаписывай production-модель автоматически сразу после обучения.

## 7. Запуск API локально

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

## 8. Docker, Prometheus и Grafana

Нужен установленный и запущенный Docker Desktop.

```powershell
docker compose up --build -d
docker compose ps
```

- API Swagger: http://localhost:8000/docs
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin / admin123)

В Grafana автоматически загружается dashboard `Hotel Booking API`. Отправь несколько запросов в Swagger, чтобы появились точки на графиках. Логи предсказаний сохраняются в `logs/predictions.jsonl`.

Остановка:

```powershell
docker compose down
```

## 9. Дрейф данных (PSI)

Подготовь два CSV с колонкой `lead_time`:

- `data/train_reference.csv` — эталонная выборка из обучающих данных;
- `data/current_batch.csv` — текущая партия входящих бронирований.

Проверка:

```powershell
python -m scripts.drift_check --reference data/train_reference.csv --current data/current_batch.csv
```

Интерпретация PSI: `< 0.10` — нет существенного сдвига; `0.10–0.25` — предупреждение; `>= 0.25` — сильный сдвиг. Это эвристические пороги. Текущая реализация измеряет только `lead_time`; для production следует мониторить все важные признаки и качество по размеченным данным.

## 10. Условия переобучения

Baseline из ДЗ №1: F1 около **0.7100**, ROC-AUC около **0.9017** (точные значения берутся из `artifacts/final_metrics.json`). Операционные пороги проекта:

1. **Качество:** F1 на свежей размеченной временной holdout-выборке ниже 0.68 — запустить обучение кандидата.
2. **Регрессия:** F1 снизился более чем на 0.03 относительно baseline 0.71 — провести внеплановую оценку и при подтверждении обучить кандидата.
3. **Дрейф:** PSI `lead_time` >= 0.25 — инициировать проверку качества и сбор актуальных меток; один PSI не является достаточным основанием для автоматической замены модели.
4. **Планово:** ежемесячно проверять качество на новых размеченных данных.

Для оценки качества нужны реальные метки `is_canceled`. Пока метка не поступила (например, бронирование ещё не завершено), можно измерить дрейф входных признаков, но нельзя достоверно посчитать F1.

## 11. Сценарий обновления модели и обратная связь

1. API получает бронирование, возвращает `is_canceled` и `p_cancel`, записывает вход и предсказание в `logs/predictions.jsonl`.
2. После наступления даты заезда/окончательного статуса из PMS/CRM поступает фактическая метка `is_canceled`.
3. Входные признаки и истинная метка объединяются в накопительный датасет. Повторные и некорректные записи проверяются; утечки целевого признака исключаются.
4. Периодически рассчитываются PSI для входных признаков и F1/ROC-AUC на свежей временной holdout-выборке.
5. При выполнении критериев из раздела 10 запускается `scripts.train.py` (команда выше). Кандидат сохраняется отдельно в `artifacts/candidate/`, не перезаписывая production.
6. Кандидат и текущая модель оцениваются на одном и том же holdout-периоде. Проверяются F1, ROC-AUC, precision/recall, ошибки по сегментам и совместимость схемы признаков.
7. Кандидат продвигается в production только если F1 лучше действующей модели (или восстановлен выше минимального порога 0.68), ROC-AUC не имеет существенной регрессии, а тесты проходят.
8. Параметры, метрики и кандидат сохраняются в MLflow; Git commit фиксирует версию кода, данных и артефактов. При GitHub-only DVC cache остаётся локальным, поэтому данные и модель также коммитятся непосредственно в GitHub.
9. После promotion собирается новый Docker image и выполняется развёртывание. После smoke-тестов проверяется мониторинг.
10. Если после обновления ошибки или качество ухудшились, выполняется rollback: предыдущие артефакты восстанавливаются из Git commit, затем пересобирается и перезапускается Docker image.

Автоматический сбор меток из PMS/CRM и автоматический promotion в этом учебном проекте не подключены: обратная связь описана как процесс, а запуск обучения и продвижение кандидата выполняются контролируемо вручную.

## 12. Публикация на GitHub

Создай публичный репозиторий `hotel-booking-mlops` на GitHub. В терминале VS Code:

```powershell
git init
git add .
git add -f data/hotel_bookings.csv artifacts/hotel_cancellation_model.joblib
git status
git commit -m "Build hotel booking MLOps pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/hotel-booking-mlops.git
git push -u origin main
```

Замени `YOUR_USERNAME` на свой GitHub username. Если remote уже добавлен, не повторяй `git remote add`; проверь `git remote -v`.

После push открой репозиторий в браузере и убедись, что README, код, конфигурации и артефакты отображаются. Ссылка преподавателю: `https://github.com/YOUR_USERNAME/hotel-booking-mlops`.
'''
