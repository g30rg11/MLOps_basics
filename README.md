# MLOps Basics

## Автор

Георгий Пуськов

## Инструменты

- Python 3.12
- uv — управление окружением и зависимостями
- Ruff — проверка и форматирование кода
- ty — проверка типов
- DVC — версионирование данных и управление пайплайном
- PyTorch — построение и обучение нейросети
- scikit-learn — датасет Wine и разделение выборки
- pytest — запуск тестов
- Hypothesis — property-based тестирование
- pytest-cov — измерение покрытия кода тестами
- MLflow — трекинг экспериментов, параметров, метрик и артефактов
- ONNX — переносимый формат модели
- ONNX Runtime — выполнение ONNX-модели

## Установка и запуск

```bash
uv sync
uv run python main.py
```

## Проверки

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
```

## Пайплайн DVC

Исходные данные: `data/substances.csv`.

1. `calculate` — расчёт количества вещества с сохранением в `data/results.csv`.
2. `summarize` — создание отчёта `reports/summary.json`.

Данные и результаты хранятся через DVC, код и метаданные — в Git.

Запуск пайплайна, просмотр графа и проверка состояния:

```bash
uv run dvc repro
uv run dvc dag
uv run dvc status
```

Отправка и получение данных:

```bash
uv run dvc push
uv run dvc pull
```

Remote настроен на локальную папку вне репозитория.
Для работы на другом компьютере необходимо настроить путь
к доступной копии хранилища и выполнить `uv run dvc pull`.

## ML-пайплайн и тестирование

Задача — классификация образцов Wine по 13 признакам химического
анализа. Датасет содержит 178 объектов и 3 класса.

Пайплайн включает разделение данных, нормализацию по обучающей
выборке, DataLoader, нейросеть, обучение, оценку и сохранение модели.
Вместе с весами сохраняются параметры нормализации.

Запуск обучения на CPU:

```bash
uv run mlops-homework --epochs 20 --output-dir artifacts
```

Запуск всех тестов:

```bash
uv run python -m pytest -v
```

Запуск отдельной категории:

```bash
uv run python -m pytest -v -m unit
uv run python -m pytest -v -m e2e
```

Запуск с покрытием в PowerShell:

```powershell
uv run python -m pytest -v --cov=mlops_homework --cov-config="$PWD\.coveragerc" --cov-report=term-missing
```

Реализованы unit, property-based, metamorphic, integration,
smoke и e2e тесты. Тест переобучения на маленьком батче отмечен
маркером `slow`.

Результат проверенного запуска: 35 тестовых случаев пройдены,
покрытие строк пакета `mlops_homework` — 100%.

## Трекинг экспериментов

Запуск локального сервера MLflow из корня проекта:

```powershell
uv run mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
```

Интерфейс: http://127.0.0.1:5000.
Сервер остаётся работать в отдельном терминале.

Запуск обучения с трекингом во втором терминале:

```powershell
uv run mlops-homework --epochs 20 --track --run-name baseline --output-dir artifacts/baseline
```

В эксперименте `wine-classification` сохраняются параметры обучения,
`train_loss` по эпохам, итоговые `test_loss` и `test_accuracy`,
а также файлы модели, метрик и истории обучения.
Без флага `--track` обучение работает без сервера MLflow.

Проведены три запуска с одинаковыми seed=42, batch_size=32
и числом эпох=20:

| Запуск | Learning rate | Hidden features | Test loss | Test accuracy |
|---|---:|---:|---:|---:|
| baseline | 0.01 | 16 | 0.0738 | 94.44% |
| smaller-learning-rate | 0.001 | 16 | 0.6292 | 83.33% |
| wider-model | 0.01 | 32 | 0.0521 | 97.22% |

Лучший результат среди этих запусков показала модель с 32 нейронами.
Сравнение учебное: использованы одно разделение данных и один seed.

Добавлены два теста взаимодействия с MLflow через mock.
Всего успешно пройдены 37 тестовых случаев.

База MLflow и артефакты хранятся локально и исключены из Git.

## Эксперименты DVC и профилирование

Стадия `train_wine` запускает обучение Wine с параметрами из
`params.yaml` и записывает результаты в MLflow.

Перед запуском необходимо включить сервер MLflow
по инструкции из раздела «Трекинг экспериментов».

```powershell
uv run dvc repro train_wine
uv run dvc metrics show
```

Модель и история обучения хранятся через DVC.
Итоговые метрики `outputs/wine/metrics.json` сохраняются в Git.

Параметры можно менять при запуске эксперимента:

```powershell
$env:PYTHONUTF8 = "1"
uv run dvc exp run -n example-lr -S train.learning_rate=0.001 train_wine
uv run dvc exp show --no-pager
```

Эксперименты `wine-small-lr-direct` и `wine-wide-direct` выполнены
последовательно. Фоновая очередь на данном Windows-компьютере
не заработала: воркер завершался с сообщением о пустой очереди.

### Профилирование

```powershell
uv run python -m mlops_homework.profiling
```

После одной начальной эпохи измеряются три эпохи обучения на CPU.
Создаются таблицы времени и памяти операций, трасса выполнения
и отчёт с потерями и нормами градиентов.

Полные результаты находятся в `artifacts/profiling`.
Копии текстовых отчётов и summary.json сохранены в `reports/profiling`.

В измеренном запуске:
- три эпохи заняли 26.584 мс под профилировщиком;
- получение батчей DataLoader заняло 31.66% времени CPU;
- шаги Adam — 18.94%;
- потери снизились с 0.5663 до 0.1456;
- нормы градиентов последнего батча конечны и ненулевые.

Проверки: 40 тестовых случаев пройдены.

## Реестр моделей и ONNX

Модель Wine зарегистрирована в MLflow Model Registry
под именем `wine-classifier`. Алиас `champion` указывает
на выбранную версию.

Регистрация локального checkpoint при работающем сервере MLflow:

```powershell
uv run python -m mlops_homework.registry
```

Команда создаёт новую версию, проверяет совпадение предсказаний
после загрузки из реестра и назначает алиас `champion`.
Повторный запуск создаёт следующую версию.

Адрес модели по алиасу: `models:/wine-classifier@champion`.

### Экспорт в ONNX

Модель включает нормализацию, рассчитанную по обучающей выборке.

```powershell
uv run dvc repro export_wine
uv run dvc push
```

Цепочка DVC: `train_wine → export_wine`.

- `outputs/onnx/wine.onnx` — модель, хранящаяся через DVC.
- `outputs/onnx/wine.validation.json` — отчёт проверки, хранящийся в Git.

Экспорт использует локальный checkpoint `outputs/wine/model.pt`.
Регистрация в MLflow выполняется отдельно от DVC-пайплайна.

Добавлены тест нормализации и интеграционный тест экспорта.
Всего пройдены 42 тестовых случая.

## Запуск в Docker

Образ использует Python 3.12 и CPU-версию PyTorch.
Зависимости устанавливаются через uv из uv.lock.

Сборка образа:

```powershell
docker build -t mlops-wine:hw8 .
```

Запуск обучения из PowerShell:

```powershell
New-Item -ItemType Directory -Force artifacts\docker | Out-Null
$resultsDir = (Resolve-Path artifacts\docker).Path

docker run --rm --mount "type=bind,source=$resultsDir,target=/app/artifacts" mlops-wine:hw8
```

После обучения в `artifacts/docker` сохраняются:
- `model.pt` — веса модели и параметры нормализации;
- `metrics.json` — итоговые метрики;
- `history.json` — история обучения.

Папка подключается через bind mount, поэтому результаты остаются
после удаления контейнера. Запуск на 20 эпохах дал
accuracy 0.9444 на тестовой выборке.

## Docker Compose

Compose запускает два сервиса:
- `mlflow`;
- `training` — обучение модели Wine с отправкой результатов в MLflow.

Запуск сервера:

```powershell
docker compose up -d --build mlflow
```

Интерфейс MLflow: http://localhost:5000.

Запуск обучения:

```powershell
New-Item -ItemType Directory -Force artifacts\compose | Out-Null
docker compose run --rm training
```

Сервис обучения ожидает готовности MLflow через healthcheck.
Внутри сети Docker используется адрес `http://mlflow:5000`.

Результаты обучения сохраняются в `artifacts/compose`.
База и артефакты MLflow хранятся в именованном хранилище `mlflow-data`.

Остановка:

```powershell
docker compose down
```

Проверено: обучение на 20 эпохах даёт test accuracy 0.9444.
Удаления и повторного создания контейнера не влияет на результаты эксперимента, они остаются неизменными.

## Kubernetes_1

Создан локальный кластер kind: одна управляющая и три рабочих ноды.
Версия Kubernetes — 1.36.4, образ узла закреплён по SHA256.

Для модели Wine реализован API на FastAPI и ONNX Runtime

Для API создан отдельный `Dockerfile.serve`, модель включается в образ при сборке.

### Создание кластера

```powershell
kind create cluster --name mlops --config k8s/kind-config.yaml --wait 5m
```

### Сборка и загрузка образов

Перед сборкой файл `outputs/onnx/wine.onnx` должен быть доступен
локально. При необходимости восстановить его через `uv run dvc pull`.

```powershell
docker build -f Dockerfile.serve --build-arg APP_VERSION=0.1.0 -t mlops-wine-api:0.1.0 .
docker build -f Dockerfile.serve --build-arg APP_VERSION=0.1.1 -t mlops-wine-api:0.1.1 .

kind load docker-image mlops-wine-api:0.1.0 --name mlops
kind load docker-image mlops-wine-api:0.1.1 --name mlops
```

### Развёртывание

```powershell
kubectl --context kind-mlops apply -f k8s/namespace-stage.yaml
kubectl --context kind-mlops apply -f k8s/deployment.yaml
kubectl --context kind-mlops apply -f k8s/service-stage.yaml

kubectl --context kind-mlops apply -f k8s/namespace-production.yaml
kubectl --context kind-mlops apply -f k8s/deployment-production.yaml
kubectl --context kind-mlops apply -f k8s/service-production.yaml
```

Файлы применяются отдельно: `kind-config.yaml` предназначен для kind,
а `pod-demo.yaml` — для отдельной демонстрации пода, созданного без Deployment.

| Среда | Версия API | Адрес |
|---|---|---|
| stage | 0.1.1 | http://localhost:30080 |
| production | 0.1.0 | http://localhost:30081 |

В каждой среде работает Deployment с тремя репликами.
Настроены startup, readiness и liveness probes, requests и limits.
Service типа NodePort направляет запросы в готовые поды.

### Выполненные проверки

- Под, развернутый без Deployment, после удаления не восстанавливается.
- Deployment восстанавливает удалённую реплику.
- Масштабирование: 3 → 5 → 3.
- При обновлении до версии с недоступным образом старые реплики продолжают
  отвечать; выполнен успешный откат к прошлой версии.
- Выполнено обновление API с 0.1.0 до 0.1.1.
- Поды production пересозданы независимо от stage.
- Предсказание через Service совпадает с локальным запуском.
- Пройдены 48 тестов, Ruff и ty.

Namespaces разделяют объекты по именам, но используют общие ноды.

## Kubernetes_2

В среде stage настроены конфигурация приложения, ключ доступа,
постоянное хранилище модели и ограничения ресурсов.

### Настройки и ключ доступа

ConfigMap `wine-api-config` содержит:
- `MODEL_PATH` — путь к ONNX-модели;
- `APP_VERSION` — версию приложения.

Secret `wine-api-secret` содержит `API_KEY`.
Deployment передаёт значения в переменные окружения контейнера.

Если API_KEY задан, POST /predict требует заголовок X-API-Key.
Без ключа или с неверным ключом сервис возвращает HTTP 401.
GET /health остаётся доступным для проверок Kubernetes.

Значение ключа не хранится в Git. При создании нового кластера
Secret необходимо создать отдельно.

### Постоянное хранилище

Модель хранится в PVC `wine-models` объёмом 1 GiB.
Используется StorageClass `standard` с локальным provisioner
и режимом выделения WaitForFirstConsumer.

Модель загружена через временный под `models-seed`.

После удаления временного пода и всех подов API:
- PVC сохранился в состоянии Bound;
- Deployment восстановил три реплики;
- хеш модели остался прежним.

Локальный PV привязан к одному узлу, поэтому все использующие его
реплики размещаются на этом узле.

### Квоты и ресурсы

LimitRange задаёт значения по умолчанию для контейнеров:
- requests: 100m CPU, 128Mi;
- limits: 500m CPU, 512Mi.

ResourceQuota ограничивает суммарные ресурсы namespace stage:
- requests: 1 CPU, 1Gi;
- limits: 2 CPU, 2Gi;
- не более 10 подов и 2 PVC;
- суммарный запрошенный объём хранилища — 2Gi.

При попытке масштабирования API до пяти реплик были созданы четыре:
они исчерпали квоту по limits CPU и памяти.

### Проверка ограничений

Демонстрационный под memory-demo с лимитом памяти 64Mi завершился
с причиной OOMKilled и кодом 137.

Демонстрационные поды после проверок удалены.
Их манифесты сохранены для повторения экспериментов.

## Continuous Integration (GitHub Actions)

Для автоматизации проверок проекта настроен CI-пайплайн
с использованием GitHub Actions.

Конфигурация находится в `.github/workflows/ci.yml`.

### Условия запуска

- Push в ветку main.
- Создание и обновление Pull Request в main.

### Этапы пайплайна

| Job | Назначение |
|---|---|
| lint | Статический анализ кода с помощью Ruff |
| tests | Запуск pytest на Python 3.12 и 3.13 |
| docker-build | Сборка Docker-образа и проверка запуска обучения |

Задания lint и tests выполняются параллельно.
Сборка Docker-образа запускается после успешного
завершения всех проверок.

### Тестирование и артефакты

Для тестирования используется матрица версий Python.

Для каждой версии сохраняются два отчёта:

- coverage.xml — покрытие исходного кода тестами.
- report.xml — результаты тестирования в формате JUnit XML.

Срок хранения артефактов — 7 дней.

### Сборка Docker-образа

Docker-образ собирается из существующего Dockerfile.
В качестве тега используется SHA коммита.

После сборки выполняется smoke-тест — запуск обучения
модели Wine на одной эпохе внутри контейнера.

### Результаты

Успешно выполнены все четыре задания CI.
Проверена совместимость проекта с Python 3.12 и 3.13.
Сформированы и сохранены отчёты о тестировании и покрытии.

## Helm — управление развёртыванием Wine API

Для развёртывания Wine API в Kubernetes создан собственный
Helm Chart. Использована версия Helm 4.3.3.

### Структура чарта

```text
helm/wine-api/
├── Chart.yaml
├── values.yaml
├── values-stage.yaml
├── values-production.yaml
└── templates/
    ├── deployment.yaml
    ├── service.yaml
    ├── configmap.yaml
    ├── _helpers.tpl
    └── tests/
        └── test-connection.yaml
```

### Конфигурации окружений

| Параметр | Stage | Production |
|---|---|---|
| Версия приложения | 0.1.2 | 0.1.0 |
| Реплики | 2 | 3 |
| Service | ClusterIP | ClusterIP |
| ConfigMap | Включён | Отключён |
| Secret | Подключён | Отключён |
| PVC | Подключён | Отключён |

Реализована параметризация образа, количества реплик,
сетевых портов, ресурсов CPU и памяти, startupProbe,
readinessProbe и livenessProbe.

### Проверка чарта

```powershell
helm lint ./helm/wine-api
helm lint ./helm/wine-api -f ./helm/wine-api/values-stage.yaml
helm lint ./helm/wine-api -f ./helm/wine-api/values-production.yaml
```

### Генерация Kubernetes-манифестов

```powershell
helm template wine-api ./helm/wine-api -f ./helm/wine-api/values-stage.yaml
helm template wine-api ./helm/wine-api -f ./helm/wine-api/values-production.yaml
```

Проверен приоритет параметров values.yaml, дополнительных
файлов окружений и аргумента --set.

### Установка релиза

Для экспериментов используется отдельный namespace helm-demo.
Образ mlops-wine-api:0.1.2 предварительно загружен в kind.

```powershell
helm install wine-api ./helm/wine-api -n helm-demo --create-namespace --wait
```

### Обновление и масштабирование

```powershell
helm upgrade wine-api ./helm/wine-api -n helm-demo --set replicaCount=5 --wait
helm history wine-api -n helm-demo
```

Выполнено масштабирование с трёх до пяти реплик.

### Откат релиза

```powershell
helm rollback wine-api 2 -n helm-demo --wait
```

В рамках эксперимента выполнен откат ко второй ревизии.
Количество реплик восстановлено до трёх.

### ConfigMap, Secret и постоянное хранилище

Для stage-конфигурации реализовано условное создание ConfigMap
с переменными MODEL_PATH и APP_VERSION.

API-ключ передаётся через существующий Kubernetes Secret
wine-api-secret с ключом API_KEY. Значение ключа не хранится
в Git и параметрах Helm.

Модель Wine хранится на PVC wine-models объёмом 1 GiB
с режимом доступа ReadWriteOnce и монтируется в /models
в режиме только для чтения.

Перед применением stage-конфигурации необходимо создать
Secret и PVC в целевом namespace и загрузить wine.onnx
в корень тома.

```powershell
helm upgrade wine-api ./helm/wine-api -n helm-demo -f ./helm/wine-api/values-stage.yaml --wait
```

### Тестирование релиза

```powershell
helm test wine-api -n helm-demo --logs
kubectl port-forward -n helm-demo service/wine-api 8080:80
```

Проверена доступность GET /health и выполнение предсказаний
через POST /predict.

### Результаты экспериментов

- Выполнено семь ревизий Helm-релиза.
- Диагностирована и исправлена ошибка ImagePullBackOff.
- Проверены масштабирование и rollback.
- Проверена передача переменных окружения через ConfigMap.
- Запросы без API-ключа и с неверным ключом возвращают HTTP 401.
- Запрос с корректным ключом возвращает предсказание модели.
- Контрольные суммы исходной модели и модели на PVC совпадают.
- Обе реплики размещены на узле, к которому привязан локальный PV.
- Helm Test выполнен успешно.

## ДЗ 14 и 15. Обучение Wine в Apache Airflow

Для локальной практики используется Apache Airflow 3.4.1 в режиме
`standalone`. В Compose сервис включается через профиль `airflow`.
По умолчанию Dockerfile по-прежнему собирает образ для обучения.
Цель `airflow` добавляет к официальному образу Airflow отдельное окружение
`/app/.venv` с зависимостями Wine из `uv.lock`.

### ДЗ 14. Оркестрация обучения

[DAG wine_pipeline](airflow/dags/wine_pipeline.py) запускается вручную
(`schedule=None`, `catchup=False`). Одновременно выполняется один запуск.

| Задача | Что происходит |
|---|---|
| `wait_for_data` | FileSensor из ДЗ 15 ждёт входной CSV. |
| `validate_data` | Создаёт каталог запуска, копирует CSV и проверяет порядок 13 признаков, конечность значений и метки классов 0, 1, 2. |
| `train_model` | Обучает PyTorch на проверенной копии с помощью `--input-csv`. Без этого параметра обычный CLI продолжает использовать встроенный Wine. |
| `export_onnx` | Экспортирует модель и сравнивает предсказания PyTorch и ONNX Runtime. |
| `report` | Возвращает путь к результатам, число эпох, accuracy, loss и итог проверки ONNX. |

Задачи TaskFlow передают через XCom путь к каталогу запуска и краткий итог.
CSV и веса остаются на диске. При ошибке обучения или экспорта Airflow
повторяет задачу один раз через 20 секунд.


### Результат проверки

В запуске `demo_wait_for_csv` сенсор дождался появления входных данных.
Все пять задач завершились со статусом `success`. Из 178 образцов 142 попали
в обучение и 36 в тест. За 20 эпох при seed 42 получены accuracy 94,44%
и loss 0,07384. Предсказанные классы PyTorch и ONNX Runtime совпали на
батчах из 1, 8, 36 и 178 объектов.

Остановить только Airflow с сохранением истории запусков можно командой
`docker compose stop airflow`.

## Выполненные задания

- [x] **ДЗ 1:** создан Python-проект с uv, настроены Ruff и ty,
  написана минимальная функция, успешно пройдены проверки.
- [x] **ДЗ 2:** создан GitHub-репозиторий, изменения внесены
  в отдельной ветке, сделаны коммиты и выполнено слияние через Pull Request.
- [x] **ДЗ 3:** установлен DVC, настроен локальный remote,
  добавлен набор данных и создан пайплайн из двух стадий.
  Данные и результаты отправлены в remote, код и метаданные сохранены в Git.
- [x] **ДЗ 4:** реализован ML-пайплайн классификации Wine.
  Добавлены unit, property-based, metamorphic, integration,
  smoke и e2e тесты, а также проверка переобучения на одном батче.
  Пройдены 35 тестовых случаев, покрытие строк пакета — 100%.
- [x] **ДЗ 5:** подключён MLflow, настроено логирование параметров,
  метрик по эпохам и артефактов. Проведены и сравнены три эксперимента.
  Добавлены тесты трекинга.
- [x] **ДЗ 6:** обучение Wine интегрировано с DVC и MLflow,
  параметры вынесены в params.yaml, проведены последовательные
  эксперименты DVC. Добавлено профилирование времени CPU,
  памяти операций и норм градиентов, сохранены отчёты и тесты.
- [x] **ДЗ 7:** модель зарегистрирована в MLflow Model Registry,
  проверена загрузка из реестра.
- [x] **ДЗ 11:** настроены ConfigMap, Secret и PVC,
  проверены ключ доступа и сохранность модели после удаления подов,
  добавлены ResourceQuota и LimitRange, проверены ограничения CPU и памяти.
  Реализован экспорт в ONNX с нормализацией и динамическим батчем,
  проверено совпадение предсказаний с PyTorch.
  Экспорт включён в DVC-пайплайн, добавлены тесты.
- [x] **ДЗ 8:** развернут Docker-контейнер и создан его образ для обучения модели Wine,
  настроены CPU-зависимости и сохранение результатов через bind mount,
  успешно выполнено обучение внутри контейнера.
- [x] **ДЗ 9:** настроен Docker Compose для MLflow и обучения.
- [x] **ДЗ 10:** создан Kubernetes кластер kind, развёрнут API
  предсказаний Wine, проверены Service, реплики, самовосстановление,
  масштабирование, обновление и откат, настроены stage и production.
- [x] **ДЗ 12:** настроен CI-пайплайн GitHub Actions.
  Реализованы автоматическая проверка Ruff, матричное
  тестирование на Python 3.12 и 3.13, измерение покрытия,
  сохранение артефактов, сборка Docker-образа
  и smoke-тест обучения внутри контейнера.
- [x] **ДЗ 13:** создан Helm Chart для Wine API.
  Реализованы параметризация Kubernetes-манифестов,
  конфигурации stage и production, подключение ConfigMap,
  Secret и PVC. Проверены установка, обновление,
  масштабирование, откат релиза и Helm Test.
- [x] **ДЗ 14:** создан и запущен DAG Apache Airflow для проверки данных,
  обучения Wine, экспорта в ONNX и формирования отчёта.
- [x] **ДЗ 15:** настроен FileSensor и проверено продолжение того же
  запуска после появления CSV с данными Wine.
