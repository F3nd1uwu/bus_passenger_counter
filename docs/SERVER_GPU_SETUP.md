# Запуск GPU-сервера с архивной очередью

Руководство для Ubuntu 24.04, RTX A2000 с 6 ГиБ VRAM, Core i3‑14100, 32 ГБ RAM и двух NVMe по 1 ТБ в RAID 1. Рабочий кабинет использует HTTPS на `bus-counter.ru`. Точка отсчёта для конфигурации — серверная поставка `5c9b0ae`, в которой NVDEC использует отдельный контекст CUDA. Исходный коммит и состав конкретной поставки указаны в её `release.json`.

## Подготовка сервера

Установите Docker Engine с Compose, драйвер NVIDIA с поддержкой CUDA 13, NVIDIA Container Toolkit, Git и Python 3.12. Опубликуйте DNS-запись домена на адрес сервера и обеспечьте доступ к портам 80 и 443 для Caddy. Порт веб-приложения привязан к loopback, PostgreSQL доступен внутри Docker-сети.

```bash
nvidia-smi -L
docker version
docker compose version
nvidia-ctk --version
```

Для нового сервера клонируйте ветку `server` в отдельный каталог. Для действующего сервера сохраните исходный каталог и имя проекта Compose. Порядок обновления описан ниже.

```bash
git clone --branch server --single-branch https://github.com/F3nd1uwu/bus_passenger_counter.git /opt/bus-passenger-counter
cd /opt/bus-passenger-counter
python3 -m tools.verify_release
python3 -m tools.setup_env
python3 -m tools.setup_web_env
```

Скрипты создают отсутствующие файлы со случайными секретами и сохраняют существующие. Пароли в Git не добавляйте. Для HTTPS замените или добавьте в `.env` следующие строки:

```dotenv
COMPOSE_PROJECT_NAME=bus-counter-gpu
COMPOSE_FILE=docker-compose.yml:docker-compose.web.yml:docker-compose.archive.yml:docker-compose.archive-gpu.yml:docker-compose.https.yml
WEB_DOMAIN=bus-counter.ru
TIMEZONE=Europe/Saratov
ARCHIVE_VIDEO_DECODE_BACKEND=nvdec
ARCHIVE_DETECTOR_BACKEND=onnx
ARCHIVE_INSTALL_OPENVINO=0
ARCHIVE_MAX_WORKERS=4
ARCHIVE_THREADS_PER_WORKER=1
ARCHIVE_CPU_BUDGET=6
ARCHIVE_POOL_MEMORY=24g
ARCHIVE_MEMORY_PER_WORKER_MB=1400
ARCHIVE_PARALLEL_CAMERA_DAYS=1
FRAME_STRIDE=1
CHECKPOINT_INTERVAL_SEC=30
```

Сохраните сгенерированный `DB_PASS`. Если меняете `DB_NAME`, задайте то же имя в `WEB_ANALYTICS_DB_NAME` файла `.env.web`. В нём оставьте `WEB_DEMO=0`, `WEB_DEBUG=0`, укажите `WEB_TIMEZONE=Europe/Saratov` и сохраните отдельные `WEB_SECRET_KEY`, `WEB_ANALYTICS_DB_USER` и `WEB_ANALYTICS_DB_PASS`. Слой HTTPS задаёт разрешённый домен, CSRF origin, защищённые cookies и доверие к заголовкам Caddy.

В `.env.web` задаются лимиты загрузки. Шаблон разрешает до 20 ГиБ на файл, 40 ГиБ суммарно, оставляет 2 ГиБ свободными и ограничивает число одновременно незавершённых загрузок тремя. Для нескольких длинных MP4 рассчитайте квоту по фактическим размерам файлов. Четыре воркера относятся к обработке готовых файлов. Параметр `ARCHIVE_MEMORY_PER_WORKER_MB=1400` служит оценкой для выдачи задания. Общий предел RAM контейнера составляет 24 ГиБ.

## Первый запуск

Выполняйте блоки по порядку из каталога поставки. Если проверка или сборка завершится ошибкой, сначала устраните её.

```bash
docker compose config --quiet
docker build -t bus-passenger-counter:archive-base .
docker compose build web archive_scheduler
```

```bash
docker compose up -d --wait postgres
docker compose run --rm --no-deps web_setup
docker compose up -d --no-deps --wait web
docker compose exec web python manage_web.py createsuperuser
docker compose up -d --no-deps --wait archive_scheduler
docker compose up -d --no-deps caddy
```

`web_setup` создаёт или обновляет роль чтения PostgreSQL. `web` применяет миграции при старте. Войдите в кабинет по HTTPS, добавьте автобус и загрузите MP4 с правильной камерой. Автоматическая очередь сама подготовит карту экранного времени. `VIDEO_SOURCE` и `CLOCK_MAP_PATH` из шаблона относятся к отдельному ручному счётчику `counter_service`.

## Проверка запущенного сервера

```bash
docker compose ps
docker compose exec archive_scheduler printenv ARCHIVE_VIDEO_DECODE_BACKEND ARCHIVE_INFERENCE_BACKEND ARCHIVE_MAX_WORKERS ARCHIVE_CPU_BUDGET
docker compose exec archive_scheduler cat /app/webstate/dispatcher.json
docker compose exec archive_scheduler nvidia-smi -L
```

Ожидаемые значения — `nvdec`, `cuda`, `4`, `6` и `capacity=4`. `active` показывает число занятых слотов. Лимит памяти смотрите в `docker stats --no-stream`. Для проверки декодирования и трёх моделей в одном рабочем контейнере подставьте UUID уже загруженного файла:

```bash
docker compose exec archive_scheduler python -m tools.check_archive_cuda --video /app/uploads/UUID.mp4
```

Ожидайте строку `NVDEC with ONNX CUDA active`. В логах планировщика `clock_ready` означает готовую карту времени, а `succeeded` подтверждает завершение подсчёта и доставки. Подробный traceback находится в `/app/state/jobs/<id>/<attempt>/worker.log`. [Режимы декодирования и замер производительности](ARCHIVE_GPU.md) · [Очередь и статусы](ARCHIVE_QUEUE.md).

## Переход на CDI

Базовый GPU-слой опубликованной поставки запрашивает GPU через NVIDIA Container Toolkit. CDI — отдельная настройка хоста. На стенде обнаружена потеря доступа к GPU после перезагрузки конфигурации systemd во время автообновления. Пересоздание планировщика восстановило доступ. Переход на CDI выполняйте после завершения активных задач.

Проверьте поддержку CDI командой `nvidia-ctk cdi list`. Если доступен `nvidia.com/gpu=0`, создайте в рабочем каталоге `docker-compose.archive-cdi.yml`:

```yaml
services:
  archive_scheduler:
    devices:
      - nvidia.com/gpu=0
    deploy:
      resources:
        reservations:
          devices: !reset []
```

Добавьте `:docker-compose.archive-cdi.yml` **последним** в значение `COMPOSE_FILE` в `.env`. В новой SSH-сессии примените слой при `active=0` и проверьте реальное декодирование в рабочем контейнере:

```bash
cd /opt/bus-passenger-counter
docker compose config --quiet
docker compose up -d --no-deps --force-recreate --wait archive_scheduler
docker compose exec archive_scheduler nvidia-smi -L
```

Повторите команду `check_archive_cuda --video` после пересоздания. CDI защищает от описанной потери доступа при `daemon-reload`. Перезагрузку хоста и перезапуск Docker планируйте на окно без обработки. [Документация NVIDIA CDI](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) · [Диагностика NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html).

## Обновление действующего сервера

### Обновление из GitHub

На тестовом сервере используйте рабочий Git-каталог `/opt/bus-passenger-counter` с веткой `server`. Сборка выполняется в том же каталоге. В первый раз после подключения TensorRT потребуется прогрев движков. Повторный запуск прогрева с тем же окружением выводит `"reused": true`. Том `archive_engines` сохраняется при пересоздании контейнера.

На Ubuntu под root:

```bash
cd /opt/bus-passenger-counter
docker compose exec -T archive_scheduler python -c 'import json,time; from pathlib import Path; s=json.loads(Path("/app/webstate/dispatcher.json").read_text()); print(s); raise SystemExit(0 if s["active"] == 0 and 0 <= time.time()-s["updated"] < 30 else 1)' &&
docker compose stop archive_scheduler &&
git pull --ff-only origin server &&
python3 -m tools.verify_release &&
python3 -m tools.prepare_archive_web_release
```

Команда сохраняет текущее состояние и существующий CDI последним в `COMPOSE_FILE`. Лимит в режиме TensorRT настраивается через `ARCHIVE_TENSORRT_MAX_WORKERS`, по умолчанию три. Теги образов содержат ревизию релиза. Если на хосте уже используется образ `bus-passenger-counter:archive-base`, Compose переиспользует его при сборке планировщика.

```bash
cd /opt/bus-passenger-counter
nohup bash -ec '
  docker image inspect bus-passenger-counter:archive-base >/dev/null 2>&1 ||
    docker build -t bus-passenger-counter:archive-base .
  docker compose build web archive_scheduler
  docker compose run --rm --no-deps -T archive_scheduler python -m tools.archive_engines
  echo UPDATE_OK
' </dev/null > /root/bus-counter-update.log 2>&1 &
```

После `UPDATE_OK` команда `docker compose up -d --wait postgres web caddy archive_scheduler` поднимет кабинет и очередь с прежними данными.

### Повтор трёх уже обработанных записей

Если нужен чистый повтор, после `UPDATE_OK` запустите следующие команды при остановленном планировщике. Новые тома PostgreSQL, кабинета и задач подключаются в том же Git-каталоге. Общий том видео, прежние БД и сертификаты остаются. В тестовом кабинете понадобятся отдельные администратор и карточка автобуса.

```bash
cd /opt/bus-passenger-counter
test ! -e .env.before-three &&
cp -p .env .env.before-three &&
docker compose stop archive_scheduler web &&
python3 -m tools.prepare_archive_web_release --fresh &&
docker compose up -d --wait postgres &&
docker compose run --rm --no-deps -T web_setup &&
docker compose up -d --wait web caddy &&
docker compose exec web python manage_web.py createsuperuser
```

Слой чистого прогона выставляет 3 воркера, 1 поток, 6 CPU, 24 ГиБ и NVDEC, даже если в перенесённом `.env` указан лимит 4. Прогретые движки остаются в общем томе.

Откройте кабинет, добавьте тестовый автобус и загрузите три исходных MP4 отдельными загрузками. Для примера выберите CAM_DOOR_02 (16.11.2026), CAM_DOOR_03 (20.11.2026) и CAM_DOOR_04 (21.11.2026). Контроль — 320 718, 359 763 и 385 427 кадров. После успешного прогрева и завершения всех трёх загрузок выполните:

```bash
cd /opt/bus-passenger-counter
docker compose exec -T web python manage_web.py export_archive_three --ready &&
docker compose up -d --no-deps --wait archive_scheduler &&
docker compose exec -T archive_scheduler python -c 'import json; from pathlib import Path; s=json.loads(Path("/app/webstate/dispatcher.json").read_text()); print(s); raise SystemExit(s["capacity"] != 3)'
```

Следите за обработкой в кабинете или командой `docker compose exec -T web python manage_web.py export_archive_three --status`. После завершения скачайте CSV со страниц записей и сделайте один архив на сервере:

```bash
cd /opt/bus-passenger-counter
docker compose exec -T archive_scheduler python manage_web.py export_archive_three > /root/a2000-web-three.tar.gz
tar -tzf /root/a2000-web-three.tar.gz
```

В кабинете с прежней историей добавьте `--jobs` и три номера заданий из веб-интерфейса. При несовпадении данных команда сохраняет архив и сообщает об этом в stderr. Проверьте `complete` в `summary.json`, итоги и причины в `jobs.json`. Основное время считается от первого старта до последней подтверждённой доставки в PostgreSQL. Отдельно указано время от готовности последнего MP4. Сравнение ускорения требует CUDA-прогона тех же трёх записей.

Для возврата к прежним данным дождитесь `active=0`. В SSH из того же каталога остановите очередь и веб, восстановите конфигурацию томов и поднимите сервисы. Результаты теста сохранятся в выделенных томах.

```bash
cd /opt/bus-passenger-counter
test -f .env.before-three &&
docker compose stop archive_scheduler web &&
cp -p .env.before-three .env &&
docker compose config --quiet &&
docker compose up -d --wait postgres web caddy archive_scheduler
```

### Обновление с сохранением БД

Дождитесь `active=0` и сохраните PostgreSQL, служебную SQLite и приватные файлы окружения. Сохраняйте исходное имя проекта, список слоёв Compose, тома и сертификаты Caddy. В Git-каталоге ветки `server` используйте `git pull --ff-only origin server`. Для установки без `.git` скачайте и проверьте релиз в отдельном каталоге, затем перенесите в рабочий каталог файлы из `git archive`. Проверьте рабочую копию командой `python3 -m tools.verify_release`.

Для обновления кода одного воркера достаточно `docker compose build archive_scheduler` и `docker compose up -d --no-deps --force-recreate --wait archive_scheduler`. Если релиз меняет веб-кабинет или его миграции, пересоберите `web` и дождитесь его состояния `healthy` перед запуском очереди. При переходе между NVDEC и OpenCV завершите начатые задания. Декодер входит в конфигурацию контрольных точек, от которой зависит возобновление.
