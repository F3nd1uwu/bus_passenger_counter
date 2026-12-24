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

### Профилирование трёх видео на A2000

`ARCHIVE_PROFILE=1` включает профиль штатного воркера. По умолчанию он выключен. `ARCHIVE_VISION_PROFILE` выбирает профиль обработки, по умолчанию `test2`. Профиль замера сохраняет агрегаты по попыткам и непересекающиеся окна примерно по 30 секунд. Длительности измеряются на хосте и могут включать ожидание GPU. Синхронизация CUDA и дополнительные вычисления для хронометража не вводятся.

Все блоки SSH выполняйте под root из `/opt/bus-passenger-counter`. Проверьте ветку командой `git branch --show-current`. Если рабочий каталог был распакован из поставки и пока не содержит Git, привяжите его один раз к соответствующей ревизии без повторного клонирования:

```bash
cd /opt/bus-passenger-counter
bash -ec '
  test ! -e .git
  python3 -m tools.verify_release
  blob=$(git hash-object release.json)
  git init -b server
  git remote add origin https://github.com/F3nd1uwu/bus_passenger_counter.git
  git fetch origin server
  base=$(for rev in $(git log origin/server --format=%H -- release.json); do
    if [ "$(git rev-parse "$rev:release.json")" = "$blob" ]; then printf "%s\n" "$rev"; break; fi
  done)
  test -n "$base"
  git reset --mixed "$base"
  git diff --quiet
  git branch --set-upstream-to=origin/server server
'
```

Дождитесь `active=0`, остановите диспетчер и обновите существующий checkout. Для повтора ранее принятых MP4 используйте отдельное состояние. Резервный `.env.before-three` остаётся доступным. Для возврата после этого замера сохраните ещё одну копию текущего окружения:

```bash
cd /opt/bus-passenger-counter
bash -ec '
  test "$(git branch --show-current)" = server
  docker compose exec -T archive_scheduler python -c "import json,time; from pathlib import Path; s=json.loads(Path(\"/app/webstate/dispatcher.json\").read_text()); print(s); raise SystemExit(0 if s[\"active\"] == 0 and 0 <= time.time()-s[\"updated\"] < 30 else 1)"
  docker compose stop archive_scheduler
  git pull --ff-only origin server
  python3 -m tools.verify_release
  backup=$(mktemp .env.before-profile.XXXXXX)
  cat .env > "$backup"
  printf "%s\n" "$backup" > /root/bus-counter-profile-env.path
  ARCHIVE_PROFILE=1 python3 -m tools.prepare_archive_web_release --fresh
  docker compose config --format json | python3 -c "import json,sys; e=json.load(sys.stdin)[\"services\"][\"archive_scheduler\"][\"environment\"]; print({k:e[k] for k in (\"ARCHIVE_PROFILE\",\"ARCHIVE_MAX_WORKERS\",\"ARCHIVE_THREADS_PER_WORKER\",\"ARCHIVE_VIDEO_DECODE_BACKEND\")}); raise SystemExit(e[\"ARCHIVE_PROFILE\"] != \"1\" or e[\"ARCHIVE_MAX_WORKERS\"] != \"3\")"
'
```

Сборка и прогрев идут до переключения веб-кабинета. Старые поколения движков остаются в общем томе. Изменение кода адаптеров может потребовать один новый прогрев.

```bash
cd /opt/bus-passenger-counter
nohup bash -ec '
  docker compose build web archive_scheduler
  docker compose run --rm --no-deps -T archive_scheduler python -m tools.archive_engines
  echo WARM_OK
' </dev/null > /root/bus-counter-profile-warm.log 2>&1 &
```

После `WARM_OK` в логе переключите сайт на чистое состояние. Прежний кабинет доступен до этой операции и вернётся после восстановления его окружения. Новый кабинет требует тестового администратора и автобус. Таблицы старого кабинета, видео, сертификаты и кеши остаются в своих томах.

```bash
cd /opt/bus-passenger-counter
grep -qx WARM_OK /root/bus-counter-profile-warm.log &&
docker compose stop web &&
docker compose up -d --wait postgres &&
docker compose run --rm --no-deps -T web_setup &&
docker compose up -d --wait web caddy &&
docker compose exec web python manage_web.py createsuperuser
```

В браузере загрузите записи от 16.11, 20.11 и 21.11.2026 с идентификаторами последнего прогона `CAM_DOOR_01`, `CAM_DOOR_02` и `CAM_DOOR_03` соответственно. Контрольные итоги — 1 065 908 кадров, 1 322 входа и 1 179 выходов. При пустых тестовых томах карты часов строятся заново. Затем запустите очередь:

```bash
cd /opt/bus-passenger-counter
docker compose exec -T web python manage_web.py export_archive_three --ready &&
docker compose up -d --no-deps --wait archive_scheduler &&
docker compose exec -T archive_scheduler cat /app/webstate/dispatcher.json
```

Проверьте `capacity: 3` и `profiling: true`. Первые окна видны командой `docker compose exec -T archive_scheduler find /app/state/jobs -name profile-windows.jsonl`. После завершения:

```bash
cd /opt/bus-passenger-counter
out=$(mktemp /root/a2000-web-profile-XXXXXX.tar.gz)
docker compose exec -T archive_scheduler python manage_web.py export_archive_three --require-profile > "$out"
printf 'Архив: %s\n' "$out"
tar -tzf "$out"
tar -xOzf "$out" summary.json
```

При расхождениях сохраните этот же архив. `complete` отражает общую сверку, `profile_complete` — проверку профиля. `profile.json` содержит итоги, схему вложенности и настройки, а `profile_windows.jsonl` — окна. Суммы за кадр и вложенные вызовы показывают разные срезы. Короткие окна возникают при переключении фаз и завершении попытки. При повторах фактически выполненные кадры могут пересекаться между попытками. Для покрытия считаются уникальные сохранённые порядковые номера. `decoder_pct: null` означает, что загрузка NVDEC недоступна. Начало и конец партии берутся из штатных подтверждений запуска и доставки.

В Windows PowerShell вставьте полный путь, напечатанный на сервере:

```powershell
$archive = Read-Host "Путь к архиву на сервере"
scp "root@5.188.159.38:$archive" "$env:USERPROFILE\Downloads\a2000-web-profile.tar.gz"
```

После выгрузки верните кабинет и выключите профилирование в SSH. Остановка требует свежего `active=0`. Тестовые тома сохраняются.

```bash
cd /opt/bus-passenger-counter
bash -ec '
  backup=$(cat /root/bus-counter-profile-env.path)
  test -f "$backup"
  docker compose exec -T archive_scheduler python -c "import json,time; from pathlib import Path; s=json.loads(Path(\"/app/webstate/dispatcher.json\").read_text()); print(s); raise SystemExit(0 if s[\"active\"] == 0 and 0 <= time.time()-s[\"updated\"] < 30 else 1)"
  docker compose stop archive_scheduler web
  cp -p "$backup" .env
  ARCHIVE_PROFILE=0 python3 -m tools.prepare_archive_web_release
  docker compose up -d --wait postgres web caddy archive_scheduler
'
```

### Пакет YOLO из четырёх кадров на A2000

`ARCHIVE_YOLO_BATCH=4` включает пакетный YOLO TensorRT для архивного `test2` с NVDEC, `FRAME_STRIDE=1` и профилированием для выгрузки. По умолчанию используется `ARCHIVE_YOLO_BATCH=1`. ReID, ассоциация треков, жилетка и события применяются последовательно по исходным кадрам. На границах времени, восстановления и при EOF возможен неполный пакет. Размеры входа модели контролируются при фактическом вызове сессии. Профиль TensorRT фиксирует `min=1`, `opt=4`, `max=4` по оси batch и сохраняет прямоугольный letterbox Ultralytics.

1. В SSH обновите существующий checkout. Дождитесь свежего статуса без активных задач. У каждого замера своя резервная копия окружения, её путь выведет команда. Отдельные тома используются для БД, истории кабинета и состояния задач. CDI остаётся последним, видео и кеши движков используют прежние тома.

   ```bash
   cd /opt/bus-passenger-counter
   bash -e <<'BASH'
   test "$(git branch --show-current)" = server
   docker compose exec -T archive_scheduler python -c 'import json,time; from pathlib import Path; s=json.loads(Path("/app/webstate/dispatcher.json").read_text()); age=time.time()-s["updated"]; print(s, "age_s", round(age,1)); raise SystemExit(s["active"] != 0 or not 0 <= age < 30)' </dev/null
   docker compose stop archive_scheduler
   git pull --ff-only origin server
   python3 -m tools.verify_release
   backup=$(mktemp .env.before-yolo-batch4.XXXXXX)
   cat .env > "$backup"
   printf '%s\n' "$backup" > /root/bus-counter-yolo-batch4-env.path
   ARCHIVE_PROFILE=1 ARCHIVE_YOLO_BATCH=4 python3 -m tools.prepare_archive_web_release --fresh
   BASH
   ```

2. Соберите образы и прогрейте движки. Прогрев проверяет реальное исполнение TensorRT для входов 1, 2, 3 и 4, затем повторяет их с готовым кешем и проверяет хеши. Движок OSNet берётся из совместимого кеша batch=1, когда он доступен.

   ```bash
   cd /opt/bus-passenger-counter
   warm="bus-counter-yolo-batch4-warm-$(date -u +%Y%m%dT%H%M%SZ)"
   nohup bash -ec '
   docker compose build web archive_scheduler
   docker compose run --no-deps -T --name "$1" archive_scheduler python -m tools.archive_engines
   echo WARM_OK
   ' _ "$warm" </dev/null > /root/bus-counter-yolo-batch4-warm.log 2>&1 &
   tail -f /root/bus-counter-yolo-batch4-warm.log
   ```

3. После `WARM_OK` переключите сайт на тестовую БД. Войдите под созданным администратором, добавьте тестовый автобус и загрузите 16.11.2026 → CAM_DOOR_01, 20.11.2026 → CAM_DOOR_02, 21.11.2026 → CAM_DOOR_03. Прежняя история кабинета вновь станет доступна при возврате к сохранённому окружению.

   ```bash
   cd /opt/bus-passenger-counter
   grep -qx WARM_OK /root/bus-counter-yolo-batch4-warm.log &&
   docker compose stop web &&
   docker compose up -d --wait postgres &&
   docker compose run --rm --no-deps -T web_setup &&
   docker compose up -d --wait web caddy &&
   docker compose exec web python manage_web.py createsuperuser
   ```

4. Когда все загрузки будут готовы, запустите проверку и очередь одним фоновым блоком. Проверка берёт до 32 одинаковых кадров из второй готовой загрузки, сравнивает YOLO после NMS на одном готовом движке, пишет только агрегаты в состояние выгрузки. Время подготовки пробы хранится отдельно. Обе штатные метрики от старта и от READY сохраняются. Если нужна другая точка в записи, добавьте `--probe-start НОМЕР_КАДРА` к `--probe-yolo`.

   ```bash
   cd /opt/bus-passenger-counter
   nohup bash -ec '
   docker compose exec -T web python manage_web.py export_archive_three --ready
   docker compose run --rm --no-deps -T archive_scheduler python manage_web.py export_archive_three --probe-yolo
   docker compose up -d --no-deps --wait archive_scheduler
   docker compose exec -T archive_scheduler python -c "import json; from pathlib import Path; s=json.loads(Path(\"/app/webstate/dispatcher.json\").read_text()); print(s); raise SystemExit(not (s[\"capacity\"] == 3 and s[\"profiling\"] and s[\"yolo_batch\"] == 4))"
   ' </dev/null > /root/bus-counter-yolo-batch4-start.log 2>&1 &
   tail -f /root/bus-counter-yolo-batch4-start.log
   ```

   Фактические вызовы по четыре кадра появятся в `profile-windows.jsonl` после первых окон подсчёта. Из SSH проверьте `docker compose exec -T archive_scheduler sh -c 'grep -o "\"count:4:full\": *\[[^]]*\]" /app/state/jobs/*/*/profile-windows.jsonl | head'`. Полный непрерывный проход даёт 80 180, 89 941, 96 357 вызовов для трёх видео без кадров восстановления. Проверяйте число обработанных кадров и причины дополнительных хвостов по профилю.

5. После обработки выгрузите один архив. `yolo_batch_probe.json` содержит сравнение боксов, классов и confidence. `profile.json` и `profile_windows.jsonl` содержат реальные вызовы и оценку распределения времени YOLO по сценам. Сохраните тот же архив при неполном профиле.

   ```bash
   cd /opt/bus-passenger-counter
   out=$(mktemp /root/a2000-yolo-batch4-XXXXXX.tar.gz)
   docker compose exec -T archive_scheduler python manage_web.py export_archive_three --require-profile > "$out"
   printf 'Код экспорта: %s\nАрхив: %s\n' "$?" "$out"
   tar -tzf "$out"
   tar -xOzf "$out" summary.json
   ```

   В Windows PowerShell вставьте полный путь с сервера.

   ```powershell
   $archive = Read-Host "Путь к архиву на сервере"
   scp "root@5.188.159.38:$archive" "$env:USERPROFILE\Downloads"
   ```

6. После выгрузки верните batch=1 и прежний кабинет. Остановка требует свежего `active=0`. Тестовые тома остаются доступны.

   ```bash
   cd /opt/bus-passenger-counter
   bash -e <<'BASH'
   backup=$(cat /root/bus-counter-yolo-batch4-env.path)
   test -f "$backup"
   docker compose exec -T archive_scheduler python -c 'import json,time; from pathlib import Path; s=json.loads(Path("/app/webstate/dispatcher.json").read_text()); age=time.time()-s["updated"]; print(s, "age_s", round(age,1)); raise SystemExit(s["active"] != 0 or not 0 <= age < 30)' </dev/null
   docker compose stop archive_scheduler web
   cp -p "$backup" .env
   ARCHIVE_YOLO_BATCH=1 python3 -m tools.prepare_archive_web_release
   docker compose up -d --wait postgres web caddy archive_scheduler
   BASH
   ```

### Предварительное чтение NVDEC для YOLO Batch 4

Для этого опыта используйте порядок из раздела «Пакет YOLO из четырёх кадров на A2000». В шаге обновления сохраните текущий `.env` в отдельную копию и добавьте третий флаг:

```bash
backup=$(mktemp .env.before-read-ahead.XXXXXX)
cat .env > "$backup"
printf '%s\n' "$backup" > /root/bus-counter-read-ahead-env.path
ARCHIVE_READ_AHEAD=1 ARCHIVE_YOLO_BATCH=4 ARCHIVE_PROFILE=1 python3 -m tools.prepare_archive_web_release --fresh
```

Сборка, загрузка трёх видео и проба остаются в том же порядке. В отчёте прогрева проверьте `"reused": true` и прежний ключ поколения Batch 4. Для сравнения с историческим прогоном `9f7d493` ключ начинается на `b09af541`. Карты времени строятся в новых томах. После READY и пробы запустите диспетчер и проверьте `capacity=3`, `yolo_batch=4`, `profiling=true` и `read_ahead=true`.

Выгрузите `export_archive_three --require-profile` под уникальным именем `/root/a2000-read-ahead-XXXXXX.tar.gz`. Ожидаются `complete=true`, `profile_complete=true`, `read_ahead=true` и 1 065 908 кадров. `profile.json` сводит счётчики по трём заданиям, а `profile_windows.jsonl` содержит окна. `read` и `transferred` включают кадры восстановления. `applied` считает только применённые кадры основного прохода. `max_depth` ограничена четырьмя кадрами, включая формируемый пакет. `reader_read`, `video_open_and_seek`, `reader_copy` и `reader_wait_full` относятся к читающему потоку и исключены из суммы последовательных этапов. `reader_wait_data` показывает ожидание основным потоком. Длительности читающего потока относятся к окну, в котором соответствующая операция завершилась.

Для возврата к прежнему кабинету после экспорта выполните шаг возврата из раздела Batch 4 с путём `/root/bus-counter-read-ahead-env.path`, заменив строку подготовки на:

```bash
ARCHIVE_READ_AHEAD=0 ARCHIVE_YOLO_BATCH=4 python3 -m tools.prepare_archive_web_release
```

Режим без предварительного чтения использует тот же кеш Batch 4, прежние тома кабинета и прежнюю резервную копию окружения. Тома опыта сохраняются.

### Запуск предварительного чтения на входе в инференс YOLO

`ARCHIVE_READ_AHEAD_START=early` сохраняет порядок предыдущего замера. `inference` доступен с архивным NVDEC, Batch 4 и `ARCHIVE_READ_AHEAD=1`. Декодер получает разрешение прочитать следующий пакет после проверки подготовленного тензора, перед вызовом ONNX Runtime. Время выдачи разрешения входит в таймер инференса YOLO. Счётчики `reader_grants` и `reader_granted_frames` сравниваются с `yolo_session_runs` и `yolo_session_frames`. Они включают пакеты восстановления с контрольной точки. Прогрев и проба не выдают разрешений.

Следуйте порядку Batch 4. В блоке обновления после проверки `active=0`, остановки, `git pull --ff-only origin server` и проверки релиза замените сохранение окружения и подготовку на:

```bash
backup=$(mktemp .env.before-read-ahead-inference.XXXXXX)
cat .env > "$backup"
printf '%s\n' "$backup" > /root/bus-counter-read-ahead-inference-env.path
ARCHIVE_READ_AHEAD_START=inference ARCHIVE_READ_AHEAD=1 ARCHIVE_YOLO_BATCH=4 ARCHIVE_PROFILE=1 python3 -m tools.prepare_archive_web_release --fresh
```

При проверке движков ожидаются `"reused": true` и тот же ключ `b09af541…`. После загрузки, READY и штатной пробы проверьте `"read_ahead_start": "inference"` в статусе диспетчера. Уникальный архив `/root/a2000-read-ahead-inference-XXXXXX.tar.gz` создаётся той же командой `export_archive_three --require-profile`. В `summary.json` проверьте `complete`, `profile_complete`, `read_ahead_start` и 1 065 908 кадров.

Для возврата после экспорта используйте блок восстановления Batch 4 с путём `/root/bus-counter-read-ahead-inference-env.path`, подставив:

```bash
ARCHIVE_READ_AHEAD_START=early ARCHIVE_READ_AHEAD=1 ARCHIVE_YOLO_BATCH=4 python3 -m tools.prepare_archive_web_release
```

### Обновление с сохранением БД

Дождитесь `active=0` и сохраните PostgreSQL, служебную SQLite и приватные файлы окружения. Сохраняйте исходное имя проекта, список слоёв Compose, тома и сертификаты Caddy. В Git-каталоге ветки `server` используйте `git pull --ff-only origin server`. Для установки без `.git` скачайте и проверьте релиз в отдельном каталоге, затем перенесите в рабочий каталог файлы из `git archive`. Проверьте рабочую копию командой `python3 -m tools.verify_release`.

Для обновления кода одного воркера достаточно `docker compose build archive_scheduler` и `docker compose up -d --no-deps --force-recreate --wait archive_scheduler`. Если релиз меняет веб-кабинет или его миграции, пересоберите `web` и дождитесь его состояния `healthy` перед запуском очереди. При переходе между NVDEC и OpenCV завершите начатые задания. Декодер входит в конфигурацию контрольных точек, от которой зависит возобновление.
