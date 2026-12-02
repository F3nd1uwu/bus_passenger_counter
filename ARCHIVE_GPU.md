# Архивная очередь на NVIDIA RTX A2000

Стенд использует RTX A2000, Core i3‑14100, 32 ГБ RAM, два NVMe по 1 ТБ и Ubuntu 24.04. Перед испытанием зафиксируйте объём VRAM, доступный объём дисков и версию драйвера. RTX A2000 выпускается с 6 и 12 ГБ VRAM. [Характеристики NVIDIA](https://www.nvidia.com/en-us/products/workstations/rtx-a2000/)

## Запуск

Подготовьте `.env` и `.env.web` для штатной архивной очереди. На хосте нужны Docker Engine, Compose, драйвер NVIDIA с поддержкой CUDA 13 и NVIDIA Container Toolkit. GPU-образ использует ONNX Runtime 1.31.1, CUDA 13 и cuDNN 9. [Настройка NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) · [Совместимость ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
docker build -t bus-passenger-counter:archive-base .
export COMPOSE_FILE=docker-compose.yml:docker-compose.web.yml:docker-compose.archive.yml:docker-compose.archive-gpu.yml
export ARCHIVE_MAX_WORKERS=4
export ARCHIVE_CPU_BUDGET=6
export ARCHIVE_POOL_MEMORY=24g
export ARCHIVE_PARALLEL_CAMERA_DAYS=1
docker compose config --quiet
docker compose build web archive_scheduler
docker compose run --rm --no-deps archive_scheduler python -m tools.check_archive_cuda
docker compose up -d --wait postgres
docker compose run --rm --no-deps web_setup
docker compose up -d --wait web
```

На существующей установке перед обновлением остановите архивную очередь и сохраните резервные копии PostgreSQL и состояния кабинета. `web_setup` подготавливает доступ к PostgreSQL. Миграции Django применяются при запуске `web`. При первой настройке создайте администратора командой `docker compose exec web python manage_web.py createsuperuser`. Запустите очередь с `docker compose up -d archive_scheduler`.

Проверка CUDA подтверждает по профилю ONNX Runtime, что вычислительные ядра трёх моделей исполняются на GPU. GPU-образ по умолчанию использует FFmpeg/NVDEC через PyAV и для карты часов, и для подсчёта. Кадры карты часов скачиваются в RAM, когда нужно распознать экранную отметку. OCR, конвертация кадров в BGR, трекинг и работа с БД выполняются на CPU. Для NVDEC контейнер запрашивает возможность `video` у NVIDIA Container Toolkit.

Для проверки доступности декодера можно прочитать один кадр из исходного файла внутри контейнера:

```bash
docker compose run --rm --no-deps archive_scheduler \
  python -m tools.check_archive_cuda --video /app/uploads/UUID.mp4
```

Для нового задания можно явно выбрать прежний декодер через `ARCHIVE_VIDEO_DECODE_BACKEND=opencv`. Ошибка NVDEC останавливает попытку с диагностикой в журнале воркера. При смене режима дождитесь завершения начатых заданий. Декодер входит в конфигурацию контрольных точек. При возобновлении NVDEC последовательно декодирует до сохранённого кадра, чтобы сохранить точный порядковый номер.

После обновления файлов развёртывания на существующем сервере экспортируйте значения выше, чтобы заменить прежние лимиты из `.env`. Используйте текущий проект Compose с GPU-слоем. При `active=0` выполните `docker compose build archive_scheduler` и `docker compose up -d --no-deps --force-recreate archive_scheduler`. Проверьте `ARCHIVE_CPU_BUDGET=6` в окружении контейнера, `capacity=4` в `/app/webstate/dispatcher.json` и лимит 24 ГиБ в `docker stats`.

## Производительность

Для полного сравнения используйте те же четыре записи, что и в базовом прогоне. Поставьте их в отдельную тестовую очередь с чистыми SQLite, PostgreSQL и состоянием воркеров. Дождитесь готовности всех файлов, затем запустите четыре воркера с общей квотой 6 логических CPU и лимитом RAM 24 ГиБ. Сохраните время партии, длительность подготовки часов и подсчёта, пиковый расход RAM и VRAM и выгрузку событий. Сравните события по камере, направлению, времени и причине учёта. Сравнение с первым прогоном покажет совместный эффект NVDEC и новых лимитов CPU и RAM.

Для приёмки выполните два полных прогона 14 записей в отдельных тестовых окружениях без готовых карт часов и контрольных точек. Дождитесь готовности всех файлов перед запуском диспетчера. Используйте `python manage_web.py measure_archive_batch <14 UUID загрузок>` для замера по очереди и отдельно проверьте запись событий в PostgreSQL и доступность 14 CSV. Отсчёт идёт от готовности последнего файла. Приёмочный предел составляет 4 часа, цель — 3 часа.
