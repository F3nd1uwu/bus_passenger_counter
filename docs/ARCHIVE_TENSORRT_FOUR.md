# A/B на четырёх разных записях RTX A2000

Используется экспериментальный образ `bus-passenger-counter-archive:a2000-tensorrt-fp16` с предыдущего теста. Если образа нет, сначала выполните [его сборку](ARCHIVE_TENSORRT_AB.md#2-собрать-отдельный-образ). Новому сценарию достаточно одного файла. Оба варианта работают в одном отдельном контейнере с лимитом 6 CPU и 24 ГиБ, четырьмя процессами по одному потоку и томами действующего планировщика на чтение.

## 1. Передать сценарий из Windows CMD

```cmd
cd /d D:\Code\Python\bus_passenger_counter
scp tools\archive_tensorrt_ab.py root@5.188.159.38:archive_tensorrt_ab.py
ssh root@5.188.159.38
```

## 2. Подготовить интервалы на сервере

Из `gpu-run2-jobs.csv` известны четыре исходных задания и загрузки. В `gpu-run2-events.csv` есть время события, но нет номера кадра. Ниже ориентиры по этой выгрузке, время указано в UTC:

- CAM_DOOR_01, задание 1. Кадры `0–9999`, известный одиночный вход на кадре 901.
- CAM_DOOR_02, задание 2. 16 ноября 2026 около 09:37:30, в пятиминутке 09:35–09:40 учтено 17 входов.
- CAM_DOOR_03, задание 3. 20 ноября 2026 около 04:12:30, в пятиминутке 04:10–04:15 учтено 17 выходов.
- CAM_DOOR_04, задание 4. 21 ноября 2026 около 02:35:00, внутри интервала 02:21–02:53 без экспортированных событий. Проверьте, что сцена действительно спокойная.

В Bash следующий блок создаёт черновик по ближайшему наблюдению в карте часов. Используйте действующий каталог Compose. Если номера заданий или UUID в текущем хранилище отличаются, замените их в блоке. Проверьте сцены по записи и при необходимости отредактируйте границы в `$HOME/a2000-four.json`.

```bash
cd /opt/bus-passenger-counter
cid=$(docker compose ps -q archive_scheduler)
test -n "$cid" || { echo 'Проверьте каталог Compose'; exit 1; }
docker exec -i "$cid" python - > "$HOME/a2000-four.json" <<'PY'
from datetime import datetime
import json
from pathlib import Path
from core.camera_clock import ClockMap

rows = [
    ("CAM_DOOR_01", 1, "c5d8a208-1bef-4f8b-ae3c-7c507beae31b", None, "single IN"),
    ("CAM_DOOR_02", 2, "bc123046-5002-470a-8ca6-291bb62f5b99", "2026-11-16T09:37:30+00:00", "dense IN"),
    ("CAM_DOOR_03", 3, "359d8b91-0ad6-4ead-b0f8-c1aea3652bb4", "2026-11-20T04:12:30+00:00", "OUT"),
    ("CAM_DOOR_04", 4, "fd021c63-c909-4f1c-bec2-15440f280921", "2026-11-21T02:35:00+00:00", "quiet"),
]
manifest = []
for camera, job, upload, when, scene in rows:
    video = Path(f"/app/uploads/{upload}.mp4")
    clock = Path(f"/app/state/jobs/{job}/clock.json")
    if not video.is_file():
        raise SystemExit(f"Missing video: {video}")
    data = json.loads(clock.read_text())
    mapping = ClockMap(data)
    if when:
        target = datetime.fromisoformat(when)
        distance, center = min(
            ((abs((mapping.at(row["frame"], row["pts"])[0] - target).total_seconds()), row["frame"])
            for row in data["observations"]
            if row.get("timestamp") is not None and row.get("pts") is not None
            and 0 <= row["frame"] < mapping.end_frame and not mapping.is_excluded(row["frame"], row["pts"])),
            default=(float("inf"), 0),
        )
        if distance > 60:
            raise SystemExit(f"Job {job}: no close clock observation for {when}; set frames manually")
        start = max(0, min(center - 5000, mapping.end_frame - 10000))
    else:
        start = 0
    manifest.append(dict(camera=camera, video=str(video), clock=str(clock),
                         start=start, end=min(start + 9999, mapping.end_frame - 1), scene=scene))
print(json.dumps(manifest, indent=2))
PY
cat "$HOME/a2000-four.json"
```

Формат файла — JSON-массив из четырёх объектов. У каждого объекта `camera` — уникальная метка камеры, `video` и `clock` — абсолютные пути **в контейнере**, `start` и `end` — номера кадров от нуля включительно, `scene` — описание сцены. Для 10 000 кадров задайте `end = start + 9999`. Выбирайте интервалы без монтажных исключений карты. Если генератор не нашёл запись или наблюдение, заполните те же поля вручную. Номера кадров для трёх новых сцен из CSV определить точно нельзя.

## 3. Запустить и скачать архив

Дождитесь `active=0` и окна без новых заданий. Скрипт проверяет свежесть статуса диспетчера и `capacity=4`. Запускать под root из каталога Compose:

```bash
cd /opt/bus-passenger-counter
python3 "$HOME/archive_tensorrt_ab.py" "$HOME/a2000-four.json"
```

Если GPU на этом сервере подключается через NVIDIA CDI, добавьте `--cdi` к команде. Сценарий последовательно прогревает TensorRT на первом кадре каждой записи. Во время замеров у каждой камеры собственный кеш. Изменение кеша прерывает эксперимент, чтобы сборка движка не смешивалась с тёплыми замерами. Пары запускаются в порядке CUDA → TensorRT, TensorRT → CUDA, CUDA → TensorRT.

Скрипт печатает каталог результатов при старте и точный путь к единственному `.tar.gz` при завершении, в том числе при ошибке замера. Из второй SSH-сессии можно смотреть `docker.log` в напечатанном каталоге. При неуспехе сохраните этот архив, прежде чем запускать повтор.

Выйдите из SSH командой `exit`. Из Windows CMD подставьте точный путь из строки `Archive:`:

```cmd
scp root@5.188.159.38:/root/a2000-tensorrt-four-XXXXXXXX.tar.gz "%USERPROFILE%\Downloads"
```

## Что смотрит аналитик

- `comparison.json` содержит три парных времени, ускорения, медиану и различия событий по камерам. Совпадение учитывает порядок и все поля, кроме `event_id` и `identity_id`. После точного сопоставления кандидаты на сдвиг выбираются по направлению и взаимно ближайшему кадру в пределах 25 кадров. Берётся `crossing_frame`, при его отсутствии — `frame`. Неоднозначные пары остаются в списках пропусков и добавлений. Кандидатов на сдвиг можно сверить по видео.
- `pair-*/group.json` содержит общее время, FPS группы, статусы процессов и тайминги по камерам. Общее время включает запуск четырёх процессов, проверку хешей и начальный декод до выбранного интервала. NVDEC доходит до позднего кадра в порядке показа, поэтому сравнивайте также `steady_fps`, который исключает первый кадр.
- JSON каждого процесса содержит события, а файлы `.ort_*.json` подтверждают фактически выполненные узлы первого предсказания. `gpu-dmon.txt` привязывается к UTC-границам групп. Дельты `cpu.stat`, включая throttling, лежат в `group.json`, если доступны на хосте. Сырые записи и кеш TensorRT в архив не входят.

## Раздельный замер ReID на CAM_DOOR_02 и CAM_DOOR_03

Используются прежние интервалы `130125–140124` и `60125–70124` включительно. Каждый из четырёх замеров запускает две камеры одновременно. После пары «выкл. → вкл.» идёт пара «вкл. → выкл.». Оба режима используют CUDA FP32 и одинаковые ресурсы. Скрипт проверяет кадры и провайдер YOLO, затем сравнивает порядок и поля событий без случайных `event_id` и `identity_id`.

Из Windows CMD отправьте три файла в одном архиве. Сценарий подмонтирует обновлённый оценщик и ReID только в экспериментальный контейнер с существующим образом.

```cmd
cd /d D:\Code\Python\bus_passenger_counter
tar -czf "C:\Users\fullfocus\Downloads\a2000-reid-src.tar.gz" tools/archive_tensorrt_ab.py tools/evaluate_clip.py core/reid.py
scp "C:\Users\fullfocus\Downloads\a2000-reid-src.tar.gz" root@5.188.159.38:a2000-reid-src.tar.gz
ssh root@5.188.159.38
```

На сервере извлеките точный манифест из архива состоявшегося A/B. При пустой очереди запустите замер через `nohup`, чтобы он продолжился после обрыва SSH.

```bash
cd /opt/bus-passenger-counter
work=$(mktemp -d "$HOME/a2000-reid-src-XXXXXXXX")
tar -xzf "$HOME/a2000-reid-src.tar.gz" -C "$work" &&
tar -xOzf "$HOME/a2000-tensorrt-four-octthfhu.tar.gz" result/manifest.json > "$work/manifest.json" &&
docker compose exec -T archive_scheduler cat /app/webstate/dispatcher.json
```

При `active=0` и `capacity=4` запустите. Для NVIDIA CDI добавьте `--cdi` после `--reid`.

```bash
log="$HOME/a2000-reid-$(date -u +%Y%m%dT%H%M%SZ).log"
nohup python3 "$work/tools/archive_tensorrt_ab.py" "$work/manifest.json" --reid > "$log" 2>&1 < /dev/null &
printf 'PID: %s\nЛог: %s\n' "$!" "$log"
```

После повторного подключения найдите строку `Archive:` в последнем логе:

```bash
tail -n 25 "$(ls -t "$HOME"/a2000-reid-*.log | head -n 1)"
```

Скачайте архив по напечатанному пути. Пример для Windows CMD:

```cmd
scp root@5.188.159.38:/root/a2000-reid-XXXXXXXX.tar.gz "C:\Users\fullfocus\Downloads\a2000-reid-XXXXXXXX.tar.gz"
```

В `reid_comparison.json` указаны совпадение событий, изменение времени после первого кадра, разница среднего времени ReID на кадр и накладные расходы по общему времени группы. В отчётах `reid-*-on/CAM_DOOR_*.json` поле `reid_profile` содержит число вызовов, валидных вырезок, гистограмму пакетов и суммы в наносекундах. Пакеты размера 0 отражены отдельно. `empty_crop_ns` входит в `crop_ns`. `session_run_ns` — время вызова на хосте, включая ожидание и возврат результата. Модельный прогрев при создании сессии в эти агрегаты не входит.

## Парный замер OSNet CUDA и TensorRT FP16

Обе камеры идут одновременно на прежних интервалах из манифеста. YOLO использует TensorRT FP16 в вариантах A и B. OSNet использует CUDA FP32 в A и TensorRT с разрешённым FP16 в B. Сценарий готовит независимый кеш ReID для каждой камеры, проверяет по профилям ORT исполнение обеих моделей и проверяет выходы OSNet на пакетах 1, 3 и 12. Пакеты больше 12 обрабатываются последовательными частями. Пустые пакеты обходят инференс.

Отправьте обновления из Windows CMD. Сценарий монтирует эти файлы на чтение в уже собранный экспериментальный образ.

```cmd
cd /d D:\Code\Python\bus_passenger_counter
tar -czf "C:\Users\fullfocus\Downloads\a2000-osnet-src.tar.gz" tools/archive_tensorrt_ab.py tools/evaluate_clip.py core/reid.py core/detector.py core/onnx_runtime.py
scp "C:\Users\fullfocus\Downloads\a2000-osnet-src.tar.gz" root@5.188.159.38:a2000-osnet-src.tar.gz
ssh root@5.188.159.38
```

При пустой очереди выполните один блок на сервере. Команда использует CDI, как в предыдущем замере, и продолжает работу при обрыве SSH.

```bash
nohup bash -c '
  set -e
  cd /opt/bus-passenger-counter
  work=$(mktemp -d "$HOME/a2000-osnet-src-XXXXXXXX")
  tar -xzf "$HOME/a2000-osnet-src.tar.gz" -C "$work"
  tar -xOzf "$HOME/a2000-tensorrt-four-octthfhu.tar.gz" result/manifest.json > "$work/manifest.json"
  exec python3 "$work/tools/archive_tensorrt_ab.py" "$work/manifest.json" --reid-fp16 --cdi
' > "$HOME/a2000-osnet.log" 2>&1 < /dev/null &
```

Прогон начинается с A → B. Если время группы B меньше, сценарий автоматически повторяет пару в порядке B → A. После измерений он сравнивает CUDA и TensorRT на одних и тех же входных массивах, до 256 вырезок на камеру, в отрезке вокруг первого события A. Этот проход идёт по одной камере и исключён из парных таймингов.

Проверяйте `tail -n 25 "$HOME/a2000-osnet.log"`. Скачайте один архив по точному пути из строки `Archive:`. В нём `osnet_comparison.json` содержит время пар и различия событий с A в качестве базы. В `group.json` лежат FPS, тайминги, гистограммы и выборочный пик занятой VRAM всей карты. `cosine.json` содержит число вырезок, минимум, среднее и первый процентиль по каждой камере. При ошибке архив сохраняет логи и результаты завершённых этапов.

## Прямой A/B двух моделей на четырёх камерах

Режим `--combined` берёт четыре интервала из прежнего манифеста и выполняет пары A → B и B → A. В каждом замере четыре процесса делят один GPU, 6 CPU и 24 ГиБ. В A YOLO и OSNet используют CUDA FP32. В B обе модели используют TensorRT с разрешённым FP16. Кеши обеих моделей прогреваются для каждой камеры перед замерами. Скрипт проверяет их стабильность, карты часов и профили ORT.

В Windows CMD отправьте пакет исходников для тестового контейнера. Используется уже собранный образ `bus-passenger-counter-archive:a2000-tensorrt-fp16`.

```cmd
cd /d D:\Code\Python\bus_passenger_counter
tar -czf "C:\Users\fullfocus\Downloads\a2000-combined-src.tar.gz" tools/archive_tensorrt_ab.py tools/evaluate_clip.py core/reid.py core/detector.py core/onnx_runtime.py
scp "C:\Users\fullfocus\Downloads\a2000-combined-src.tar.gz" root@5.188.159.38:a2000-combined-src.tar.gz
ssh root@5.188.159.38
```

При пустой очереди вставьте на сервере одну команду. Она берёт манифест из предыдущего архива и запускает замер через CDI в фоне.

```bash
nohup bash -c '
  set -e
  cd /opt/bus-passenger-counter
  work=$(mktemp -d "$HOME/a2000-combined-src-XXXXXXXX")
  tar -xzf "$HOME/a2000-combined-src.tar.gz" -C "$work"
  tar -xOzf "$HOME/a2000-tensorrt-four-octthfhu.tar.gz" result/manifest.json > "$work/manifest.json"
  exec python3 "$work/tools/archive_tensorrt_ab.py" "$work/manifest.json" --combined --cdi
' > "$HOME/a2000-combined.log" 2>&1 < /dev/null &
```

Проверяйте `tail -n 25 "$HOME/a2000-combined.log"` и скачайте единственный архив по пути из строки `Archive:`. В полном замере `result/combined_comparison.json` содержит две пары. В каталогах `result/combined-*` лежат четыре `group.json` с отметкой `completed`, временем группы, числом кадров, временем по файлам, YOLO/ReID и выборочным пиком VRAM. Там же исходные списки событий по камерам и профили ORT. При сбое архив включает частичные отчёты и диагностику, а прерванная группа остаётся с `completed=false`.

Разница событий считается относительно A. После точных совпадений отдельно выделяются записи, где изменился только `track_id`. Для остальных записей кандидаты на сдвиг должны иметь то же направление, быть взаимно ближайшими в пределах 25 кадров и иметь разницу времени пересечения до 2 секунд, когда время есть в обоих событиях. Сопоставленные изменения признака и причины учёта видны в полях различий. CAM_DOOR_03 проходит полный интервал из манифеста. Кадр 65279 и ручные 12 OUT / 2 IN остаются ориентирами для отдельной сверки из-за неопределённости начала эпизода у склейки.

## Сравнение 1–4 воркеров TensorRT FP16

Режим `--scaling` принимает архив прежнего A/B и находит четыре завершённые загрузки веб-кабинета по камере и SHA‑256 исходника. Карты часов берутся из найденных заданий. Вместо архива можно передать текущий четырёхкамерный JSON-манифест. В обоих случаях измеряются кадры 0–4999 каждой записи в порядке CAM_DOOR_01–04. Один экспериментальный контейнер использует 6 CPU, 24 ГиБ и один вычислительный поток на процесс. Для обеих моделей создаётся по одному общему прогретому кешу перед двумя сериями 1 → 2 → 3 → 4 и 4 → 3 → 2 → 1. Рабочие тома доступны контейнеру эксперимента для чтения.

Получите ветку `diploma` в отдельном каталоге по командам ниже, в разделе «Получение исходников из GitHub». Для запуска нужен образ `bus-passenger-counter-archive:a2000-tensorrt-fp16` и окно без задач рабочего планировщика:

```bash
nohup bash -c '
  cd /opt/bus-passenger-counter || exit
  exec python3 "$HOME/bus-passenger-counter-diploma/tools/archive_tensorrt_ab.py" \
    "$HOME/a2000-tensorrt-four-octthfhu.tar.gz" --scaling --cdi
' > "$HOME/a2000-scaling.log" 2>&1 < /dev/null &
```

```bash
tail -n 25 "$HOME/a2000-scaling.log"
result=$(sed -n 's/^Output directory: //p' "$HOME/a2000-scaling.log" | tail -n 1)
if [ -n "$result" ] && [ -f "$result/docker.log" ]; then tail -n 25 "$result/docker.log"; fi
```

Скачайте архив по пути из строки `Archive:`. В `scaling.json` лежат время и скорость групп, сравнения событий с одним воркером и разброс повторов. Режим признаётся самым быстрым, когда он выигрывает в обеих сериях и его наименьший выигрыш над каждым соперником превышает больший из двух разбросов повторов. При меньшем выигрыше поле `winner` равно `null`.

В `group.json` доступны времена процессов, стадий, интервалы общей обработки всеми N воркерами, пик VRAM по выборке и разница счётчиков CPU throttling. `gpu-dmon.txt` содержит временной ряд загрузки GPU и декодера. Время группы включает запуск процессов, аудит и проверку входа. FPS после первого кадра приведён отдельно. При ошибке замера архив содержит отчёты завершённых групп и логи сбоя.

## Сравнение 2–4 воркеров на загруженных интервалах

Режим `--scaling-busy` сохраняет границы интервалов из прямого A/B, а из веб-архива берёт новые UUID загрузок и контрольные суммы карт. Перед замерами файлы и карты проверяются по SHA‑256. Каждая группа обрабатывает 31 751 кадр. Порядок запуска всегда один: CAM_DOOR_02, CAM_DOOR_03, CAM_DOOR_01, CAM_DOOR_04. Серии идут как 2 → 3 → 4 и 4 → 3 → 2. События сравниваются с двумя воркерами без случайных UUID.

Обновите отдельную копию `diploma` из GitHub по командам ниже. При свободном сервере запустите в SSH:

```bash
nohup bash -c '
  exec 9>"$HOME/a2000-scaling-busy.lock"
  flock -n 9 || exit 75
  exec >"$HOME/a2000-scaling-busy.log" 2>&1
  cd /opt/bus-passenger-counter || exit
  exec python3 "$HOME/bus-passenger-counter-diploma/tools/archive_tensorrt_ab.py" \
    "$HOME/a2000-combined-3kqkn_hn.tar.gz" --scaling-busy \
    --web-archive "$HOME/a2000-web-astra.tar.gz" --cdi
' </dev/null >/dev/null 2>&1 &
```

```bash
tail -n 25 "$HOME/a2000-scaling-busy.log"
result=$(sed -n 's/^Output directory: //p' "$HOME/a2000-scaling-busy.log" | tail -n 1)
if [ -n "$result" ] && [ -f "$result/docker.log" ]; then tail -n 25 "$result/docker.log"; fi
```

Скачайте архив по пути из строки `Archive:`. В `group.json` время первого чтения включает открытие NVDEC, перемотку и получение первого кадра. Тайминги чтения, YOLO и ReID после первого кадра приведены отдельно. Для каждого интервала, когда все N воркеров считают кадры, там же есть прирост кадров, разница `cpu.stat` и до десяти самых активных именованных потоков на камеру. CPU-замер использует снимки раз в 0,5 с и показывает фактическое покрытие внутри интервала. В дельты по потокам входят пары соседних снимков, где поток виден с обеих сторон. В `cpu-samples.json` сохранены исходные снимки, а в `gpu-dmon.txt` — загрузка GPU и декодера.

## Полный прогон TensorRT через archive_worker

Четыре штатных воркера берут исходные файлы по хешам из архива предыдущего A/B и обрабатывают их целиком. Из рабочего контейнера монтируются только видео и модели для чтения. Подсчёт запускается в экспериментальном образе с лимитом 6 CPU и 24 ГиБ. Новые карты часов, SQLite и кеши пишутся в отдельный каталог. PostgreSQL использует собственную внутреннюю сеть и новый именованный том. В выгрузке тестовые идентификаторы автобусов имеют вид `BENCH_CAM_DOOR_01`. Контейнер PostgreSQL останавливается после сбора результатов. Тестовый том и локальные checkpoints остаются у оператора для диагностики.

### Получение исходников из GitHub

На сервере выполните эти команды из SSH. Каталог с исходниками эксперимента находится рядом с действующей Compose-установкой.

```bash
checkout="$HOME/bus-passenger-counter-diploma"
if [ -d "$checkout/.git" ]; then
  git -C "$checkout" pull --ff-only origin diploma
else
  git clone --single-branch --branch diploma https://github.com/F3nd1uwu/bus_passenger_counter.git "$checkout"
fi
```

### Запуск на A2000

Дождитесь `active=0` и окна без новых заданий. Команда использует существующие образы `bus-passenger-counter-archive:a2000-tensorrt-fp16` и `postgres:16-alpine` и подключает GPU через CDI.

```bash
nohup bash -c '
  set -e
  cd /opt/bus-passenger-counter
  exec python3 "$HOME/bus-passenger-counter-diploma/tools/archive_full_benchmark.py" "$HOME/a2000-combined-3kqkn_hn.tar.gz" --cdi
' > "$HOME/a2000-full.log" 2>&1 < /dev/null &
```

### Прогресс и скачивание

```bash
log=/root/a2000-full.log
tail -n 25 "$log"
result=$(sed -n 's/^Output directory: //p' "$log" | tail -n 1)
if [ -n "$result" ] && [ -f "$result/docker.log" ]; then
  tail -n 25 "$result/docker.log"
fi
```

Сначала идёт отдельный прогрев на первых кадрах. Для этой проверки используется PTS, поэтому карты часов к началу замера ещё не созданы. После запуска воркеров прогресс записывается каждые 30 секунд. Время заканчивается последним подтверждением доставки от воркера. Оно включает построение карт, подсчёт, checkpoints и доставку. Повторные попытки используют локальный checkpoint и ту же конфигурацию. Проверка после замера сверяет PostgreSQL с локальными ревизиями, ожидаемыми 1 970 011 кадрами и событиями.

Скачайте архив по пути из строки `Archive:`. Подставьте имя файла в команду Windows CMD или PowerShell.

```text
scp root@5.188.159.38:/root/a2000-full-XXXXXXXX.tar.gz "C:\Users\fullfocus\Downloads\a2000-full-XXXXXXXX.tar.gz"
```

В `summary.json` проверьте `completed`, `elapsed_seconds` и `target_met` для цели 3890 с. В `warmup.json`, `outcomes.json` и каталогах `attempts/` лежат прогрев, длительности этапов, хеши, профили ORT и логи попыток. `progress.jsonl` содержит точки для расчёта FPS CAM_DOOR_01 при четырёх и одном активном воркере, если эти интервалы появились. `events.csv` выгружается из тестовой PostgreSQL. Пиковая VRAM определяется по отсчётам всей карты раз в 250 мс.
