# A/B CUDA FP32 и TensorRT FP16 на RTX A2000

Оба варианта запускаются из одного экспериментального образа поверх образа, на котором работает `archive_scheduler`. Меняется только ONNX-сессия YOLO. При `YOLO_TENSORRT_FP16=1` TensorRT разрешает FP16, а оставшиеся узлы могут выполняться на CUDA или CPU. ReID и жилетка используют штатный CUDA-путь. Разрешение профиля `test2` равно 640, шаг кадров равен 1, настройки предобработки и пороги сохраняются.

Файл образа и оценщик относятся к исследовательской поставке. Рабочий Compose и список файлов серверного релиза сохраняются. Эксперимент использует тома действующего контейнера в режиме чтения и запускается без сети и без записи в базу. Для замеров дождитесь пустой очереди и окна без новых заданий.

## 1. Передать исходники

Из Windows CMD. При необходимости подставьте свою учётку и адрес сервера.

```cmd
cd /d D:\Code\Python\bus_passenger_counter
tar -czf "%TEMP%\a2000-tensorrt-src.tar.gz" Dockerfile.tensorrt Dockerfile.tensorrt.dockerignore config/settings.py core/detector.py core/onnx_runtime.py core/service.py tools/archive_worker.py tools/check_archive_cuda.py tools/evaluate_clip.py
scp "%TEMP%\a2000-tensorrt-src.tar.gz" root@5.188.159.38:a2000-tensorrt-src.tar.gz
ssh root@5.188.159.38
```

## 2. Собрать отдельный образ

Дальше команды выполняются в одной Bash-сессии под учёткой с доступом к Docker и правом создать каталог для UID 10001. При необходимости укажите фактический каталог Compose. Сборка скачивает около 3,7 ГБ библиотек NVIDIA. Оставьте место для распаковки и Docker-слоёв.

```bash
cd /opt/bus-passenger-counter
cid=$(docker compose ps -q archive_scheduler)
test -n "$cid" || { echo 'Планировщик не найден'; exit 1; }
docker image tag "$(docker inspect -f '{{.Image}}' "$cid")" bus-passenger-counter-archive:a2000-baseline
umask 077
work=$(mktemp -d "$HOME/a2000-tensorrt-src-XXXXXXXX")
tar -xzf "$HOME/a2000-tensorrt-src.tar.gz" -C "$work"
image=bus-passenger-counter-archive:a2000-tensorrt-fp16
docker build -f "$work/Dockerfile.tensorrt" -t "$image" "$work"
```

## 3. Проверить библиотеки и один кадр

Убедитесь, что диспетчер показывает `active=0` и `capacity=4`. Сверьте UUID и номер задания исходной CAM_DOOR_01. Для рабочего хоста с настроенным CDI при необходимости замените массив GPU на `gpu=(--device nvidia.com/gpu=0)`.

```bash
src=/app/uploads/c5d8a208-1bef-4f8b-ae3c-7c507beae31b.mp4
clock=/app/state/jobs/1/clock.json
docker exec "$cid" cat /app/webstate/dispatcher.json
docker exec "$cid" test -r "$src" && docker exec "$cid" test -r "$clock" || { echo 'Проверьте пути записи и карты'; exit 1; }
out=$(mktemp -d "$HOME/a2000-tensorrt-ab-XXXXXXXX")
printf 'Результаты: %s\n' "$out"
install -d -o 10001 -g 10001 -m 700 "$out/result"
{
  docker image inspect --format '{{.Id}}' bus-passenger-counter-archive:a2000-baseline "$image"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  docker exec "$cid" sha256sum /app/models/candidates/person_test2_v2.onnx
} > "$out/result/environment.txt"
docker exec "$cid" python -c 'import os; from config.settings import Settings; print("\n".join(f"{key}={os.environ[key]}" for key in Settings.__dataclass_fields__ if key in os.environ and not key.startswith("DB_")))' > "$out/settings.env"
gpu=(--gpus all)
run=(docker run --rm "${gpu[@]}" --network none --read-only --tmpfs /tmp:rw,exec,size=512m,mode=1777
     --cpus 6 --memory 24g --volumes-from "$cid:ro" -v "$out/result:/result"
     --env-file "$out/settings.env" -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
     -e ONNX_INFERENCE_BACKEND=cuda -e VIDEO_DECODE_BACKEND=nvdec
     -e DEVICE=cpu -e CPU_DETECTOR_BACKEND=onnx -e DETECTOR_CPU_THREADS=1
     -e SOURCE_KIND=file -e VIDEO_START=
     -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e NUMEXPR_NUM_THREADS=1)
"${run[@]}" "$image" python -c 'import ctypes, onnxruntime as ort; from importlib.metadata import version; ort.preload_dlls(directory=""); names=("libnvinfer.so.10","libnvinfer_plugin.so.10","libnvonnxparser.so.10"); [ctypes.CDLL(name) for name in names]; print(ort.__version__, version("tensorrt-cu13-libs"), *names)' > "$out/result/libraries.txt" 2>&1
cat "$out/result/libraries.txt"
```

При ошибке загрузки сначала разберите `libraries.txt`. Блок ниже запускает один или четыре процесса **в одном контейнере**, поэтому они делят лимиты CPU и RAM. Каждый получает собственный файл результатов. При четырёх процессах TensorRT каждый работает со своей копией заранее созданного кеша.

```bash
clip() {
  local fp16=$1 label=$2 last=$3 count=$4
  { time "${run[@]}" -i -e YOLO_TENSORRT_FP16="$fp16" "$image" bash -s -- "$src" "$clock" "$label" "$last" "$count" <<'BASH'
set -eu
src=$1 clock=$2 label=$3 last=$4 count=$5
pids=()
for ((i=1; i<=count; i++)); do
  if [[ $YOLO_TENSORRT_FP16 == 1 ]]; then
    cache=/result/cache
    if ((count > 1)); then
      cache="/result/cache-$label-$i"
      mkdir "$cache"
      cp -a /result/cache/. "$cache/"
    fi
    export YOLO_TENSORRT_CACHE_DIR="$cache"
  fi
  python -m tools.evaluate_clip --profile test2 --source "$src" --time-source camera --clock-map "$clock" \
    --cpu-threads 1 --frame-stride 1 --start 0 --end "$last" --compact --verify-yolo \
    --output "/result/$label-$i.json" > "/result/$label-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
BASH
  } 2> "$out/result/$label-time.txt"
}

clip 0 cuda-check 0 1 &&
clip 1 trt-cold 0 1 &&
test -n "$(find "$out/result/cache" -name '*.engine' -print -quit)" &&
clip 1 trt-warm 0 1
```

Перед продолжением проверьте три JSON. У каждого ожидается `frames=1` и `last_frame=0`. В `yolo_audit` у CUDA ожидается `CUDAExecutionProvider`, у TensorRT — `TensorrtExecutionProvider`; `verified_compute_nodes` должен быть больше нуля. Пустой список рамок допустим для кадра без людей. Сравните `first_prediction_ms` в `trt-cold-1.json` и `trt-warm-1.json`. Это замер вызова YOLO, включая создание сессии, сборку или загрузку движка и первое предсказание. Ошибки процесса будут в его `.log`, ошибки запуска Docker — в `*-time.txt`.

## 4. A/B на 1 200 кадрах

Проверьте, что очередь по-прежнему пуста. Выполняйте варианты последовательно. Если один из них завершится ошибкой, сохраните его логи и остановите цепочку.

```bash
clip 0 cuda-single 1199 1 &&
clip 1 trt-single 1199 1 &&
clip 0 cuda-four 1199 4 &&
clip 1 trt-four 1199 4
```

Ожидается по 1 200 кадров и `last_frame=1199` в каждом отчёте. Сохраните `elapsed_sec`, `processing_fps`, `mean_ms.yolo`, `yolo_audit` и `events`. Метрики `yolo_audit.steady_mean_ms_yolo` и `yolo_audit.steady_fps` исключают первый кадр. Файлы `*-time.txt` показывают общее время группы с запуском контейнера и проверкой карты. Профиль ORT подтверждает исполнение подграфа TensorRT на первом кадре. Он не определяет точность каждого слоя. Эффект на события проверяется отдельно по полям направления, кадра и причины.

```bash
tar --exclude='cache*' -czf "$out.tar.gz" -C "$out/result" .
printf '%s\n' "$out.tar.gz"
```

Скачайте архив по напечатанному пути. Пример для Windows CMD:

```cmd
scp root@5.188.159.38:/root/a2000-tensorrt-ab-XXXXXXXX.tar.gz .
```
