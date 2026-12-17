# Repository Guidelines

## Project Structure & Module Organization

- `main.py` runs the counter. `core/` handles detection, tracking, counting, and clocks. Profiles live in `config/`. `database/` handles checkpoints and PostgreSQL delivery.
- `web/` contains the Django portal and scheduler. Find tests in `tests/`, utilities in `tools/`, inference assets in `models/`, runbooks in `docs/`, and results in `reports/`.

## Build, Test, and Development Commands

In a Python 3.12 venv, follow the [CPU PyTorch setup](README.md#быстрый-локальный-запуск), then run `python -m pip install -r requirements.txt`. Install `requirements-web.txt` for portal work.

- `python test_local.py --source data/test2.mp4 --profile test2 --show` previews a recording without writing to the database.
- `python -m tools.run_web_demo` starts the portal on loopback with synthetic data.
- Run `python -m tools.setup_env`, configure the recording and clock map, then run `docker compose config --quiet` and `docker compose up --build -d`.

## GPU Server & Performance

- HTTPS portal `bus-counter.ru` runs on Ubuntu 24.04 with RTX A2000 (6 GiB VRAM), Core i3-14100, 32 GB RAM, and 2 × 1 TB NVMe in RAID 1. Follow the [server setup guide](docs/SERVER_GPU_SETUP.md).
- The GPU profile uses NVDEC, ONNX Runtime CUDA inference, four workers, one compute thread per worker, a shared CPU quota of six, and 24 GiB RAM.
- Check `/app/webstate/dispatcher.json` for `capacity=4` and wait for `active=0` before recreating `archive_scheduler`. When applying CDI, put its override last in `COMPOSE_FILE`. After recreation, run `docker compose exec archive_scheduler python -m tools.check_archive_cuda --video /app/uploads/UUID.mp4` with an uploaded recording.
- Queue 14 fresh five-hour recordings. Run `python manage_web.py measure_archive_batch` with their upload UUIDs. Target three hours from batch readiness to PostgreSQL delivery, with a four-hour limit. Compare exported entry and exit events on identical recordings when testing optimizations.

## Coding Style & Naming Conventions

Follow `.editorconfig` for UTF-8, LF, four spaces in Python, and two in YAML and JSON. Use `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for settings. Keep camera thresholds in profiles.

## Testing Guidelines

- Run `python -m unittest discover -v`, `python -m pip check`, and `python -m tools.check_repository`. Name unit test modules `test_*.py` and methods `test_*`.
- For portal changes, set `WEB_DEMO=1` and run `python -m tools.setup_web_env`, then `python manage_web.py test web.portal.verification web.portal.upload_verification web.portal.job_verification --noinput`. For model changes, also run `python manage_web.py makemigrations --check --dry-run`.
- Use synthetic fixtures and a disposable PostgreSQL instance for `TEST_DB_PORT` integration tests. Keep private recordings, datasets, caches, and credentials out of Git. See [development checks](docs/DEVELOPMENT.md).

## Commit & Pull Request Guidelines

Use imperative commit subjects. Develop on `diploma` and package `server` from a committed revision. Summarize changes and checks in PRs, link issues, and use synthetic data in screenshots. See the [packaging workflow](docs/REPOSITORY.md).

Publish completed changes to GitHub on `diploma`. Publish the corresponding minimal deployment package to `server`. Update the A2000 test host in its existing `/opt/bus-passenger-counter` Git checkout with `git pull --ff-only origin server`. Use separate state volumes only when a test needs an empty database or queue.
