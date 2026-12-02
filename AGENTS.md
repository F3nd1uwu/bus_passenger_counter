# Repository Guidelines

## Project Structure & Module Organization

- `main.py` runs the counter. `core/` handles detection, tracking, counting, and camera clocks. `config/` holds profiles. `database/` handles SQLite checkpoints and PostgreSQL delivery.
- `web/` contains the Django portal and archive scheduler. `tests/` holds tests, `tools/` holds utilities, and `models/` holds inference assets. See `docs/` and `reports/` for runbooks and results.

## Build, Test, and Development Commands

In a Python 3.12 venv, follow the [CPU PyTorch setup](README.md#быстрый-локальный-запуск), then run `python -m pip install -r requirements.txt`. Install `requirements-web.txt` for portal work.

- `python test_local.py --source data/test2.mp4 --profile test2 --show` previews a recording without writing to the database.
- `python -m tools.run_web_demo` starts the portal on loopback with synthetic data.
- Run `python -m tools.setup_env`, configure the recording and clock map, validate with `docker compose config --quiet`, then run `docker compose up --build -d`.

## GPU Server & Performance

- HTTPS portal `bus-counter.ru` runs on Ubuntu 24.04 with RTX A2000 (6 GB VRAM), Core i3-14100, 32 GB RAM, and 2 × 1 TB NVMe in RAID 1. Follow the [GPU runbook](docs/ARCHIVE_GPU.md).
- Verified baseline uses one worker, one CPU thread per worker, and a CPU budget of four. For a trial, wait for `active=0`, set `ARCHIVE_MAX_WORKERS=4`, and recreate only `archive_scheduler`. Check `capacity` and `active` in `/app/webstate/dispatcher.json` and VRAM with `nvidia-smi`.
- Queue 14 fresh five-hour recordings before starting the scheduler. Run `python manage_web.py measure_archive_batch` with 14 upload UUIDs. Verify PostgreSQL delivery and CSV exports. Target three hours from batch readiness to final delivery, with a four-hour limit.

## Coding Style & Naming Conventions

Follow `.editorconfig` for UTF-8, LF, four spaces in Python, and two in YAML and JSON. Use `snake_case` for modules and functions, `PascalCase` for classes, and `UPPER_CASE` for settings. Keep camera thresholds in profiles.

## Testing Guidelines

- Run `python -m unittest discover -v`, `python -m pip check`, and `python -m tools.check_repository`. Name unit test modules `test_*.py` and methods `test_*`.
- For portal changes, set `WEB_DEMO=1` and run `python -m tools.setup_web_env`, then `python manage_web.py test web.portal.verification web.portal.upload_verification web.portal.job_verification --noinput`. For model changes, also run `python manage_web.py makemigrations --check --dry-run`.
- Use synthetic fixtures and a disposable PostgreSQL instance for `TEST_DB_PORT` integration tests. Keep private recordings, datasets, caches, and credentials out of Git. See [development checks](docs/DEVELOPMENT.md).

## Commit & Pull Request Guidelines

Use imperative commit subjects. Develop on `diploma` and package `server` from a committed revision. Summarize changes and checks in PRs, link issues, and use synthetic data in screenshots. See the [packaging workflow](docs/REPOSITORY.md).
