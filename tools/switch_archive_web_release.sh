#!/usr/bin/env bash
# Switch this host's web installation while retaining both sets of volumes.
set -eu

live=/opt/bus-passenger-counter
staged=/opt/bus-passenger-counter-next
backup_file=/root/bus-counter-three-backup.path

idle() {
  docker compose exec -T archive_scheduler python -c '
import json, time
from pathlib import Path
status = json.loads(Path("/app/webstate/dispatcher.json").read_text())
print(status)
raise SystemExit(0 if status["active"] == 0 and 0 <= time.time()-status["updated"] < 30 else 1)
' </dev/null
}

case "${1:-}" in
  apply)
    cd "$staged"
    python3 -m tools.verify_release
    revision=$(python3 -c 'import json; print(json.load(open("release.json"))["source_commit"])')
    grep -qx "ARCHIVE_RELEASE_COMMIT=$revision" .env
    images=$(docker compose config --images web archive_scheduler)
    while IFS= read -r image; do docker image inspect "$image" >/dev/null; done <<< "$images"

    cd "$live"
    idle
    docker compose down
    backup="$live-backup-$(date -u +%Y%m%dT%H%M%SZ)"
    printf '%s\n' "$backup" > "$backup_file"
    mv -T "$live" "$backup"
    if ! mv -T "$staged" "$live"; then
      mv -T "$backup" "$live"
      exit 1
    fi
    cd "$live"
    docker compose up -d --wait postgres
    docker compose run --rm --no-deps -T web_setup </dev/null
    docker compose up -d --no-deps --wait web
    docker compose up -d --no-deps --wait caddy
    echo SWITCH_OK
    ;;
  rollback)
    backup=$(cat "$backup_file")
    case "$backup" in "$live"-backup-*) ;; *) exit 1 ;; esac
    test -f "$backup/.env"
    cd "$live"
    if [ -n "$(docker compose ps -q archive_scheduler)" ]; then idle; fi
    docker compose down
    mv -T "$live" "$live-three-$(date -u +%Y%m%dT%H%M%SZ)"
    mv -T "$backup" "$live"
    cd "$live"
    docker compose up -d postgres web caddy archive_scheduler
    ;;
  *)
    echo "Usage: bash tools/switch_archive_web_release.sh apply|rollback" >&2
    exit 2
    ;;
esac
