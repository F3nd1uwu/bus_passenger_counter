"""Copy a live Compose configuration into a staged TensorRT web release."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess


RESET_LAYERS = ('docker-compose.archive-tensorrt.yml', 'docker-compose.archive-fresh.yml')
RESET_VOLUMES = ('pgdata', 'web_state', 'archive_state')


def compose_config(root):
    output = subprocess.check_output(['docker', 'compose', 'config', '--format', 'json'], cwd=root)
    return json.loads(output)


def prepare(live, staged):
    live, staged = live.resolve(), staged.resolve()
    if live == staged or not (staged / 'release.json').is_file():
        raise ValueError('Run from a separate verified server checkout.')
    old = compose_config(live)
    env = (live / '.env').read_text(encoding='utf-8')
    matches = list(re.finditer(r'^COMPOSE_FILE\s*=[ \t]*(.*)$', env, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError('Expected exactly one COMPOSE_FILE line in the live .env.')
    match = matches[0]
    value, = shlex.split(match[1], comments=True)
    layers = [layer for layer in value.split(':') if layer not in RESET_LAYERS]
    if 'docker-compose.archive-gpu.yml' not in layers[:-1]:
        raise ValueError('Expected the GPU Compose layer before the final CDI override.')
    for layer in layers:
        relative = Path(layer)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Compose layers must be relative to the project directory.')
        if not (staged / relative).exists():
            (staged / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(live / relative, staged / relative)
    layers[-1:-1] = RESET_LAYERS
    env = env[:match.start()] + 'COMPOSE_FILE=' + ':'.join(layers) + env[match.end():]
    env = re.sub(r'^ARCHIVE_RESET_ID[ \t]*=.*\n?', '', env, flags=re.MULTILINE)
    reset_id = datetime.now(timezone.utc).strftime('bus-counter-reset-%Y%m%dT%H%M%S%fZ').lower()
    for name in ('.env', '.env.web'):
        shutil.copy2(live / name, staged / name)
    (staged / '.env').write_text(env.rstrip() + f'\nARCHIVE_RESET_ID={reset_id}\n', encoding='utf-8')
    new = compose_config(staged)
    if old['name'] != new['name']:
        raise ValueError('The staged Compose project name differs from the live name.')
    for volume in ('video_uploads', 'caddy_data', 'caddy_config'):
        if old['volumes'][volume]['name'] != new['volumes'][volume]['name']:
            raise ValueError(f'The staged configuration changes the {volume} volume.')
    for volume in RESET_VOLUMES:
        name = f"{reset_id}-{volume.replace('_', '-')}"
        if new['volumes'][volume]['name'] != name:
            raise ValueError(f'Expected a fresh {volume} volume.')
    scheduler = new['services']['archive_scheduler']
    if not any('nvidia.com/gpu=' in str(device) for device in scheduler.get('devices', [])):
        raise ValueError('The staged configuration is missing the NVIDIA CDI device.')
    print(f'Staged project {new["name"]} with fresh volumes {reset_id}-* and existing CDI.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('live', type=Path)
    parser.add_argument('--staged', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    try:
        prepare(args.live, args.staged)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')
