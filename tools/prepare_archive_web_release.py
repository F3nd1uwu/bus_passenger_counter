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


def prepare(live, staged, *, fresh=False):
    live, staged = live.resolve(), staged.resolve()
    if live == staged or not (staged / 'release.json').is_file():
        raise ValueError('Run from a separate verified server checkout.')
    old = compose_config(live)
    release = json.loads((staged / 'release.json').read_text(encoding='utf-8'))['source_commit']
    if not re.fullmatch(r'[a-f0-9]{40}', release):
        raise ValueError('Invalid source revision in release.json')
    env = (live / '.env').read_text(encoding='utf-8')
    matches = list(re.finditer(r'^COMPOSE_FILE\s*=[ \t]*(.*)$', env, re.MULTILINE))
    if len(matches) != 1:
        raise ValueError('Expected exactly one COMPOSE_FILE line in the live .env.')
    match = matches[0]
    value, = shlex.split(match[1], comments=True)
    original_layers = value.split(':')
    layers = [layer for layer in original_layers if layer not in RESET_LAYERS]
    if 'docker-compose.archive-gpu.yml' not in layers[:-1]:
        raise ValueError('Expected the GPU Compose layer before the final CDI override.')
    for layer in layers:
        relative = Path(layer)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Compose layers must be relative to the project directory.')
        if not (staged / relative).exists():
            (staged / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(live / relative, staged / relative)
    keep_fresh_layer = fresh or RESET_LAYERS[1] in original_layers
    layers[-1:-1] = RESET_LAYERS if keep_fresh_layer else RESET_LAYERS[:1]
    env = env[:match.start()] + 'COMPOSE_FILE=' + ':'.join(layers) + env[match.end():]
    updates = dict(ARCHIVE_RELEASE_COMMIT=release, ARCHIVE_WEB_IMAGE=f'bus-passenger-counter-web:{release[:12]}',
                   ARCHIVE_TENSORRT_IMAGE=f'bus-passenger-counter-archive:{release[:12]}-trt')
    if fresh:
        reset_id = datetime.now(timezone.utc).strftime('bus-counter-reset-%Y%m%dT%H%M%S%fZ').lower()
        updates.update(ARCHIVE_RESET_ID=reset_id, ARCHIVE_TENSORRT_MAX_WORKERS='3', ARCHIVE_THREADS_PER_WORKER='1',
                       ARCHIVE_CPU_BUDGET='6', ARCHIVE_POOL_MEMORY='24g', ARCHIVE_VIDEO_DECODE_BACKEND='nvdec',
                       ARCHIVE_PARALLEL_CAMERA_DAYS='1', FRAME_STRIDE='1')
    for key in updates:
        env = re.sub(rf'^{key}[ \t]*=.*\n?', '', env, flags=re.MULTILINE)
    for name in ('.env', '.env.web'):
        shutil.copy2(live / name, staged / name)
    (staged / '.env').write_text(env.rstrip() + '\n' + ''.join(f'{key}={value}\n' for key, value in updates.items()),
                                 encoding='utf-8')
    new = compose_config(staged)
    if old['name'] != new['name']:
        raise ValueError('The staged Compose project name differs from the live name.')
    for volume in ('video_uploads', 'caddy_data', 'caddy_config'):
        if old['volumes'][volume]['name'] != new['volumes'][volume]['name']:
            raise ValueError(f'The staged configuration changes the {volume} volume.')
    for volume in RESET_VOLUMES:
        name = f"{reset_id}-{volume.replace('_', '-')}" if fresh else old['volumes'][volume]['name']
        if new['volumes'][volume]['name'] != name:
            raise ValueError(f'Unexpected target volume for {volume}.')
    scheduler = new['services']['archive_scheduler']
    if not any('nvidia.com/gpu=' in str(device) for device in scheduler.get('devices', [])):
        raise ValueError('The staged configuration is missing the NVIDIA CDI device.')
    if scheduler.get('deploy', {}).get('resources', {}).get('reservations', {}).get('devices'):
        raise ValueError('CDI must replace the NVIDIA device reservation')
    if fresh:
        required = dict(ARCHIVE_MAX_WORKERS='3', ARCHIVE_THREADS_PER_WORKER='1', ARCHIVE_CPU_BUDGET='6',
                        ARCHIVE_VIDEO_DECODE_BACKEND='nvdec', ARCHIVE_INFERENCE_BACKEND='cuda',
                        FRAME_STRIDE='1', YOLO_TENSORRT_FP16='1', REID_TENSORRT_FP16='1', ARCHIVE_CLOCK_LIBRARY='')
        if (any(scheduler['environment'].get(key) != value for key, value in required.items())
                or float(scheduler['cpus']) != 6 or int(scheduler['mem_limit']) != 24 * 1024**3):
            raise ValueError('Staged scheduler does not have the requested three-worker configuration')
    print(f'Staged project {new["name"]}, release {release}, CDI active, fresh state: {fresh}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('live', type=Path)
    parser.add_argument('--staged', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--fresh', action='store_true', help='Use separate PostgreSQL, portal and archive state')
    args = parser.parse_args()
    try:
        prepare(args.live, args.staged, fresh=args.fresh)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')
