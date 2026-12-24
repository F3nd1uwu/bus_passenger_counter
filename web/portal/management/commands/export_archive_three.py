"""Report readiness or stream one archive for three web jobs."""
import json
import os
import sys

from django.core.management.base import BaseCommand, CommandError

from web.portal.archive_export import status_row, write_batch
from web.portal.models import ProcessingJob, VideoUpload


class Command(BaseCommand):
    help = 'Report three portal jobs or stream their audited .tar.gz to stdout.'

    def add_arguments(self, parser):
        parser.add_argument('--jobs', nargs=3, type=int, help='Three job numbers from the portal, for a non-empty history')
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument('--ready', action='store_true', help='Require three READY uploads with jobs waiting for dispatch')
        mode.add_argument('--status', action='store_true', help='Print current progress')
        mode.add_argument('--require-profile', action='store_true', help='Require complete profiling data in the archive')
        mode.add_argument('--probe-yolo', action='store_true', help='Compare batch 1 and 4 on a READY upload before dispatch')
        parser.add_argument('--probe-start', type=int, default=10000, help='First probe frame, zero-based')

    def handle(self, *args, **options):
        queryset = ProcessingJob.objects.select_related('upload').order_by('pk')
        if options['jobs']:
            queryset = queryset.filter(pk__in=options['jobs'])
        jobs = list(queryset[:4])
        if len(jobs) != 3:
            raise CommandError('Expected exactly three portal jobs. On an existing installation use --jobs with three job numbers.')
        if options['ready'] or options['status'] or options['probe_yolo']:
            if not options['probe_yolo']:
                self.stdout.write(json.dumps([status_row(job) for job in jobs], default=str, ensure_ascii=False, indent=2))
            if not options['status'] and not all(job.upload.status == VideoUpload.Status.READY
                    and job.status == ProcessingJob.Status.QUEUED and not job.started_at for job in jobs):
                raise CommandError('Wait for three complete uploads with jobs queued and the dispatcher stopped.')
            if not options['probe_yolo']:
                return
        state = os.environ.get('ARCHIVE_STATE_DIR')
        if not state:
            raise CommandError('Run the export inside the archive_scheduler container.')
        if options['probe_yolo']:
            from pathlib import Path
            from tools.archive_protocol import write
            from tools.archive_yolo_probe import export_probe, run_probe
            from web.portal.uploads import paths

            job = jobs[1]
            try:
                probe = run_probe(paths(job.upload)[1], options['probe_start'], state)
                probe.update(job=job.pk, jobs=[item.pk for item in jobs],
                             release=os.environ.get('ARCHIVE_RELEASE_COMMIT', ''))
                report = export_probe(probe)
                write(Path(state) / 'yolo-batch-probe.json', probe)
            except (OSError, RuntimeError, ValueError) as error:
                raise CommandError(f'YOLO batch probe failed: {error}') from error
            self.stdout.write(json.dumps(report, indent=2))
            return
        from config.settings import Settings
        from database.db_client import DatabaseClient
        cfg = Settings.from_env()
        db = DatabaseClient(cfg.DB_HOST, cfg.DB_PORT, cfg.DB_NAME, cfg.DB_USER, cfg.DB_PASS, cfg.DB_SSLMODE)
        diagnostics = []
        try:
            complete = write_batch(sys.stdout.buffer, jobs, state, db, os.environ.get('ARCHIVE_RELEASE_COMMIT', ''),
                                   require_profile=options['require_profile'], profile_diagnostics=diagnostics)
        finally:
            db.close()
        for issue in diagnostics:
            self.stderr.write(issue)
        if not complete:
            raise CommandError('Archive written with diagnostics. See summary.json and jobs.json.')
        self.stderr.write('Archive complete.')
