import json
import math
from uuid import UUID

from django.core.management.base import BaseCommand, CommandError

from web.portal.models import ProcessingJob, VideoUpload


class Command(BaseCommand):
    help = 'Measure a 14-recording archive batch from upload readiness to final delivery.'

    def add_arguments(self, parser):
        parser.add_argument('uploads', type=UUID, nargs=14)
        parser.add_argument('--limit-hours', type=float, default=4)
        parser.add_argument('--min-media-hours', type=float, default=70)

    def handle(self, *args, uploads, limit_hours, min_media_hours, **options):
        if len(set(uploads)) != 14:
            raise CommandError('Specify 14 different upload UUIDs.')
        if not all(math.isfinite(value) and value > 0 for value in (limit_hours, min_media_hours)):
            raise CommandError('Hour limits must be positive and finite.')
        jobs = list(ProcessingJob.objects.filter(upload_id__in=uploads).select_related('upload').order_by('pk'))
        if len(jobs) != 14 or any(job.upload.status != VideoUpload.Status.READY for job in jobs):
            raise CommandError('All 14 uploads must be ready and have an archive job.')
        durations = [job.upload.duration_seconds for job in jobs]
        if any(value is None or not math.isfinite(value) or value <= 0 for value in durations):
            raise CommandError('All 14 uploads must have a verified media duration.')
        started = max(job.upload.updated_at for job in jobs)
        early_starts = any(job.started_at and job.started_at < started for job in jobs)
        finished = max(job.finished_at for job in jobs) if all(
            job.status == ProcessingJob.Status.SUCCEEDED and job.finished_at for job in jobs
        ) else None
        seconds = (finished - started).total_seconds() if finished else None
        media_hours = sum(durations) / 3600
        within_limit = (seconds is not None and 0 < seconds <= limit_hours * 3600
                        and not early_starts and media_hours >= min_media_hours
                        and all(job.archive_runs == (2 if job.archive_sha256 else 1) for job in jobs))
        self.stdout.write(json.dumps(dict(
            all_ready_at=started.isoformat(), final_delivery_at=finished.isoformat() if finished else None,
            early_starts=early_starts, elapsed_seconds=seconds, media_hours=media_hours,
            media_hours_per_hour=sum(durations) / seconds if seconds and seconds > 0 else None,
            within_limit=within_limit, limit_hours=limit_hours, min_media_hours=min_media_hours,
            jobs=[dict(upload=str(job.upload_id), status=job.status, runs=job.archive_runs,
                       started_at=job.started_at.isoformat() if job.started_at else None,
                       finished_at=job.finished_at.isoformat() if job.finished_at else None,
                       counted_in=job.counted_in, counted_out=job.counted_out) for job in jobs],
        ), indent=2))
        if not within_limit:
            raise CommandError('Batch did not meet the measured processing criteria.')
