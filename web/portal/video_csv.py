"""The per-recording result downloaded by the portal and batch export."""
import csv
import io

from django.utils import timezone


def video_csv(job):
    def safe(value):
        value = str(value)
        return "'" + value if value.lstrip().startswith(('=', '+', '-', '@', '\t', '\r')) else value

    stream = io.StringIO(newline='')
    writer = csv.writer(stream, delimiter=';', lineterminator='\r\n')
    writer.writerow(['Запись', 'Файл', 'Код автобуса', 'Камера', 'Входы', 'Выходы', 'Завершено'])
    writer.writerow([safe(value) for value in (job.upload_id, job.upload.original_name, job.bus_id_snapshot,
                    job.camera_id_snapshot, job.counted_in, job.counted_out,
                    timezone.localtime(job.finished_at).isoformat() if job.finished_at else '')])
    return stream.getvalue().encode('utf-8-sig')
