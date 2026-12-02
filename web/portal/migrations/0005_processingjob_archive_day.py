from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [('portal', '0004_processingjob_clock_note')]
    operations = [
        migrations.AddField(
            model_name='processingjob', name='archive_sha256',
            field=models.CharField(blank=True, db_index=True, default='', max_length=64),
            preserve_default=False,
        ),
        migrations.AddField(
            model_name='processingjob', name='archive_day',
            field=models.DateField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name='processingjob', name='archive_runs',
            field=models.PositiveIntegerField(default=0),
        ),
    ]
