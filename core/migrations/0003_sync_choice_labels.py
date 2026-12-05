# Brings the database state in line with the TextChoices labels in core/models.py.
# Labels changed in models.py after 0002 was generated, so "makemigrations --check" failed.
# AlterField on choices does not touch the data (choices are only checked by Django, not by PostgreSQL).

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('core', '0002_agentloopexecution_cooperativeunit_and_more'),
    ]

    operations = [
        migrations.AlterField(
            model_name='stakeholderuser',
            name='role',
            field=models.CharField(choices=[('COOP_MEMBER', 'Farmer'), ('REGIONAL_AUDITOR', 'Regional Auditor'), ('NATIONAL_ADMIN', 'Governorate / National Ministry Admin'), ('AGENT_SERVICE', 'Autonomous AI Agent & MCP Service Account')], default='COOP_MEMBER', max_length=24),
        ),
        migrations.AlterField(
            model_name='anomalyandforecastevent',
            name='severity',
            field=models.CharField(choices=[('LOW', 'Low'), ('MEDIUM', 'Medium'), ('CRITICAL', 'Critical (hoarding / speculation)')], max_length=16),
        ),
        migrations.AlterField(
            model_name='telemetryreading',
            name='metric_type',
            field=models.CharField(choices=[('WEIGHT', 'Weight (kg)'), ('ACID', 'Acid (%)'), ('HUMIDITY', 'Humidity (%)'), ('PRICE', 'Price (TND/kg)'), ('TEMP', 'Ambient / Cold-Chain Temperature (C)')], max_length=16),
        ),
    ]
