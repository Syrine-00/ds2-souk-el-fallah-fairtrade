"""python manage.py seed  ->  demo users (one per role), 3 cooperatives, 3 warehouses.

Idempotent: running it twice does not create duplicates (get_or_create / update_or_create).
The simulator streams to SFX-WH-001, so that node MUST exist before running it.
"""
import os

from django.core.management.base import BaseCommand
from django.db import transaction

from core.models import CooperativeUnit, ResourceNodePlot, StakeholderUser

USERS = [
    # username,        role,                                      governorate
    ("farmer_sfax",    StakeholderUser.Role.COOP_MEMBER,      "Sfax"),
    ("auditor_sfax",   StakeholderUser.Role.REGIONAL_AUDITOR, "Sfax"),
    ("admin_national", StakeholderUser.Role.NATIONAL_ADMIN,   "Tunis"),
    ("agent_service",  StakeholderUser.Role.AGENT_SERVICE,    "Tunis"),
]

COOPS = [
    # name,                           governorate, node_code,    product
    ("Coopérative Huile d'Olive Sfax", "Sfax",      "SFX-WH-001", "OLIVE_OIL"),
    ("Coopérative Dattes Kebili",      "Kebili",    "KBL-WH-001", "DATES"),
    ("Coopérative Céréales Béja",      "Beja",      "BJA-WH-001", "CEREALS"),
]


class Command(BaseCommand):
    help = "Create demo users, cooperatives and warehouse nodes for Track 8."

    @transaction.atomic  # all or nothing
    def handle(self, *args, **options):
        password = os.getenv("SEED_PASSWORD", "SoukDemo2026!")
        users = {}
        for username, role, gov in USERS:
            user, created = StakeholderUser.objects.get_or_create(
                username=username, defaults={"role": role, "governorate": gov})
            if created:
                user.set_password(password)  # hashed, never stored in clear
                user.is_staff = role == StakeholderUser.Role.NATIONAL_ADMIN
                user.save()
            users[username] = user
            self.stdout.write(f"{'created' if created else 'exists '}  user {username} ({role})")

        for name, gov, node_code, product in COOPS:
            coop, _ = CooperativeUnit.objects.get_or_create(
                name=name, defaults={"governorate": gov, "daily_quota_limit": 45})
            ResourceNodePlot.objects.update_or_create(
                node_code=node_code,
                defaults={"coop": coop, "owner": users["farmer_sfax"], "crop_or_sector_type": product})
            self.stdout.write(f"ok       coop {name} -> node {node_code}")

        self.stdout.write(self.style.SUCCESS(f"Seed done. Demo password: {password}"))
