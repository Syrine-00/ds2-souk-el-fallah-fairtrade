"""Run with:  python manage.py test core   (PostgreSQL must be running)."""
from django.test import SimpleTestCase
from rest_framework.test import APITestCase
from rest_framework_simplejwt.tokens import AccessToken

from core.models import StakeholderUser
from signing import sign_packet, verify_packet

SECRET = "test-secret"
PKT = ("SFX-WH-001", "PRICE", 18.25, "2026-11-20T10:00:00+00:00")


class SigningTests(SimpleTestCase):
    """HMAC of gRPC packets (no database needed)."""

    def test_valid_signature_is_accepted(self):
        sig = sign_packet(SECRET, *PKT)
        self.assertTrue(verify_packet(SECRET, *PKT, sig))

    def test_tampered_value_is_rejected(self):
        sig = sign_packet(SECRET, *PKT)
        node, metric, _, ts = PKT
        self.assertFalse(verify_packet(SECRET, node, metric, 99.0, ts, sig))  # fake price

    def test_wrong_secret_or_missing_signature_is_rejected(self):
        sig = sign_packet("other-secret", *PKT)
        self.assertFalse(verify_packet(SECRET, *PKT, sig))
        self.assertFalse(verify_packet(SECRET, *PKT, ""))


class AuthAndRoleTests(APITestCase):
    """JWT signup/login and role-based permissions."""

    def make_user(self, username, role):
        return StakeholderUser.objects.create_user(username=username, password="Str0ng-Pass-2026", role=role)

    def test_register_cannot_choose_role_and_token_contains_role(self):
        r = self.client.post("/api/auth/register/", {
            "username": "ali", "password": "Str0ng-Pass-2026", "role": "NATIONAL_ADMIN"})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(StakeholderUser.objects.get(username="ali").role, "COOP_MEMBER")

        r = self.client.post("/api/auth/login/", {"username": "ali", "password": "Str0ng-Pass-2026"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(AccessToken(r.data["access"])["role"], "COOP_MEMBER")

    def test_anonymous_is_rejected(self):
        self.assertEqual(self.client.get("/api/v1/cooperatives/").status_code, 401)

    def test_farmer_cannot_read_anomalies_but_auditor_can(self):
        self.client.force_authenticate(self.make_user("f", "COOP_MEMBER"))
        self.assertEqual(self.client.get("/api/v1/anomalies/").status_code, 403)
        self.client.force_authenticate(self.make_user("a", "REGIONAL_AUDITOR"))
        self.assertEqual(self.client.get("/api/v1/anomalies/").status_code, 200)

    def test_only_national_admin_creates_cooperatives(self):
        data = {"name": "Coop Test", "governorate": "Sfax"}
        self.client.force_authenticate(self.make_user("a", "REGIONAL_AUDITOR"))
        self.assertEqual(self.client.post("/api/v1/cooperatives/", data).status_code, 403)
        self.client.force_authenticate(self.make_user("n", "NATIONAL_ADMIN"))
        self.assertEqual(self.client.post("/api/v1/cooperatives/", data).status_code, 201)
