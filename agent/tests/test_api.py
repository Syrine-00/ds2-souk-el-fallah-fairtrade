"""REST trigger + approval permission. Run: python manage.py test agent"""
from unittest import mock

from django.test import TestCase
from rest_framework.test import APIClient

from core.models import StakeholderUser

WAITING = {"thread_id": "souk-test", "status": "WAITING_APPROVAL", "approval_request": {}, "trace": []}


class AgentApiTests(TestCase):
    def setUp(self):
        self.client = APIClient()
        self.users = {role: StakeholderUser.objects.create_user(username=role.lower(), password="Str0ng-Pass-2026",
                                                                role=role)
                      for role in ("COOP_MEMBER", "REGIONAL_AUDITOR", "AGENT_SERVICE")}

    def test_login_required(self):
        self.assertEqual(self.client.post("/api/v1/agent/darja-intent/", {"message": "x"}).status_code, 401)

    @mock.patch("agent.runner.start_agent", return_value=WAITING)
    def test_farmer_can_start_a_run(self, start):
        self.client.force_authenticate(self.users["COOP_MEMBER"])
        r = self.client.post("/api/v1/agent/darja-intent/", {"message": "3andi 2000 kg zit", "node_code": "SFX-WH-001"},
                             format="json")
        self.assertEqual(r.status_code, 202)
        start.assert_called_once_with("3andi 2000 kg zit", node_code="SFX-WH-001", oversell=False)
        r = self.client.post("/api/v1/darja-intent/", {"message": "3andi 2000 kg zit"}, format="json")  # spec URL
        self.assertEqual(r.status_code, 202)

    @mock.patch("agent.runner.resume_agent", return_value={**WAITING, "status": "COMPLETED"})
    def test_only_auditors_can_approve(self, resume):
        url = "/api/v1/agent/runs/souk-test/decision/"
        for role in ("COOP_MEMBER", "AGENT_SERVICE"):  # the AI service must not approve its own settlement
            self.client.force_authenticate(self.users[role])
            self.assertEqual(self.client.post(url, {"approved": True}, format="json").status_code, 403)
        resume.assert_not_called()
        self.client.force_authenticate(self.users["REGIONAL_AUDITOR"])
        self.assertEqual(self.client.post(url, {"approved": True}, format="json").status_code, 200)
        resume.assert_called_once_with("souk-test", approved=True, by="regional_auditor")
