"""The smart contract on the real Anvil chain. Run: python manage.py test blockchain
Skipped when Anvil is not running (docker compose up -d anvil)."""
import unittest
import uuid

from blockchain import ledger
from skills import ZKContractSettlementSkill


def new_commitment(thread_id):
    return ZKContractSettlementSkill().run({
        "node_code": "SFX-WH-001", "product": "OLIVE_OIL", "governorate": "Sfax", "lot_kg": 2000,
        "sold_kg": 1800, "acidity_pct": 0.6, "agent_thread_id": thread_id}).output["commitment_hash"]


@unittest.skipUnless(ledger.is_chain_available(), "Anvil not running: docker compose up -d anvil")
class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.thread = f"test-{uuid.uuid4().hex[:8]}"
        self.commitment = new_commitment(self.thread)

    def test_valid_settlement_is_anchored_and_verified(self):
        tx = ledger.anchor_settlement(self.commitment, "Sfax", self.thread, 1800, 2000, 27_360_000)
        self.assertEqual(tx["status"], "ANCHORED")
        self.assertTrue(tx["tx_hash"].startswith("0x") and len(tx["tx_hash"]) == 66)
        self.assertGreater(tx["block_number"], 0)
        check = ledger.verify_on_chain(self.commitment, "Sfax", self.thread, 1800, 2000)
        self.assertTrue(check["verified"])
        self.assertEqual(check["on_chain"]["payout_millimes"], 27_360_000)

    def test_quota_breach_is_rejected_by_the_contract(self):
        tx = ledger.anchor_settlement(self.commitment, "Sfax", self.thread, 2500, 2000)
        self.assertEqual(tx["status"], "REVERTED")
        self.assertIn("Quota breach", tx["reason"])
        self.assertFalse(ledger.verify_on_chain(self.commitment, "Sfax", self.thread, 2500, 2000)["verified"])

    def test_duplicate_commitment_is_rejected(self):
        self.assertEqual(ledger.anchor_settlement(self.commitment, "Sfax", self.thread, 1800, 2000)["status"],
                         "ANCHORED")
        tx = ledger.anchor_settlement(self.commitment, "Sfax", self.thread, 1800, 2000)
        self.assertEqual(tx["status"], "REVERTED")
        self.assertIn("already anchored", tx["reason"])
