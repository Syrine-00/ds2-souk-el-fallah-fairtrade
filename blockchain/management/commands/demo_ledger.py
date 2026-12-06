"""python manage.py demo_ledger  ->  the 3 smart-contract cases, on the real Anvil chain:
  1. a valid settlement is anchored       (receipt: tx hash + block, then read back and verified)
  2. a sale larger than the lot           -> REVERTED "Quota breach rejected by smart contract"
  3. the same commitment a second time    -> REVERTED "Commitment already anchored"
The commitment comes from the week-2 ZK skill, exactly as in the agent.
"""
import uuid

from django.core.management.base import BaseCommand, CommandError

from blockchain import ledger
from skills import ZKContractSettlementSkill


class Command(BaseCommand):
    help = "Show a valid, an invalid (quota breach) and a duplicate settlement on the smart contract."

    def handle(self, *args, **opts):
        if not ledger.is_chain_available():
            raise CommandError(f"No blockchain at {ledger.provider_url()}. Run: docker compose up -d anvil")
        thread_id = f"demo-{uuid.uuid4().hex[:8]}"
        zk = ZKContractSettlementSkill().run({
            "node_code": "SFX-WH-001", "product": "OLIVE_OIL", "governorate": "Sfax", "lot_kg": 2000,
            "sold_kg": 1800, "acidity_pct": 0.6, "owner_ref": "farmer_sfax", "agent_thread_id": thread_id}).output
        commitment = zk["commitment_hash"]
        self.stdout.write(f"ZK commitment (week-2 skill): {commitment}\n")

        self.stdout.write("1) Valid settlement: 1800 kg sold out of a 2000 kg lot")
        tx = ledger.anchor_settlement(commitment, "Sfax", thread_id, 1800, 2000, 1800 * 15200)
        self.stdout.write(f"   {tx['status']} tx {tx.get('tx_hash')} block {tx.get('block_number')} "
                          f"gas {tx.get('gas_used')}")
        check = ledger.verify_on_chain(commitment, "Sfax", thread_id, 1800, 2000)
        self.stdout.write(f"   read back from the chain -> verified {check['verified']}\n")

        self.stdout.write("2) Invalid settlement: 2500 kg sold out of a 2000 kg lot (new commitment)")
        bad = ZKContractSettlementSkill().run({
            "node_code": "SFX-WH-001", "product": "OLIVE_OIL", "governorate": "Sfax", "lot_kg": 2000,
            "sold_kg": 1000, "agent_thread_id": thread_id}).output["commitment_hash"]
        tx = ledger.anchor_settlement(bad, "Sfax", thread_id, 2500, 2000)  # bypass the agent: the contract must refuse
        self.stdout.write(f"   {tx['status']}: {tx.get('reason')}\n")

        self.stdout.write("3) Duplicate: the commitment of case 1 again")
        tx = ledger.anchor_settlement(commitment, "Sfax", thread_id, 1800, 2000)
        self.stdout.write(f"   {tx['status']}: {tx.get('reason')}\n")

        _, contract, info = ledger.get_contract()
        self.stdout.write(self.style.SUCCESS(
            f"Contract {info['address']} now holds {contract.functions.settlementCount().call()} settlement(s)."))
