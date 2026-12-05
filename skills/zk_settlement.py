"""Skill 3 - ZKContractSettlementSkill, a.k.a. ZKOriginAndQualityCertifierSkill (rubric 4.3: ZK / Web3 settlement).

Track 8 flow: "... -> ZK Organic/Acidity Quality Proof -> Smart-Contract Instant Producer Payout".
This skill prepares both, WITHOUT putting private data on-chain:

1. A salted SHA-256 commitment, as in the DS2 spec (section 4.4):
       C = SHA-256( node_code | owner_ref | acidity | lot_kg | product | salt )
   - hiding:  without the 32-byte random salt, nobody can recover the acidity or the owner from C;
   - binding: the farmer cannot later claim other values, they would give another C.
   Only C (32 bytes) and non-sensitive public inputs go on-chain. The "opening" (salt + private
   values) stays off-chain; an auditor who receives it can recompute C and check it (verify()).

2. The arguments of TuniSovereignLedger.anchorZKSettlement(...) (spec listing 4):
       allocatedUnits = kg sold to the matched buyers, maxQuotaUnits = kg registered in the lot.
   The contract itself rejects allocated > max ("Quota breach"); the skill checks the same rule
   first, so the agent can re-plan (cap the sale) instead of sending a transaction that reverts.

Honest scope: this is a cryptographic commitment (commit-and-reveal), which the spec accepts
("Python ZK Hash Commitments"). It is not a zk-SNARK: the "acidity <= 0.8%" claim is computed
by the platform and becomes verifiable by an auditor holding the opening. A Circom range proof
would let anyone verify it without the opening; that is the upgrade path.
Sending the transaction (Web3.py + Foundry Anvil) is week 3: this skill returns a ready call.
"""
import hashlib
import secrets
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from .base import BaseAgentSkill

EXTRA_VIRGIN_LIMIT = 0.8  # % free acidity (IOC / EU standard)
GRADES = [(0.8, "EXTRA_VIRGIN"), (2.0, "VIRGIN"), (3.3, "ORDINARY_VIRGIN"), (float("inf"), "LAMPANTE")]


class ZKSettlementInput(BaseModel):
    node_code: str = Field(min_length=1)
    product: Literal["OLIVE_OIL", "DATES", "CEREALS"]
    governorate: str = Field(min_length=1)
    lot_kg: float = Field(gt=0, description="Quantity registered in the harvest lot (private)")
    sold_kg: float = Field(ge=0, description="Quantity allocated to buyers in this settlement")
    acidity_pct: float | None = Field(None, ge=0, description="Olive-oil free acidity (private)")
    owner_ref: str = Field("", description="Internal farmer reference (private, never on-chain)")
    agent_thread_id: str = Field("manual", description="LangGraph thread that produced this settlement")
    salt: str | None = Field(None, description="Hex salt; generated if empty. Give one only to reproduce a commitment.")


class ContractCall(BaseModel):
    contract: str = "TuniSovereignLedger"
    function: str = "anchorZKSettlement"
    args: list = Field(description="[bytes32 commitment, governorate, agentThreadId, allocatedUnits, maxQuotaUnits]")


class ZKSettlementOutput(BaseModel):
    status: Literal["READY_TO_ANCHOR", "REJECTED_QUOTA_BREACH"]
    reason: str
    commitment_hash: str = Field(description="0x + 64 hex characters = a Solidity bytes32")
    public_inputs: dict = Field(description="Safe to publish: no owner, no exact acidity, no node location")
    contract_call: ContractCall | None
    private_opening: dict = Field(description="KEEP OFF-CHAIN: salt + private values, for the auditor only")


def quality_grade(product, acidity):
    if product != "OLIVE_OIL" or acidity is None:
        return "STANDARD"
    return next(name for limit, name in GRADES if acidity <= limit)


def compute_commitment(node_code, owner_ref, acidity_pct, lot_kg, product, salt) -> str:
    acidity = "" if acidity_pct is None else f"{acidity_pct:.6f}"
    message = f"{node_code}|{owner_ref}|{acidity}|{lot_kg:.3f}|{product}|{salt}"
    return "0x" + hashlib.sha256(message.encode()).hexdigest()


def verify(commitment_hash: str, opening: dict) -> bool:
    """Auditor side: recompute C from the opening and compare (constant-time)."""
    recomputed = compute_commitment(opening["node_code"], opening["owner_ref"], opening["acidity_pct"],
                                    opening["lot_kg"], opening["product"], opening["salt"])
    return secrets.compare_digest(recomputed, commitment_hash)


class ZKContractSettlementSkill(BaseAgentSkill):
    name = "zk_contract_settlement"
    description = ("Build a privacy-preserving SHA-256 commitment for a harvest lot (origin + acidity quality) "
                   "and the anchorZKSettlement smart-contract call for the producer payout; refuses a sale "
                   "larger than the registered lot.")
    category = "zk-web3"
    input_model = ZKSettlementInput
    output_model = ZKSettlementOutput

    def execute(self, data: ZKSettlementInput) -> ZKSettlementOutput:
        salt = data.salt or secrets.token_hex(32)  # 256 random bits: the hiding part
        commitment = compute_commitment(data.node_code, data.owner_ref, data.acidity_pct,
                                        data.lot_kg, data.product, salt)
        grade = quality_grade(data.product, data.acidity_pct)
        public_inputs = {
            "product": data.product,
            "governorate": data.governorate,
            "quality_grade": grade,
            "meets_extra_virgin_limit": (data.acidity_pct <= EXTRA_VIRGIN_LIMIT)
            if data.product == "OLIVE_OIL" and data.acidity_pct is not None else None,
            "acidity_limit_pct": EXTRA_VIRGIN_LIMIT if data.product == "OLIVE_OIL" else None,
            "sold_kg": round(data.sold_kg, 1),
            "committed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        opening = {"node_code": data.node_code, "owner_ref": data.owner_ref, "acidity_pct": data.acidity_pct,
                   "lot_kg": data.lot_kg, "product": data.product, "salt": salt}

        if data.sold_kg > data.lot_kg:  # same rule as the contract's require(): fail early, let the agent re-plan
            return ZKSettlementOutput(
                status="REJECTED_QUOTA_BREACH",
                reason=f"Sale of {data.sold_kg:.0f} kg exceeds the registered lot of {data.lot_kg:.0f} kg: "
                       "cap the allocation and retry.",
                commitment_hash=commitment, public_inputs=public_inputs, contract_call=None,
                private_opening=opening)

        call = ContractCall(args=[commitment, data.governorate, data.agent_thread_id,
                                  int(round(data.sold_kg)), int(round(data.lot_kg))])
        return ZKSettlementOutput(
            status="READY_TO_ANCHOR",
            reason=f"{grade} lot, {data.sold_kg:.0f} of {data.lot_kg:.0f} kg: ready for anchorZKSettlement.",
            commitment_hash=commitment, public_inputs=public_inputs, contract_call=call,
            private_opening=opening)


ZKOriginAndQualityCertifierSkill = ZKContractSettlementSkill  # Track 8 name for the same skill
