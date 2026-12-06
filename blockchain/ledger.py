"""Talk to the TuniSovereignLedger smart contract on the local Anvil blockchain (Web3.py).

  compile_contract()   Solidity source -> ABI + bytecode (py-solc-x downloads solc 0.8.20 once)
  deploy()             send the bytecode in a transaction -> contract address (saved in deployment.json)
  get_contract()       reconnect to the deployed contract (redeploys if Anvil was restarted)
  anchor_settlement()  call anchorZKSettlement -> transaction receipt, or the revert reason
  read_settlement()    read back what the chain stored for a commitment
  verify_on_chain()    check the stored values match what we sent

Anvil gives 10 test accounts that are already unlocked, so transactions are sent with
{"from": account} and no private key is handled in our code. On a public testnet we would
sign with a private key instead; the rest of the code would not change.
"""
import json
import os
from pathlib import Path

from web3 import Web3
from web3.exceptions import ContractLogicError

ROOT = Path(__file__).resolve().parent.parent
CONTRACT_FILE = ROOT / "contracts" / "TuniSovereignLedger.sol"
DEPLOYMENT_FILE = ROOT / "blockchain" / "deployment.json"
SOLC_VERSION = "0.8.20"
NETWORK_NAME = "Foundry-Anvil-Local"
FIELDS = ["zk_commitment_hash", "governorate", "agent_thread_id", "allocated_units", "max_quota_units",
          "payout_millimes", "timestamp", "verifier_agent"]  # same order as the Solidity struct


def provider_url():
    return os.getenv("WEB3_PROVIDER_URL", "http://127.0.0.1:8545")


def connect():
    w3 = Web3(Web3.HTTPProvider(provider_url(), request_kwargs={"timeout": 15}))
    if not w3.is_connected():
        raise ConnectionError(f"No blockchain at {provider_url()}. Start it with: docker compose up -d anvil")
    return w3


def is_chain_available():
    try:
        connect()
        return True
    except Exception:
        return False


def compile_contract():
    import solcx  # py-solc-x
    if SOLC_VERSION not in [str(v) for v in solcx.get_installed_solc_versions()]:
        solcx.install_solc(SOLC_VERSION)  # one-time download of the official compiler
    output = solcx.compile_files([str(CONTRACT_FILE)], output_values=["abi", "bin"], solc_version=SOLC_VERSION)
    key = next(k for k in output if k.endswith(":TuniSovereignLedger"))
    return output[key]["abi"], output[key]["bin"]


def deploy():
    w3 = connect()
    abi, bytecode = compile_contract()
    deployer = w3.eth.accounts[0]
    tx_hash = w3.eth.contract(abi=abi, bytecode=bytecode).constructor().transact({"from": deployer})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    info = {"address": receipt.contractAddress, "abi": abi, "network": NETWORK_NAME,
            "chain_id": w3.eth.chain_id, "deployer": deployer,
            "tx_hash": w3.to_hex(tx_hash), "block_number": receipt.blockNumber}
    DEPLOYMENT_FILE.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def get_contract():
    """(w3, contract, deployment info). Anvil keeps its state in memory: after a restart the
    contract is gone, so we deploy it again instead of failing."""
    w3 = connect()
    if DEPLOYMENT_FILE.exists():
        info = json.loads(DEPLOYMENT_FILE.read_text(encoding="utf-8"))
        if info.get("chain_id") == w3.eth.chain_id and w3.eth.get_code(info["address"]):
            return w3, w3.eth.contract(address=info["address"], abi=info["abi"]), info
    info = deploy()
    return w3, w3.eth.contract(address=info["address"], abi=info["abi"]), info


def _revert_reason(exc):
    text = getattr(exc, "message", None) or str(exc)
    return text.replace("execution reverted: ", "").strip()


def anchor_settlement(commitment_hash, governorate, agent_thread_id, allocated_units, max_quota_units,
                      payout_millimes=0):
    """Send anchorZKSettlement. Returns status ANCHORED with the receipt, or REVERTED with the reason
    (the contract refused: quota breach or commitment already anchored)."""
    w3, contract, info = get_contract()
    call = contract.functions.anchorZKSettlement(
        Web3.to_bytes(hexstr=commitment_hash), governorate, agent_thread_id,
        int(allocated_units), int(max_quota_units), int(payout_millimes))
    base = {"network": info["network"], "chain_id": info["chain_id"], "contract_address": info["address"]}
    try:
        tx_hash = call.transact({"from": w3.eth.accounts[0]})  # Web3 simulates first: a require() fails here
    except ContractLogicError as exc:
        return {**base, "status": "REVERTED", "reason": _revert_reason(exc)}
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    return {**base, "status": "ANCHORED" if receipt.status == 1 else "FAILED",
            "tx_hash": w3.to_hex(tx_hash), "block_number": receipt.blockNumber, "gas_used": receipt.gasUsed}


def read_settlement(commitment_hash):
    _, contract, _ = get_contract()
    values = contract.functions.settlements(Web3.to_bytes(hexstr=commitment_hash)).call()
    record = dict(zip(FIELDS, values))
    record["zk_commitment_hash"] = Web3.to_hex(record["zk_commitment_hash"])
    return record


def verify_on_chain(commitment_hash, governorate, agent_thread_id, allocated_units, max_quota_units):
    """Read the chain back and compare with what we sent: the proof stored in Django is checked, not assumed."""
    stored = read_settlement(commitment_hash)
    checks = {
        "anchored": stored["timestamp"] > 0,
        "governorate": stored["governorate"] == governorate,
        "agent_thread_id": stored["agent_thread_id"] == agent_thread_id,
        "allocated_units": stored["allocated_units"] == int(allocated_units),
        "max_quota_units": stored["max_quota_units"] == int(max_quota_units),
    }
    return {"verified": all(checks.values()), "checks": checks, "on_chain": stored}
