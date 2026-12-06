// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title TuniSovereignLedger - Track 8 SoukElFallah-FairTrade
/// @notice Anchors the settlement of a harvest lot released from a hoarding warehouse:
///         the lot is sold directly to co-op buyers and the producer is paid.
///         Only a SHA-256 commitment of the private lot data (owner, exact acidity, salt)
///         is stored here; the quality grade and quantities are public.
contract TuniSovereignLedger {
    struct VerifiedSettlement {
        bytes32 zkCommitmentHash;   // SHA-256 commitment built by ZKContractSettlementSkill
        string governorate;         // e.g. "Sfax"
        string agentThreadId;       // LangGraph thread that decided the settlement
        uint256 allocatedUnits;     // kg sold to the matched co-op buyers
        uint256 maxQuotaUnits;      // kg registered in the harvest lot
        uint256 payoutMillimes;     // producer payout (1 TND = 1000 millimes)
        uint256 timestamp;          // block time; 0 means "not anchored yet"
        address verifierAgent;      // account that sent the transaction (the agent)
    }

    mapping(bytes32 => VerifiedSettlement) public settlements;
    bytes32[] public settlementHashes;

    event SettlementAnchored(
        bytes32 indexed zkCommitmentHash,
        string governorate,
        string agentThreadId,
        uint256 allocatedUnits,
        uint256 payoutMillimes,
        uint256 timestamp
    );

    function anchorZKSettlement(
        bytes32 _zkCommitmentHash,
        string calldata _governorate,
        string calldata _agentThreadId,
        uint256 _allocatedUnits,
        uint256 _maxQuotaUnits,
        uint256 _payoutMillimes
    ) external {
        // Rule 1: never sell more than the registered lot (the same rule the ZK skill checks first)
        require(_allocatedUnits <= _maxQuotaUnits, "Quota breach rejected by smart contract");
        // Rule 2: a lot can be settled (and paid) only once
        require(settlements[_zkCommitmentHash].timestamp == 0, "Commitment already anchored");

        settlements[_zkCommitmentHash] = VerifiedSettlement({
            zkCommitmentHash: _zkCommitmentHash,
            governorate: _governorate,
            agentThreadId: _agentThreadId,
            allocatedUnits: _allocatedUnits,
            maxQuotaUnits: _maxQuotaUnits,
            payoutMillimes: _payoutMillimes,
            timestamp: block.timestamp,
            verifierAgent: msg.sender
        });
        settlementHashes.push(_zkCommitmentHash);

        emit SettlementAnchored(_zkCommitmentHash, _governorate, _agentThreadId,
                                _allocatedUnits, _payoutMillimes, block.timestamp);
    }

    function settlementCount() external view returns (uint256) {
        return settlementHashes.length;
    }
}
