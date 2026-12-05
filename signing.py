"""HMAC-SHA256 signature of a gRPC TelemetryPacket.

Shared by the simulator (signs) and grpc_server.py (verifies), so both sides
build the exact same message. No Django import here on purpose: the simulator
is a separate process that must not need Django.

Why HMAC and not just TLS?  TLS protects the channel; HMAC proves that each
packet was produced by a sensor that knows the shared secret and was not
modified (a fake price feed is exactly what a speculator would inject).
"""
import hashlib
import hmac


def packet_message(node_code: str, metric_type: str, value: float, iso_timestamp: str) -> bytes:
    # value is formatted with fixed precision so float printing can never differ
    return f"{node_code}|{metric_type}|{value:.6f}|{iso_timestamp}".encode()


def sign_packet(secret: str, node_code: str, metric_type: str, value: float, iso_timestamp: str) -> str:
    msg = packet_message(node_code, metric_type, value, iso_timestamp)
    return hmac.new(secret.encode(), msg, hashlib.sha256).hexdigest()


def verify_packet(secret: str, node_code: str, metric_type: str, value: float,
                  iso_timestamp: str, signature: str) -> bool:
    expected = sign_packet(secret, node_code, metric_type, value, iso_timestamp)
    return hmac.compare_digest(expected, signature or "")  # constant-time comparison
