"""Custom signals of the core app.

telemetry_batch_ingested is sent ONCE after a batch of readings is stored
(end of a gRPC stream, or one REST reading). Whoever needs to react (the ML app
today, the LangGraph agent in week 3) connects a receiver: core never imports them.

kwargs: node_codes (list of str), since (datetime of the first reading of the batch)
"""
from django.dispatch import Signal

telemetry_batch_ingested = Signal()
