from typing import List, Optional

import strawberry
import strawberry_django
from asgiref.sync import sync_to_async
from strawberry.dataloader import DataLoader
from strawberry.django.views import AsyncGraphQLView
from strawberry.types import Info
from strawberry_django.optimizer import DjangoOptimizerExtension

from core import models


# ---------- DataLoader ----------
async def load_latest_anomalies(node_ids: List[int]):
    """Receives ALL the node ids asked in the request, makes ONE query."""
    print("DataLoader batch:", node_ids)
    rows = await sync_to_async(list)(
        models.AnomalyAndForecastEvent.objects
        .filter(node_id__in=node_ids)
        .order_by("node_id", "-detected_at")
    )
    latest = {}
    for row in rows:
        latest.setdefault(row.node_id, row)   # first row per node = most recent
    return [latest.get(node_id) for node_id in node_ids]   # same order as node_ids


class LoaderContext:
    """One set of loaders per HTTP request (never share a loader between requests)."""
    def __init__(self):
        self.latest_anomaly_loader = DataLoader(load_fn=load_latest_anomalies)


class DataLoaderGraphQLView(AsyncGraphQLView):
    async def get_context(self, request, response):
        context = await super().get_context(request, response)
        context.loaders = LoaderContext()
        return context

@strawberry_django.type(models.OnChainZKReceipt)
class ZKReceiptType:
    id: strawberry.auto
    zk_commitment_hash: strawberry.auto
    tx_hash: strawberry.auto
    block_number: strawberry.auto
    network_name: strawberry.auto
    is_verified_on_chain: strawberry.auto


@strawberry_django.type(models.AgentLoopExecution)
class AgentExecutionType:
    id: strawberry.auto
    thread_id: strawberry.auto
    trigger_source: strawberry.auto
    final_recommendation: strawberry.auto
    confidence_score: strawberry.auto
    created_at: strawberry.auto
    zk_receipt: Optional[ZKReceiptType]


@strawberry_django.type(models.AnomalyAndForecastEvent)
class AnomalyType:
    id: strawberry.auto
    anomaly_type: strawberry.auto
    severity: strawberry.auto
    isolation_forest_score: strawberry.auto
    forecasted_price_change: strawberry.auto
    detected_at: strawberry.auto

    @classmethod
    def get_queryset(cls, queryset, info, **kwargs):
        return queryset.order_by("-detected_at")


@strawberry_django.type(models.TelemetryReading)
class ReadingType:
    id: strawberry.auto
    timestamp: strawberry.auto
    metric_type: strawberry.auto
    value: strawberry.auto

    @classmethod
    def get_queryset(cls, queryset, info, **kwargs):
        return queryset.order_by("-timestamp")


@strawberry_django.type(models.ResourceNodePlot)
class NodeType:
    id: strawberry.auto
    node_code: strawberry.auto
    crop_or_sector_type: strawberry.auto
    is_dispatch_active: strawberry.auto
    readings: List[ReadingType] = strawberry_django.field(pagination=True)
    anomalies: List[AnomalyType] = strawberry_django.field(pagination=True)
    @strawberry.field
    async def latest_anomaly(self, root: strawberry.Parent[models.ResourceNodePlot],
                             info: Info) -> Optional[AnomalyType]:
        return await info.context.loaders.latest_anomaly_loader.load(root.pk)


@strawberry_django.type(models.CooperativeUnit)
class CooperativeType:
    id: strawberry.auto
    name: strawberry.auto
    governorate: strawberry.auto
    nodes: List[NodeType]


@strawberry.type
class Query:
    cooperatives: List[CooperativeType] = strawberry_django.field()
    agent_executions: List[AgentExecutionType] = strawberry_django.field()


schema = strawberry.Schema(query=Query, extensions=[DjangoOptimizerExtension])