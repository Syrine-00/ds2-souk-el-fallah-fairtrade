from django.contrib import admin
from django.urls import include, path
from django.views.decorators.csrf import csrf_exempt
from rest_framework.routers import DefaultRouter
from rest_framework_simplejwt.views import TokenRefreshView

from core.api_rest import (AnomalyViewSet, CooperativeViewSet, LoginView,
                           RegisterView, TelemetryViewSet, ZKReceiptViewSet)
from agent.api import DarjaIntentView
from core.schema_graphql import DataLoaderGraphQLView, schema

# The router builds the URLs of each ViewSet automatically
router = DefaultRouter()
router.register("cooperatives", CooperativeViewSet)
router.register("telemetry", TelemetryViewSet)
router.register("anomalies", AnomalyViewSet)
router.register("zk-receipts", ZKReceiptViewSet)

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/auth/register/", RegisterView.as_view()),
    path("api/auth/login/", LoginView.as_view()),
    path("api/auth/refresh/", TokenRefreshView.as_view()),
    path("api/v1/darja-intent/", DarjaIntentView.as_view()),  # week 3: the spec's trigger URL
    path("api/v1/agent/", include("agent.urls")),  # week 3: LangGraph agent (same view + runs + decision)
    path("api/v1/", include(router.urls)),
    path("graphql/", csrf_exempt(DataLoaderGraphQLView.as_view(schema=schema))),
]
