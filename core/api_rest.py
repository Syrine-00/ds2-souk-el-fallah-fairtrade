from django.contrib.auth import password_validation
from rest_framework import generics, permissions, serializers, viewsets
from rest_framework_simplejwt.serializers import TokenObtainPairSerializer
from rest_framework_simplejwt.views import TokenObtainPairView

from .signals import telemetry_batch_ingested
from .models import (
    AnomalyAndForecastEvent,
    CooperativeUnit,
    OnChainZKReceipt,
    StakeholderUser,
    TelemetryReading,
)


# ---- 1. Register and login --------------------------------------------------
class RegisterSerializer(serializers.ModelSerializer):
    class Meta:
        model = StakeholderUser
        # no "role" here: nobody can choose their own role when signing up
        fields = ["username", "password", "email", "governorate", "wallet_address", "preferred_dialect"]
        extra_kwargs = {"password": {"write_only": True}}

    def validate_password(self, value):
        password_validation.validate_password(value)  # Django's rules: length, too common...
        return value

    def create(self, validated_data):
        return StakeholderUser.objects.create_user(**validated_data)  # hashes the password


class RegisterView(generics.CreateAPIView):
    serializer_class = RegisterSerializer
    permission_classes = [permissions.AllowAny]


class TokenSerializer(TokenObtainPairSerializer):
    @classmethod
    def get_token(cls, user):
        token = super().get_token(user)
        token["role"] = user.role  # our extra information inside the token
        token["governorate"] = user.governorate
        token["wallet_address"] = user.wallet_address or ""
        return token


class LoginView(TokenObtainPairView):
    serializer_class = TokenSerializer


# ---- 2. Permissions: a user can enter if his role is in the list -----------
class HasRole(permissions.BasePermission):
    allowed_roles = ()

    def has_permission(self, request, view):
        return request.user.is_authenticated and request.user.role in self.allowed_roles


class IsCoopMember(HasRole):  # every role
    allowed_roles = ("COOP_MEMBER", "REGIONAL_AUDITOR", "NATIONAL_ADMIN", "AGENT_SERVICE")


class IsRegionalAuditor(HasRole):  # auditors and above
    allowed_roles = ("REGIONAL_AUDITOR", "NATIONAL_ADMIN", "AGENT_SERVICE")


class IsNationalAdmin(HasRole):  # admins only
    allowed_roles = ("NATIONAL_ADMIN",)


# ---- 3. Serializers: model <-> JSON, and validation of the data -------------
class CooperativeSerializer(serializers.ModelSerializer):
    class Meta:
        model = CooperativeUnit
        fields = "__all__"


class TelemetrySerializer(serializers.ModelSerializer):
    class Meta:
        model = TelemetryReading
        fields = "__all__"

    def validate(self, data):
        if data["metric_type"] == "HUMIDITY" and not 0 <= data["value"] <= 100:
            raise serializers.ValidationError("Humidity must be between 0 and 100.")
        if data["metric_type"] != "TEMP" and data["value"] < 0:
            raise serializers.ValidationError("Only temperature can be negative.")
        return data


class AnomalySerializer(serializers.ModelSerializer):
    class Meta:
        model = AnomalyAndForecastEvent
        fields = "__all__"


class ZKReceiptSerializer(serializers.ModelSerializer):
    class Meta:
        model = OnChainZKReceipt
        fields = "__all__"


# ---- 4. ViewSets: one class = list, read, create, update, delete ------------
class CooperativeViewSet(viewsets.ModelViewSet):
    queryset = CooperativeUnit.objects.order_by("name")
    serializer_class = CooperativeSerializer
    filterset_fields = ["governorate"]

    def get_permissions(self):
        if self.action in ("list", "retrieve"):
            return [IsCoopMember()]  # everybody can read
        return [IsNationalAdmin()]  # only admins can create, change or delete


class TelemetryViewSet(viewsets.ModelViewSet):
    queryset = TelemetryReading.objects.order_by("-timestamp")
    serializer_class = TelemetrySerializer
    permission_classes = [IsCoopMember]
    filterset_fields = ["node", "metric_type"]
    http_method_names = ["get", "post", "head", "options"]  # a sensor reading is never edited

    def perform_create(self, serializer):
        reading = serializer.save(ingestion_protocol="REST")
        telemetry_batch_ingested.send_robust(sender=self.__class__, node_codes=[reading.node.node_code],
                                             since=reading.timestamp)


class AnomalyViewSet(viewsets.ModelViewSet):
    queryset = AnomalyAndForecastEvent.objects.order_by("-detected_at")
    serializer_class = AnomalySerializer
    permission_classes = [IsRegionalAuditor]
    filterset_fields = ["node", "severity", "anomaly_type"]


class ZKReceiptViewSet(viewsets.ReadOnlyModelViewSet):  # read only: receipts come from the blockchain
    queryset = OnChainZKReceipt.objects.order_by("-block_number")
    serializer_class = ZKReceiptSerializer
    permission_classes = [IsCoopMember]
    filterset_fields = ["network_name", "is_verified_on_chain"]