"""REST trigger of the agent (week 3).

  POST /api/v1/agent/darja-intent/                  start a run from a farmer message (any logged-in role)
  GET  /api/v1/agent/runs/<thread_id>/              status, trace, approval request (any logged-in role)
  POST /api/v1/agent/runs/<thread_id>/decision/     {"approved": true|false}  (auditor / national admin ONLY)
"""
from rest_framework import serializers, status
from rest_framework.response import Response
from rest_framework.views import APIView

from core.api_rest import HasRole, IsCoopMember

from . import runner


class CanApproveSettlement(HasRole):
    """The human in the loop: an AI service account must never approve its own settlement."""
    allowed_roles = ("REGIONAL_AUDITOR", "NATIONAL_ADMIN")


class DarjaIntentSerializer(serializers.Serializer):
    message = serializers.CharField(max_length=2000)
    node_code = serializers.CharField(max_length=64, required=False, allow_blank=True, default="")
    oversell = serializers.BooleanField(required=False, default=False)


class DecisionSerializer(serializers.Serializer):
    approved = serializers.BooleanField()


class DarjaIntentView(APIView):
    permission_classes = [IsCoopMember]

    def post(self, request):
        data = DarjaIntentSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        result = runner.start_agent(data.validated_data["message"], node_code=data.validated_data["node_code"],
                                    oversell=data.validated_data["oversell"])
        code = status.HTTP_202_ACCEPTED if result["status"] == "WAITING_APPROVAL" else status.HTTP_201_CREATED
        return Response(result, status=code)


class RunView(APIView):
    permission_classes = [IsCoopMember]

    def get(self, request, thread_id):
        result = runner.get_run(thread_id)
        if result["status"] == "UNKNOWN":
            return Response({"detail": "Unknown run"}, status=status.HTTP_404_NOT_FOUND)
        return Response(result)


class DecisionView(APIView):
    permission_classes = [CanApproveSettlement]

    def post(self, request, thread_id):
        data = DecisionSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            result = runner.resume_agent(thread_id, approved=data.validated_data["approved"],
                                         by=request.user.username)
        except ValueError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_409_CONFLICT)
        return Response(result)
