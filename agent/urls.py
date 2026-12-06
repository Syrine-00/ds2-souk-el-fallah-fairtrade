from django.urls import path

from .api import DarjaIntentView, DecisionView, RunView

urlpatterns = [
    path("darja-intent/", DarjaIntentView.as_view()),
    path("runs/<str:thread_id>/", RunView.as_view()),
    path("runs/<str:thread_id>/decision/", DecisionView.as_view()),
]
