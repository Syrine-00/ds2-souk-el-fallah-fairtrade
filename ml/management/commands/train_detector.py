"""python manage.py train_detector  ->  fit the detector and save it to settings.ML_MODEL_PATH."""
from django.conf import settings
from django.core.management.base import BaseCommand

from ml.service import reset_detector
from ml.training import DEFAULT_CONTAMINATION, train_detector


class Command(BaseCommand):
    help = "Train the hoarding detector (IsolationForest on the clean synthetic reference period) and save it."

    def add_arguments(self, parser):
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--days", type=int, default=90)
        parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION)

    def handle(self, *args, **opts):
        detector = train_detector(seed=opts["seed"], days=opts["days"], contamination=opts["contamination"])
        detector.save(settings.ML_MODEL_PATH)
        reset_detector()  # this process will reload the new file
        self.stdout.write(self.style.SUCCESS(
            f"Model saved to {settings.ML_MODEL_PATH} "
            f"(contamination={opts['contamination']}, features={detector.iforest.features})"))
        self.stdout.write("Restart grpc_server.py and runserver so they load the new model.")
