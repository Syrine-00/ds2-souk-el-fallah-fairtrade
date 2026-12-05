"""python manage.py evaluate_detector  ->  Precision / Recall / F1 report in reports/."""
import json
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from ml.evaluate import run_evaluation, to_markdown


class Command(BaseCommand):
    help = "Evaluate Z-score, IsolationForest and the combined detector on labeled synthetic anomalies."

    def add_arguments(self, parser):
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--days", type=int, default=90)
        parser.add_argument("--output-dir", default=str(Path(settings.BASE_DIR) / "reports"))

    def handle(self, *args, **opts):
        out = Path(opts["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        report = run_evaluation(seed=opts["seed"], days=opts["days"], plot_path=out / "ml_detection_sfax.png")
        (out / "ml_evaluation.md").write_text(to_markdown(report), encoding="utf-8")
        (out / "ml_evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.stdout.write(to_markdown(report))
        self.stdout.write(self.style.SUCCESS(f"Report written to {out}: ml_evaluation.md, ml_evaluation.json, ml_detection_sfax.png"))
