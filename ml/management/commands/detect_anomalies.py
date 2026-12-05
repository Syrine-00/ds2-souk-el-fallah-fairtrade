"""python manage.py detect_anomalies --node SFX-WH-001  ->  run the detector by hand (demo / debug)."""
from django.core.management.base import BaseCommand, CommandError

from core.models import ResourceNodePlot
from ml.service import get_detector, load_features, run_detection


class Command(BaseCommand):
    help = "Run anomaly detection on a warehouse's recent readings and store new events."

    def add_arguments(self, parser):
        parser.add_argument("--node", help="node_code, e.g. SFX-WH-001 (default: every node)")

    def handle(self, *args, **opts):
        nodes = ResourceNodePlot.objects.all()
        if opts["node"]:
            nodes = nodes.filter(node_code=opts["node"])
            if not nodes.exists():
                raise CommandError(f"Unknown node {opts['node']}")

        for node in nodes:
            feats = load_features(node)
            if feats is None:
                self.stdout.write(f"{node.node_code}: no readings")
                continue
            last = get_detector().detect(feats).iloc[-1]
            row = feats.iloc[-1]
            self.stdout.write(
                f"{node.node_code}: {len(feats)} points | latest: price {row['price_change_pct']:+.1%} vs 14-day "
                f"median, stock cover {row['days_of_cover']:.0f} days, z-flag {bool(last['z_flag'])}, "
                f"forest score {last['if_score']:.3f} -> {last['severity'] or 'normal'}")
            for event in run_detection(node):
                self.stdout.write(self.style.WARNING(
                    f"  new event: {event.severity} {event.anomaly_type} "
                    f"(24h forecast {event.forecasted_price_change:+.1%})"))
