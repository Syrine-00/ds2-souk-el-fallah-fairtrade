"""Run the LangGraph agent from the terminal.

  python manage.py run_agent --message "3andi 2000 kg zit zitoun f Sfax, acidity 0.6" --node SFX-WH-001
  python manage.py run_agent --node SFX-WH-001 --oversell          # shows the self-correction loop
  python manage.py run_agent --resume souk-1234abcd --approve --by auditor_sfax
  python manage.py run_agent --resume souk-1234abcd --reject  --by auditor_sfax
  python manage.py run_agent --show souk-1234abcd
"""
import json

from django.core.management.base import BaseCommand, CommandError

from agent import runner


class Command(BaseCommand):
    help = "Start, resume (approve / reject) or show a SoukElFallah agent run."

    def add_arguments(self, parser):
        parser.add_argument("--message", default="", help="Farmer message in Darja / French")
        parser.add_argument("--node", default="", help="Warehouse code, e.g. SFX-WH-001")
        parser.add_argument("--oversell", action="store_true", help="Plan 25%% too much to trigger self-correction")
        parser.add_argument("--resume", help="thread_id of a run waiting for approval")
        decision = parser.add_mutually_exclusive_group()
        decision.add_argument("--approve", action="store_true")
        decision.add_argument("--reject", action="store_true")
        parser.add_argument("--by", default="cli", help="Who takes the decision")
        parser.add_argument("--show", help="thread_id to display")
        parser.add_argument("--json", action="store_true", help="Print the full result as JSON")

    def handle(self, *args, **o):
        try:
            if o["show"]:
                result = runner.get_run(o["show"])
            elif o["resume"]:
                if not (o["approve"] or o["reject"]):
                    raise CommandError("Add --approve or --reject")
                result = runner.resume_agent(o["resume"], approved=o["approve"], by=o["by"])
            else:
                if not (o["message"] or o["node"]):
                    raise CommandError("Give --message and/or --node")
                message = o["message"] or f"Alerte stockage {o['node']}"
                result = runner.start_agent(message, node_code=o["node"], oversell=o["oversell"])
        except ValueError as exc:
            raise CommandError(str(exc))

        if o["json"]:
            self.stdout.write(json.dumps(result, indent=2, ensure_ascii=False, default=str))
            return
        self.stdout.write(f"thread_id: {result['thread_id']}   status: {result['status']}")
        for step in result["trace"]:
            self.stdout.write(f"  - {step['node']}: {step['summary']}")
        if result["status"] == "WAITING_APPROVAL":
            self.stdout.write(self.style.WARNING("Waiting for an auditor. Approval request:"))
            self.stdout.write(json.dumps(result["approval_request"], indent=2, ensure_ascii=False))
            self.stdout.write(f"Approve: python manage.py run_agent --resume {result['thread_id']} --approve "
                              "--by auditor_sfax")
        elif result["status"] == "RUNNING":
            self.stdout.write(self.style.WARNING(f"Still running (next: {result['next_node']}). "
                                                 f"Run --show {result['thread_id']} again in a minute."))
        elif result["status"] == "COMPLETED":
            self.stdout.write(self.style.SUCCESS(f"Recommendation: {result['recommendation']}"))
            if result["explanation"] != result["recommendation"]:
                self.stdout.write(f"Explanation: {result['explanation']}")
            self.stdout.write(f"Saved as AgentLoopExecution #{result['execution_id']}")