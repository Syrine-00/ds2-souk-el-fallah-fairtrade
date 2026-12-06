"""python manage.py check_llm  ->  send one real Darja message to the configured LLM (Groq or Ollama)."""
import time

from django.core.management.base import BaseCommand, CommandError

from agent import llm
from agent.graph import _llm_extract


class Command(BaseCommand):
    help = "Check that the agent's LLM (LLM_PROVIDER in .env) answers."

    def add_arguments(self, parser):
        parser.add_argument("--message", default="3andi zouz tonnes zit zitoun f Sfax, el acidite 0.6")

    def handle(self, *args, **opts):
        self.stdout.write(f"Provider / model: {llm.describe()}")
        start = time.time()
        try:
            answer = _llm_extract(opts["message"])
        except Exception as exc:
            raise CommandError(f"LLM call failed: {exc}")
        self.stdout.write(f"Message : {opts['message']}")
        self.stdout.write(f"LLM read: {answer}")
        self.stdout.write(self.style.SUCCESS(f"OK - real LLM answer in {time.time() - start:.1f} s"))
