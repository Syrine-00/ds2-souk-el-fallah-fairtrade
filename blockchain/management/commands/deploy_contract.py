"""python manage.py deploy_contract  ->  compile TuniSovereignLedger.sol and deploy it on Anvil."""
from django.core.management.base import BaseCommand, CommandError

from blockchain import ledger


class Command(BaseCommand):
    help = "Compile and deploy the TuniSovereignLedger contract on the local Anvil chain."

    def handle(self, *args, **opts):
        try:
            info = ledger.deploy()
        except ConnectionError as exc:
            raise CommandError(str(exc))
        self.stdout.write(self.style.SUCCESS(f"Contract deployed at {info['address']}"))
        self.stdout.write(f"network {info['network']} (chain id {info['chain_id']}), block {info['block_number']}, "
                          f"tx {info['tx_hash']}")
        self.stdout.write(f"saved in {ledger.DEPLOYMENT_FILE.relative_to(ledger.ROOT)}")
