from django.core.management.base import BaseCommand
from django.db import transaction

from apps.datasets.choices import DatasetMutationType
from apps.datasets.models import Dataset
from apps.datasets.services import current_preview_rows


class Command(BaseCommand):
    help = (
        "Recompute Dataset.preview_rows from stored rows for datasets that have rows or "
        "have had rows deleted, so deleted row values stop showing on the dashboard."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Count stale previews without changing them.",
        )

    def handle(self, *args, **options):
        dataset_ids = (
            Dataset.objects.filter(row_count__gt=0)
            .union(Dataset.objects.filter(mutations__mutation_type=DatasetMutationType.ROW_DELETED))
            .values_list("id", flat=True)
        )
        checked = 0
        stale = 0
        for dataset_id in dataset_ids.iterator():
            checked += 1
            with transaction.atomic():
                dataset = Dataset.objects.select_for_update().get(id=dataset_id)
                preview_rows = current_preview_rows(dataset)
                if dataset.preview_rows == preview_rows:
                    continue
                stale += 1
                if not options["dry_run"]:
                    dataset.preview_rows = preview_rows
                    dataset.save(update_fields=["preview_rows"])

        action = "would refresh" if options["dry_run"] else "refreshed"
        self.stdout.write(
            self.style.SUCCESS(f"Checked {checked} dataset(s); {action} {stale} stale preview(s).")
        )
