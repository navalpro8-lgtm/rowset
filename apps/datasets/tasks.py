from datetime import timedelta

import requests
from django.utils import timezone
from django_q.tasks import schedule

from apps.datasets.embeddings import EmbeddingProviderError
from apps.datasets.models import Dataset, DatasetRow
from apps.datasets.services import (
    backfill_dataset_vectors,
)
from apps.datasets.services import (
    delete_dataset_row_vectors as delete_dataset_row_vectors_service,
)
from apps.datasets.services import (
    delete_dataset_vectors as delete_dataset_vectors_service,
)
from apps.datasets.services import (
    index_dataset_row_vector as index_dataset_row_vector_service,
)
from apps.datasets.vector_search import VectorStoreError, qdrant_is_enabled
from rowset.utils import get_rowset_logger

logger = get_rowset_logger(__name__)

# Rowset's Django-Q broker is Redis, which has no delivery acknowledgements, so
# max_attempts never re-runs a task that raised. Vector tasks therefore schedule
# their own retries for errors that are likely to pass (provider or Qdrant outage).
VECTOR_TASK_MAX_ATTEMPTS = 4
VECTOR_TASK_RETRY_DELAYS = (
    timedelta(minutes=5),
    timedelta(minutes=30),
    timedelta(hours=2),
)
TRANSIENT_VECTOR_ERRORS = (
    EmbeddingProviderError,
    VectorStoreError,
    requests.RequestException,
    ConnectionError,
    TimeoutError,
)


class VectorIndexIncompleteError(RuntimeError):
    """Raised when a backfill finished with rows that could not be indexed."""


def _retry_delay(attempt: int) -> timedelta:
    return VECTOR_TASK_RETRY_DELAYS[min(attempt - 1, len(VECTOR_TASK_RETRY_DELAYS) - 1)]


def _retry_or_raise(task_path: str, args: tuple, attempt: int, exc: Exception, **context):
    """Schedule the next attempt, or re-raise so Django-Q records the task as failed."""
    if attempt >= VECTOR_TASK_MAX_ATTEMPTS:
        logger.exception(
            "Vector task failed after final attempt",
            task_path=task_path,
            attempt=attempt,
            error_type=type(exc).__name__,
            **context,
        )
        raise exc

    next_attempt = attempt + 1
    schedule(
        task_path,
        *args,
        attempt=next_attempt,
        next_run=timezone.now() + _retry_delay(attempt),
        repeats=1,
    )
    logger.warning(
        "Vector task failed; retry scheduled",
        task_path=task_path,
        attempt=attempt,
        next_attempt=next_attempt,
        error_type=type(exc).__name__,
        **context,
    )


def index_dataset_row_vector(row_id: int, attempt: int = 1) -> None:
    if not qdrant_is_enabled():
        return
    try:
        row = DatasetRow.objects.select_related("dataset").get(id=row_id)
    except DatasetRow.DoesNotExist:
        logger.info("Skipping vector row indexing for missing row", row_id=row_id)
        return

    try:
        index_dataset_row_vector_service(row)
    except TRANSIENT_VECTOR_ERRORS as exc:
        _retry_or_raise(
            "apps.datasets.tasks.index_dataset_row_vector",
            (row_id,),
            attempt,
            exc,
            row_id=row_id,
        )
        return

    logger.info(
        "Vector row indexing complete",
        dataset_id=row.dataset_id,
        dataset_key=str(row.dataset.key),
        row_id=row_id,
        attempt=attempt,
    )


def _run_dataset_backfill(task_path: str, label: str, dataset_id: int, attempt: int) -> None:
    if not qdrant_is_enabled():
        return
    try:
        dataset = Dataset.objects.get(id=dataset_id)
    except Dataset.DoesNotExist:
        logger.info(f"Skipping vector {label} for missing dataset", dataset_id=dataset_id)
        return

    try:
        result = backfill_dataset_vectors(dataset)
        if result.failed:
            raise VectorIndexIncompleteError(
                f"{result.failed} of {result.rows_seen} rows were not indexed."
            )
    except (*TRANSIENT_VECTOR_ERRORS, VectorIndexIncompleteError) as exc:
        # Point ids are deterministic per dataset and row, so re-running the whole
        # backfill only upserts the same points again.
        _retry_or_raise(task_path, (dataset_id,), attempt, exc, dataset_id=dataset_id)
        return

    logger.info(
        f"Vector dataset {label} complete",
        dataset_id=dataset_id,
        dataset_key=str(dataset.key),
        rows_seen=result.rows_seen,
        indexed=result.indexed,
        failed=result.failed,
        attempt=attempt,
    )


def backfill_dataset_vectors_task(dataset_id: int, attempt: int = 1) -> None:
    _run_dataset_backfill(
        "apps.datasets.tasks.backfill_dataset_vectors_task", "backfill", dataset_id, attempt
    )


def reindex_dataset_vectors_task(dataset_id: int, attempt: int = 1) -> None:
    _run_dataset_backfill(
        "apps.datasets.tasks.reindex_dataset_vectors_task", "reindex", dataset_id, attempt
    )


def delete_dataset_row_vectors(dataset_id: int, row_ids: list[int], attempt: int = 1) -> None:
    if not qdrant_is_enabled():
        return
    try:
        dataset = Dataset.objects.get(id=dataset_id)
    except Dataset.DoesNotExist:
        logger.info(
            "Skipping vector row deletion for missing dataset",
            dataset_id=dataset_id,
            row_count=len(row_ids),
        )
        return

    try:
        delete_dataset_row_vectors_service(dataset, row_ids)
    except TRANSIENT_VECTOR_ERRORS as exc:
        _retry_or_raise(
            "apps.datasets.tasks.delete_dataset_row_vectors",
            (dataset_id, row_ids),
            attempt,
            exc,
            dataset_id=dataset_id,
            row_count=len(row_ids),
        )
        return

    logger.info(
        "Vector row deletion complete",
        dataset_id=dataset_id,
        dataset_key=str(dataset.key),
        row_count=len(row_ids),
    )


def delete_dataset_vectors(dataset_id: int, attempt: int = 1) -> None:
    if not qdrant_is_enabled():
        return
    try:
        dataset = Dataset.objects.get(id=dataset_id)
    except Dataset.DoesNotExist:
        logger.info("Skipping vector dataset deletion for missing dataset", dataset_id=dataset_id)
        return

    try:
        delete_dataset_vectors_service(dataset)
    except TRANSIENT_VECTOR_ERRORS as exc:
        _retry_or_raise(
            "apps.datasets.tasks.delete_dataset_vectors",
            (dataset_id,),
            attempt,
            exc,
            dataset_id=dataset_id,
        )
        return

    logger.info(
        "Vector dataset deletion complete",
        dataset_id=dataset_id,
        dataset_key=str(dataset.key),
    )
