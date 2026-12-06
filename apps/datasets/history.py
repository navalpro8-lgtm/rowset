from typing import Any

from apps.core.models import AgentApiKey
from apps.datasets.choices import DatasetMutationType
from apps.datasets.models import Dataset, DatasetMutation, agent_actor_label


def _truncate(value: str, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    return value[: max_length - 1] + "…"


def record_dataset_mutation(
    dataset: Dataset,
    mutation_type: DatasetMutationType,
    summary: str,
    *,
    agent_api_key: AgentApiKey | None = None,
    target_type: str = "",
    target_identifier: str | int | None = "",
    metadata: dict[str, Any] | None = None,
) -> DatasetMutation:
    # Summaries and identifiers often embed user-chosen names; truncate them so a
    # long name can never turn a valid write into a database error.
    summary = _truncate(summary, DatasetMutation._meta.get_field("summary").max_length)
    target_identifier = _truncate(
        "" if target_identifier is None else str(target_identifier),
        DatasetMutation._meta.get_field("target_identifier").max_length,
    )
    return DatasetMutation.objects.create(
        dataset=dataset,
        profile=dataset.profile,
        agent_api_key=agent_api_key,
        actor_label=agent_actor_label(agent_api_key),
        mutation_type=mutation_type,
        summary=summary,
        target_type=target_type,
        target_identifier=target_identifier,
        metadata=metadata or {},
    )
