MAX_COLUMN_DESCRIPTION_LENGTH = 2000
MAX_DATASET_DESCRIPTION_LENGTH = 2000
MAX_DATASET_INSTRUCTIONS_LENGTH = 8000
MAX_DATASET_METADATA_BYTES = 32 * 1024
MAX_DATASET_IMAGE_BYTES = 8 * 1024 * 1024
MAX_DATASET_IMAGE_PIXELS = 25_000_000
MAX_DATASET_AUDIO_BYTES = 32 * 1024 * 1024
MAX_PROJECT_METADATA_BYTES = 32 * 1024
# Headers are stored in fixed-length columns (Dataset.index_column, DatasetAsset.column_name,
# DatasetRelationship.source_column), so they share their 255-character limit.
MAX_HEADER_LENGTH = 255
# DatasetRow.index_value is a CharField(max_length=1024) with a unique index.
MAX_INDEX_VALUE_LENGTH = 1024
