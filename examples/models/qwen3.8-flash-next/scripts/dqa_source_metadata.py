import json


def restore_metadata(prompt, row):
    if "metadata" in row or "source_json" not in row:
        return prompt

    source = json.loads(row["source_json"])
    if not isinstance(source, dict):
        raise ValueError("DQA source_json must contain a JSON object")

    metadata = source.get("metadata")
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("DQA source_json.metadata must contain an object")

    row["metadata"] = metadata if metadata is not None else {}
    return prompt
