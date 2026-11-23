"""The JSON schema of S3's edit file, generated for the browser viewer (S5-R6, ruling 14).

The viewer validates every export against ``viewer/src/generated/edits.schema.json``. That file is this
module's output, committed, and a test keeps it equal to the model. The schema is pydantic's validation schema
of ``EditFile`` with ``$id`` set to the edit schema name; nothing else is added or removed here (the viewer's
generator strips the ``discriminator`` keyword in memory only, because ajv refuses its ``mapping``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from world2.proxy.edit import EDITS_SCHEMA, EditFile


def edits_json_schema() -> dict[str, Any]:
    """The validation schema of ``world2.edits/1`` with ``$id`` set."""
    schema = EditFile.model_json_schema(by_alias=True, mode="validation")
    schema["$id"] = EDITS_SCHEMA
    return schema


def schema_text() -> str:
    """Deterministic text of the schema: sorted keys, 2-space indent, final newline."""
    return json.dumps(edits_json_schema(), sort_keys=True, indent=2) + "\n"


def write_schema(path: Path) -> Path:
    """Write the schema text to ``path`` (parents created) and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema_text(), encoding="utf-8")
    return path
