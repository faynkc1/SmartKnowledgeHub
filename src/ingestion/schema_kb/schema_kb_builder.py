"""Build Schema Knowledge Base from extracted TableSchema objects.

Produces two levels of chunks:
  - Table-level: DDL-like full schema with business description
  - Column-level: One chunk per column with field name, type, description, samples

Both levels are embedded and stored in the schema_knowledge Chroma collection
for semantic retrieval during Text-to-SQL query processing.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.core.settings import Settings
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.schema_kb.schema_extractor import TableSchema
from src.libs.llm.base_llm import ChatMessage, LLMFactory
from src.libs.vector_store.base_vector_store import VectorRecord
from src.libs.vector_store.chroma_store import ChromaStore
from src.observability.logger import get_logger

_log = get_logger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)


class SchemaKBBuilder:
    """Build the Schema Knowledge Base from extracted table schemas."""

    def __init__(self, settings: Settings, use_llm: bool = True):
        self._settings = settings
        self._use_llm = use_llm
        self._encoder = DenseEncoder(settings)
        self._store = ChromaStore(settings, collection_name=settings.schema_kb.collection_name)

        # Load description prompt
        prompt_path = (
            Path(__file__).resolve().parent.parent.parent.parent
            / "config" / "prompts" / "schema_description.txt"
        )
        self._desc_prompt = ""
        if prompt_path.exists():
            self._desc_prompt = prompt_path.read_text(encoding="utf-8")

        if use_llm and not self._desc_prompt:
            _log.warning("SchemaKBBuilder: description prompt not found, skipping LLM descriptions")
            self._use_llm = False

    def build(self, schemas: list[TableSchema]) -> int:
        """Build the Schema KB from extracted schemas.

        Returns total number of chunks stored.
        """
        total = 0
        for schema in schemas:
            # Generate descriptions (LLM or rule-based)
            desc = self._get_descriptions(schema)

            # Store table-level chunk
            table_chunk = self._build_table_chunk(schema, desc)
            self._store_chunk(table_chunk)
            total += 1

            # Store column-level chunks
            for col in schema.columns:
                col_chunk = self._build_column_chunk(schema, col, desc)
                self._store_chunk(col_chunk)
                total += 1

        _log.info("SchemaKBBuilder: stored %d chunks in %s", total, self._settings.schema_kb.collection_name)
        return total

    # ------------------------------------------------------------------
    # Chunk construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_table_chunk(schema: TableSchema, desc: dict) -> dict:
        """Build a table-level chunk with DDL-like structure."""
        col_lines = []
        for col in schema.columns:
            pk_flag = " PRIMARY KEY" if col.name == schema.primary_key else ""
            null_flag = "" if col.nullable else " NOT NULL"
            col_desc = desc.get("column_descriptions", {}).get(col.name, "")
            desc_part = f"  -- {col_desc}" if col_desc else ""
            col_lines.append(
                f"| {col.name} | {col.dtype}{null_flag}{pk_flag} |{desc_part}"
            )

        table_desc = desc.get("table_description", schema.description or "")
        text_parts = [
            f"【表名】{schema.table_name}",
            f"【表描述】{table_desc}",
            f"【来源文件】{schema.source_file}",
            f"【数据行数】{schema.row_count}",
            f"【主键】{schema.primary_key}",
            "",
            "【字段列表】",
            *col_lines,
        ]

        return {
            "id": f"schema_table_{schema.table_name}",
            "text": "\n".join(text_parts),
            "metadata": {
                "table_name": schema.table_name,
                "schema_type": "table",
                "source_file": schema.source_file,
                "column_count": len(schema.columns),
                "row_count": schema.row_count,
            },
        }

    @staticmethod
    def _build_column_chunk(schema: TableSchema, col: "ColumnSchema", desc: dict) -> dict:
        """Build a column-level chunk for fine-grained semantic matching."""
        col_desc = desc.get("column_descriptions", {}).get(col.name, "")
        sample_str = "; ".join(col.sample_values[:3]) if col.sample_values else "无"
        pk_flag = " (主键)" if col.name == schema.primary_key else ""
        null_info = "可为空" if col.nullable else "不可为空"

        table_desc = desc.get("table_description", "")
        text_parts = [
            f"【表名】{schema.table_name}",
            f"【表描述】{table_desc}",
            f"【字段名】{col.name}{pk_flag}",
            f"【字段类型】{col.dtype}",
            f"【约束】{null_info}",
            f"【字段描述】{col_desc or col.name}",
            f"【示例值】{sample_str}",
        ]

        return {
            "id": f"schema_col_{schema.table_name}_{col.name}",
            "text": "\n".join(text_parts),
            "metadata": {
                "table_name": schema.table_name,
                "column_name": col.name,
                "schema_type": "column",
                "dtype": col.dtype,
                "nullable": col.nullable,
                "source_file": schema.source_file,
            },
        }

    # ------------------------------------------------------------------
    # Storage
    # ------------------------------------------------------------------

    def _store_chunk(self, chunk: dict) -> None:
        """Encode and store a single chunk in the Schema KB collection."""
        vector = self._encoder.encode_query(chunk["text"])
        self._store.upsert(
            [
                VectorRecord(
                    id=chunk["id"],
                    text=chunk["text"],
                    vector=vector,
                    metadata=chunk["metadata"],
                )
            ]
        )

    # ------------------------------------------------------------------
    # Description generation
    # ------------------------------------------------------------------

    def _get_descriptions(self, schema: TableSchema) -> dict:
        """Get table and column descriptions — LLM if available, else rule-based."""
        if self._use_llm and self._desc_prompt:
            try:
                return self._llm_describe(schema)
            except Exception as e:
                _log.warning("LLM description failed for %s: %s", schema.table_name, e)

        return self._rule_describe(schema)

    def _llm_describe(self, schema: TableSchema) -> dict:
        """Use LLM to generate table/column descriptions."""
        cols_info = []
        for col in schema.columns:
            samples = ", ".join(col.sample_values[:3]) if col.sample_values else "无"
            cols_info.append(f"  - {col.name} ({col.dtype}): 示例值=[{samples}]")

        sample_lines = []
        for i, row in enumerate(schema.sample_rows[:2]):
            sample_lines.append(f"  行{i+1}: {row}")

        prompt = (
            f"{self._desc_prompt}\n\n"
            f"表名: {schema.table_name}\n"
            f"字段列表:\n{chr(10).join(cols_info)}\n"
            f"示例数据:\n{chr(10).join(sample_lines)}\n"
        )

        llm = LLMFactory.create(self._settings)
        resp = llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0)
        return self._parse_desc_response(resp.content)

    @staticmethod
    def _parse_desc_response(raw: str) -> dict:
        cleaned = raw.strip()
        m = _FENCE_RE.search(cleaned)
        if m:
            cleaned = m.group(1).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            _log.warning("SchemaKBBuilder: failed to parse LLM description JSON")
            return {}

    @staticmethod
    def _rule_describe(schema: TableSchema) -> dict:
        """Rule-based fallback for table/column descriptions."""
        col_descs = {}
        for col in schema.columns:
            samples = col.sample_values
            if not samples:
                col_descs[col.name] = col.name
            elif all(s.isdigit() for s in samples):
                col_descs[col.name] = f"{col.name}（数值类型）"
            else:
                col_descs[col.name] = f"{col.name}，如{'、'.join(samples[:2])}"

        return {
            "table_description": f"{schema.table_name} 表，包含 {len(schema.columns)} 个字段",
            "column_descriptions": col_descs,
        }
