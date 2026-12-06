"""Tests for sparse/imperfect clinical table block normalization."""

from openmrs_ai_core.table_blocks import (
    block_temporal_text_and_refs,
    enforce_product_citation_contract,
    normalize_product_blocks,
)


def test_normalize_backfills_optional_missing_cell_keys():
    blocks = [
        {
            "kind": "table",
            "title": "Active medications",
            "columns": [
                {"key": "medication", "label": "Medication"},
                {"key": "dose", "label": "Dose"},
                {"key": "route", "label": "Route"},
                {"key": "notes", "label": "Notes"},
            ],
            "rows": [
                {
                    "cells": {
                        "medication": {"text": "Stavudine", "refs": [12]},
                        "dose": {"text": "30 mg", "refs": [12]},
                    }
                },
                {
                    "cells": {
                        "medication": {"text": "Co-trimoxazole", "refs": [13]},
                        "dose": {"text": "960 mg", "refs": [13]},
                        "route": {"text": "Oral", "refs": [13]},
                    }
                },
            ],
        }
    ]

    normalized, issues = normalize_product_blocks(blocks)

    assert issues == []
    assert len(normalized) == 1
    table = normalized[0]
    # "notes" column is empty across all rows and gets pruned; "route" stays because row 2 has "Oral".
    assert [c["key"] for c in table["columns"]] == ["medication", "dose", "route"]
    assert table["rows"][0]["cells"]["route"] == {"text": "", "refs": []}
    assert table["rows"][1]["cells"]["route"] == {"text": "Oral", "refs": [13]}


def test_normalize_remaps_column_labels_and_allows_empty_placeholders():
    blocks = [
        {
            "kind": "table",
            "title": "HIV visits",
            "columns": [
                {"key": "date", "label": "Date"},
                {"key": "condition", "label": "Condition"},
            ],
            "rows": [
                {
                    "cells": {
                        "Date": {"text": "—", "refs": [1]},
                        "Condition": {"text": "Oral candidiasis", "refs": [1]},
                    }
                }
            ],
        }
    ]

    normalized, issues = normalize_product_blocks(blocks)

    assert issues == []
    assert len(normalized) == 1
    assert normalized[0]["rows"][0]["cells"]["date"] == {"text": "—", "refs": [1]}
    assert normalized[0]["rows"][0]["cells"]["condition"] == {
        "text": "Oral candidiasis",
        "refs": [1],
    }


def test_normalize_still_rejects_unknown_keys_and_non_object_cells():
    unknown_key_block = [
        {
            "kind": "table",
            "title": "Medications",
            "columns": [
                {"key": "med", "label": "Medication"},
                {"key": "dose", "label": "Dose"},
            ],
            "rows": [
                {
                    "cells": {
                        "med": {"text": "Aspirin", "refs": [1]},
                        "unexpected_column": {"text": "81 mg", "refs": [1]},
                    }
                }
            ],
        }
    ]
    normalized, issues = normalize_product_blocks(unknown_key_block)
    assert normalized == []
    assert issues and issues[0]["id"] == "table_contract"

    flat_cell_block = [
        {
            "kind": "table",
            "title": "Medications",
            "columns": [{"key": "med", "label": "Medication"}],
            "rows": [{"cells": {"med": "Aspirin"}}],
        }
    ]
    normalized2, issues2 = normalize_product_blocks(flat_cell_block)
    assert normalized2 == []
    assert issues2 and issues2[0]["id"] == "table_contract"


def test_normalize_repairs_flat_single_cell_rows_with_consistent_refs():
    blocks = [
        {
            "kind": "table",
            "title": "Weight trend",
            "columns": [
                {"key": "date", "label": "Date"},
                {"key": "weight", "label": "Weight"},
            ],
            "rows": [
                {"cells": {"col": {"text": "2026-01-15", "refs": [4]}}},
                {"cells": {"col": {"text": "62.5 kg", "refs": [4]}}},
                {"cells": {"col": {"text": "2026-06-20", "refs": [9]}}},
                {"cells": {"col": {"text": "65 kg", "refs": [9]}}},
            ],
        }
    ]
    normalized, issues = normalize_product_blocks(blocks)
    assert issues == []
    assert len(normalized) == 1
    assert normalized[0]["rows"] == [
        {"cells": {"date": {"text": "2026-01-15", "refs": [4]}, "weight": {"text": "62.5 kg", "refs": [4]}}},
        {"cells": {"date": {"text": "2026-06-20", "refs": [9]}, "weight": {"text": "65 kg", "refs": [9]}}},
    ]


def test_normalize_withholds_all_empty_column_table():
    blocks = [
        {
            "kind": "table",
            "title": "Empty table",
            "columns": [
                {"key": "date", "label": "Date"},
                {"key": "note", "label": "Note"},
            ],
            "rows": [
                {"cells": {"date": {"text": "   ", "refs": [1]}, "note": {"text": "", "refs": [1]}}},
            ],
        }
    ]
    normalized, issues = normalize_product_blocks(blocks)
    assert normalized == []
    assert issues and issues[0]["id"] == "table_contract"
    assert issues[0]["source_indices"] == [1]


def test_block_temporal_text_and_refs_includes_row_markers():
    blocks = [
        {
            "kind": "table",
            "title": "Labs",
            "columns": [
                {"key": "date", "label": "Date"},
                {"key": "vl", "label": "Viral Load"},
            ],
            "rows": [
                {
                    "cells": {
                        "date": {"text": "2026-08-12", "refs": [12]},
                        "vl": {"text": "Undetectable", "refs": [12, 15]},
                    }
                }
            ],
        }
    ]
    text, refs = block_temporal_text_and_refs(blocks, include_refs=True)
    assert "2026-08-12 [12]" in text
    assert "Undetectable [12][15]" in text
    assert refs == [12, 15]


def test_enforce_product_citation_contract_expands_grouped_and_unions_table_refs():
    blocks = [
        {
            "kind": "table",
            "title": "Medications",
            "columns": [{"key": "med", "label": "Medication"}],
            "rows": [{"cells": {"med": {"text": "TLD", "refs": [21]}}}],
        }
    ]
    answer, citations, issues = enforce_product_citation_contract(
        "Patient takes TLD [19, 17].",
        [5],
        blocks,
    )
    assert answer == "Patient takes TLD [19][17]."
    assert citations == [19, 17, 21]
    assert issues == []
