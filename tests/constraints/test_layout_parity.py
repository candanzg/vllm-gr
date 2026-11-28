# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Parity between the CSR layout and the node/edge trie layout."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from vllm_gr.config.models import MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
from vllm_gr.constraints.artifact_compiler import ConstraintTableArtifactCompiler
from vllm_gr.constraints.json_compiler import compile_relations_json
from vllm_gr.constraints.layout import Csr3Layout, TrieLayout, csr3_table_set
from vllm_gr.constraints.table import (
    CONSTRAINT_TABLE_TENSOR_NAMES,
    ConstraintTable,
    trie_pair_key,
    trie_row,
)

pytestmark = pytest.mark.cpu_test

DIGEST = "sha256:" + "d" * 64
VOCAB = 6

CATALOGS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((1, 2, 0), (1, 2, 1), (1, 4, 3), (3, 5, 1), (3, 5, 4)),
    ((1, 2, 5), (1, 4, 0), (4, 0, 2), (4, 0, 3), (4, 5, 1)),
)


class ToyTokenizer:
    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [int(token) for token in tokens]


def _table(catalog_count: int) -> ConstraintTable:
    compiler = ConstraintTableArtifactCompiler(ToyTokenizer(), VOCAB, tokenizer_digest=DIGEST)
    documents = [
        compile_relations_json([[str(v) for v in sid] for sid in source])
        for source in CATALOGS[:catalog_count]
    ]
    return (
        compiler.compile_tries(documents) if catalog_count > 1 else compiler.compile(documents[0])
    )


def _reachable_prefixes(
    table: ConstraintTable, root: int
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Every reachable step-1 and step-2 prefix, plus one illegal prefix each."""

    vocab = table.metadata.vocab_size
    begin, end = table.root_offsets[root], table.root_offsets[root + 1]
    step1: list[tuple[int, int, int]] = []
    step2: list[tuple[int, int, int]] = []
    for raw_a in table.first_token_ids[begin:end]:
        a = int(raw_a)
        step1.append((a, 0, 0))
        row = trie_row(root, vocab, a)
        for raw_b in table.prefix1_values[
            table.prefix1_offsets[row] : table.prefix1_offsets[row + 1]
        ]:
            step2.append((a, int(raw_b), 0))
    step1.append((vocab - 1, 0, 0))
    step2.append((vocab - 1, vocab - 1, 0))
    return step1, step2


def _legal_step2(
    table: ConstraintTable, root: int, prefix: tuple[int, int, int]
) -> tuple[int, ...]:
    vocab = table.metadata.vocab_size
    key = trie_pair_key(root, vocab, prefix[0], prefix[1])
    position = int(np.searchsorted(table.prefix1_pair_keys, key))
    if position >= table.prefix1_pair_keys.size or int(table.prefix1_pair_keys[position]) != key:
        return ()
    begin = int(table.prefix2_value_offsets[position])
    end = int(table.prefix2_value_offsets[position + 1])
    return tuple(int(value) for value in table.prefix2_values[begin:end])


@pytest.mark.parametrize("catalog_count", [1, 2])  # type: ignore[misc]
def test_trie_layout_matches_csr_layout(catalog_count: int) -> None:
    table = _table(catalog_count)
    csr = Csr3Layout.from_table(table)
    trie = TrieLayout.from_table(table)

    assert trie.meta.depth == csr.meta.depth == 3
    assert trie.meta.trie_count == csr.meta.trie_count
    assert trie.meta.vocab_size == csr.meta.vocab_size

    for root in range(table.metadata.trie_count):
        begin, end = table.root_offsets[root], table.root_offsets[root + 1]
        assert trie.candidates(root, (0, 0, 0), 0) == tuple(
            sorted(int(value) for value in table.first_token_ids[begin:end])
        )
        step1, step2 = _reachable_prefixes(table, root)
        for prefix in step1:
            row = trie_row(root, VOCAB, prefix[0])
            expected = tuple(
                sorted(
                    int(value)
                    for value in table.prefix1_values[
                        table.prefix1_offsets[row] : table.prefix1_offsets[row + 1]
                    ]
                )
            )
            assert trie.candidates(root, prefix, 1) == expected
        for prefix in step2:
            assert trie.candidates(root, prefix, 2) == _legal_step2(table, root, prefix)


@pytest.mark.parametrize("catalog_count", [1, 2])  # type: ignore[misc]
@pytest.mark.parametrize("step", [0, 1, 2])  # type: ignore[misc]
def test_candidate_counts_match(catalog_count: int, step: int) -> None:
    table = _table(catalog_count)
    csr = Csr3Layout.from_table(table)
    trie = TrieLayout.from_table(table)

    prefixes: list[tuple[int, int, int]] = []
    roots: list[int] = []
    for root in range(table.metadata.trie_count):
        step1, step2 = _reachable_prefixes(table, root)
        chosen: Any = [(0, 0, 0)] if step == 0 else step1 if step == 1 else step2
        for prefix in chosen:
            prefixes.append(prefix)
            roots.append(root)

    rows = np.asarray(prefixes, dtype=np.int64).reshape(-1, 3)
    root_array = np.asarray(roots, dtype=np.int64) if catalog_count > 1 else None
    assert np.array_equal(
        csr.candidate_counts(rows, step, root_array),
        trie.candidate_counts(rows, step, root_array),
    )


def test_csr3_table_set_rebases_one_root() -> None:
    table = _table(2)
    for root in range(2):
        tables = csr3_table_set(table, root)
        assert tuple(tables) == CONSTRAINT_TABLE_TENSOR_NAMES
        assert int(tables["prefix1_offsets"][0]) == 0
        assert int(tables["prefix2_value_offsets"][0]) == 0
        if tables["prefix1_pair_keys"].size:
            assert int(tables["prefix1_pair_keys"][0]) >= 0
        begin, end = table.root_offsets[root], table.root_offsets[root + 1]
        assert np.array_equal(tables["first_token_ids"], table.first_token_ids[begin:end])
    assert table.metadata.format == MULTI_TRIE_CONSTRAINT_TABLE_FORMAT
