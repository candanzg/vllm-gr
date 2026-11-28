# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the VLLM-GR project

"""A node/edge trie skeleton implementing the layout contract.

This is deliberately not an operator: it builds a nested path representation
from the same compiled catalog and answers candidate queries. Its purpose is to
prove that a second layout can be added without touching backends, the loader
or the request protocol, and to serve as the parity oracle for the CSR layout.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vllm_gr.constraints.layout.protocol import LayoutMeta
from vllm_gr.constraints.table import (
    ConstraintTable,
    trie_row,
    validate_constraint_table,
)


@dataclass(frozen=True, slots=True)
class TrieLayout:
    """Per-root nested paths: ``root -> a -> b -> (c, ...)``."""

    paths: tuple[dict[int, dict[int, tuple[int, ...]]], ...]
    meta: LayoutMeta

    @classmethod
    def from_table(cls, table: ConstraintTable) -> TrieLayout:
        validate_constraint_table(table)
        vocab = table.metadata.vocab_size
        keys = table.prefix1_pair_keys
        paths: list[dict[int, dict[int, tuple[int, ...]]]] = []
        for trie_id in range(table.metadata.trie_count):
            root: dict[int, dict[int, tuple[int, ...]]] = {}
            begin, end = table.root_offsets[trie_id], table.root_offsets[trie_id + 1]
            for raw_a in table.first_token_ids[begin:end]:
                row = trie_row(trie_id, vocab, int(raw_a))
                b_begin, b_end = table.prefix1_offsets[row], table.prefix1_offsets[row + 1]
                children: dict[int, tuple[int, ...]] = {}
                for raw_b in table.prefix1_values[b_begin:b_end]:
                    key = row * vocab + int(raw_b)
                    position = int(np.searchsorted(keys, key))
                    if position < keys.size and int(keys[position]) == key:
                        c_begin = int(table.prefix2_value_offsets[position])
                        c_end = int(table.prefix2_value_offsets[position + 1])
                        children[int(raw_b)] = tuple(
                            int(value) for value in table.prefix2_values[c_begin:c_end]
                        )
                    else:
                        children[int(raw_b)] = ()
                root[int(raw_a)] = children
            paths.append(root)
        metadata = table.metadata
        return cls(
            paths=tuple(paths),
            meta=LayoutMeta(
                format=f"{metadata.format}+trie",
                depth=3,
                trie_count=metadata.trie_count,
                vocab_size=metadata.vocab_size,
                max_prefix1_degree=metadata.max_prefix1_degree,
                max_prefix2_degree=metadata.max_prefix2_degree,
            ),
        )

    def validate(self) -> None:
        if len(self.paths) != self.meta.trie_count:
            raise ValueError("trie layout must contain one path map per root")
        for root in self.paths:
            if not root:
                raise ValueError("trie layout roots must be non-empty")

    def root_key(self, trie_id: int) -> int:
        if not 0 <= trie_id < self.meta.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        return trie_id

    def table_set(self, trie_id: int = 0) -> Mapping[str, np.ndarray]:
        raise NotImplementedError("the trie layout has no operator table ABI yet")

    def candidates(self, trie_id: int, prefix: tuple[int, ...], step: int) -> tuple[int, ...]:
        """Legal continuation set for one prefix, without a batch wrapper."""

        if not 0 <= trie_id < self.meta.trie_count:
            raise ValueError("trie_id is outside the constraint table")
        root = self.paths[trie_id]
        if step == 0:
            return tuple(sorted(root))
        children = root.get(int(prefix[0]))
        if children is None:
            return ()
        if step == 1:
            return tuple(sorted(children))
        return children.get(int(prefix[1]), ())

    def candidate_counts(
        self,
        prefixes: np.ndarray,
        step: int,
        roots: np.ndarray | None = None,
    ) -> np.ndarray:
        if step not in (0, 1, 2):
            raise ValueError(f"step must be 0, 1, or 2, got {step!r}")
        rows = np.asarray(prefixes, dtype=np.int64).reshape(-1, np.shape(prefixes)[-1])
        count = rows.shape[0]
        if roots is None:
            if self.meta.trie_count > 1:
                raise ValueError("multi-trie candidate counts require roots")
            trie_ids = np.zeros(count, dtype=np.int64)
        else:
            trie_ids = np.asarray(roots, dtype=np.int64).reshape(-1)
            if trie_ids.size != count:
                raise ValueError("roots must contain one Trie ID per row")
        return np.asarray(
            [
                len(self.candidates(int(trie_ids[row]), tuple(rows[row].tolist()), step))
                for row in range(count)
            ],
            dtype=np.int64,
        )
