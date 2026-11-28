# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-neutral constraint layouts.

A layout answers three questions about a compiled catalog and nothing else:
which tokens may extend a prefix, how many candidates that yields, and which
operator tables represent one root. Backends consume the protocol; new
layouts add a module here instead of editing the loader or the workers.
"""

from vllm_gr.constraints.layout.csr3 import Csr3Layout, csr3_table_set
from vllm_gr.constraints.layout.protocol import ConstraintLayout, LayoutMeta
from vllm_gr.constraints.layout.trie import TrieLayout

__all__ = [
    "ConstraintLayout",
    "Csr3Layout",
    "LayoutMeta",
    "TrieLayout",
    "csr3_table_set",
]
