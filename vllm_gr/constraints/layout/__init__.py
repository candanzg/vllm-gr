# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Device-neutral constraint layouts.

A layout answers three questions about a compiled catalog and nothing else:
which tokens may extend a prefix, how many candidates that yields, and which
operator tables represent one root. Backends consume the protocol; new
layouts add a module here instead of editing the loader or the workers.

A trie layout is not shipped yet: it needs sparse-matrix operators that are
not available. ``tests/constraints/test_layout_parity.py`` keeps a test-local
reference layout to prove the protocol admits a second representation without
touching backends, the loader or the request protocol.
"""

from vllm_gr.constraints.layout.csr3 import Csr3Layout, csr3_table_set
from vllm_gr.constraints.layout.protocol import ConstraintLayout, LayoutMeta

__all__ = [
    "ConstraintLayout",
    "Csr3Layout",
    "LayoutMeta",
    "csr3_table_set",
]
