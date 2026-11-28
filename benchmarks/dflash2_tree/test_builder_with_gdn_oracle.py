# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feed trees from build_tree() through the GDN oracle.

Checks that the builder's row convention is accepted by verify_tree/commit_path
and that every row matches independent single-path scoring.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gdn_oracle import GDNState, commit_path, gdn_step, verify_tree  # noqa: E402
from test_tree_builder import random_lattice  # noqa: E402
from tree_builder import build_tree  # noqa: E402

K, V, WIDTH = 4, 6, 4
CHANNELS = 2 * K + V
DT = torch.float64


def make_inputs(n, seed):
    g = torch.Generator().manual_seed(seed)
    prefix = GDNState(
        torch.randn(CHANNELS, WIDTH - 1, dtype=DT, generator=g),
        torch.randn(V, K, dtype=DT, generator=g),
    )
    conv_weight = torch.randn(CHANNELS, WIDTH, dtype=DT, generator=g)
    projected = torch.randn(n, CHANNELS, dtype=DT, generator=g)
    log_decay = -torch.rand(n, dtype=DT, generator=g)
    beta = torch.rand(n, dtype=DT, generator=g)
    return prefix, conv_weight, projected, log_decay, beta


def path_to(parents, row):
    path = []
    while row != -1:
        path.append(row)
        row = parents[row]
    return path[::-1]  # root-to-leaf, starts with the anchor (row 0)


@pytest.mark.parametrize("seed", range(5))
def test_builder_tree_matches_single_path(seed):
    rng = np.random.default_rng(seed)
    ids, logp = random_lattice(rng, steps=15, top_k=4)
    tree = build_tree(ids, logp, num_nodes=16)
    parents = tree.parents.tolist()
    prefix, w, x, g, beta = make_inputs(len(tree), seed)

    outputs, states = verify_tree(parents, prefix, x, w, g, beta)

    for row in range(len(tree)):
        state = prefix
        for r in path_to(parents, row):
            out, state = gdn_step(state, x[r], w, g[r], beta[r])
        torch.testing.assert_close(outputs[row], out)
        torch.testing.assert_close(states[row].recurrent, state.recurrent)
        torch.testing.assert_close(states[row].conv_history, state.conv_history)


def test_commit_full_and_truncated_path():
    rng = np.random.default_rng(3)
    ids, logp = random_lattice(rng, steps=15, top_k=4)
    tree = build_tree(ids, logp, num_nodes=16)
    parents = tree.parents.tolist()
    prefix, w, x, g, beta = make_inputs(len(tree), 3)
    _, states = verify_tree(parents, prefix, x, w, g, beta)

    leaf = int(np.argmax(tree.depths))
    rows = path_to(parents, leaf)
    assert rows[0] == 0 and len(rows) >= 2
    for accepted in (rows, rows[:-1], rows[:1]):  # full, trimmed, anchor only
        committed = commit_path(parents, states, accepted)
        torch.testing.assert_close(
            committed.recurrent, states[accepted[-1]].recurrent
        )
