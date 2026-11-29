# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU reference for the DFlash2 best-first tree builder.

Input layout (assumed from the DFlash2 candidate selector's docs; check
against the real tensors before wiring this to the proposer):

  candidate_ids: [steps, top_k]
      Token id of candidate j at draft position s.
  edge_logprobs: [steps, top_k, top_k]
      edge_logprobs[s, i, j] is log P(candidate j at position s | candidate i
      at position s - 1), normalized over j. For s == 0 the predecessor is the
      anchor token, so only edge_logprobs[0, 0, :] is read.

Output follows the row convention in the GDN oracle: topological row order,
row 0 is the anchor with parent -1, every other row's parent index is smaller
than its own. The anchor's token id is not known to the builder, so
`token_ids[0]` is set to `anchor_token_id` (default -1).
"""

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DraftTree:
    token_ids: np.ndarray  # [n] int64, row 0 is the anchor
    parents: np.ndarray  # [n] int64, parents[0] == -1
    depths: np.ndarray  # [n] int64, depths[0] == 0
    cand_index: np.ndarray  # [n] int64, candidate slot at its position, -1 anchor
    path_logprob: np.ndarray  # [n] float64, cumulative score, 0.0 for the anchor

    def __len__(self) -> int:
        return len(self.parents)


def build_tree(
    candidate_ids: np.ndarray,
    edge_logprobs: np.ndarray,
    num_nodes: int = 16,
    anchor_token_id: int = -1,
) -> DraftTree:
    """Best-first tree with at most `num_nodes` rows including the anchor.

    A node is expanded only after it has been accepted into the tree, so the
    result is ancestor-closed by construction. Nodes are accepted in order of
    cumulative log-probability. Ties break on shallower depth, then lower
    candidate slot, then lower parent row, so the output is deterministic.
    """
    candidate_ids = np.asarray(candidate_ids)
    edge_logprobs = np.asarray(edge_logprobs, dtype=np.float64)
    if num_nodes < 1:
        raise ValueError("num_nodes must include the anchor")
    steps, top_k = candidate_ids.shape
    if edge_logprobs.shape != (steps, top_k, top_k):
        raise ValueError(
            f"edge_logprobs must be {(steps, top_k, top_k)}, "
            f"got {edge_logprobs.shape}"
        )

    token_ids = [anchor_token_id]
    parents = [-1]
    depths = [0]
    cand_index = [-1]
    path_lp = [0.0]

    # heap entries: (-score, depth, cand, parent_row)
    heap: list[tuple[float, int, int, int]] = []

    def push_children(row: int) -> None:
        depth = depths[row]
        if depth >= steps:
            return
        pred = 0 if row == 0 else cand_index[row]
        for j in range(top_k):
            score = path_lp[row] + float(edge_logprobs[depth, pred, j])
            heapq.heappush(heap, (-score, depth + 1, j, row))

    push_children(0)
    while heap and len(parents) < num_nodes:
        neg_score, depth, j, parent = heapq.heappop(heap)
        row = len(parents)
        token_ids.append(int(candidate_ids[depth - 1, j]))
        parents.append(parent)
        depths.append(depth)
        cand_index.append(j)
        path_lp.append(-neg_score)
        push_children(row)

    return DraftTree(
        token_ids=np.asarray(token_ids, dtype=np.int64),
        parents=np.asarray(parents, dtype=np.int64),
        depths=np.asarray(depths, dtype=np.int64),
        cand_index=np.asarray(cand_index, dtype=np.int64),
        path_logprob=np.asarray(path_lp, dtype=np.float64),
    )


def edge_logits_to_logprobs(edge_logits: np.ndarray) -> np.ndarray:
    """Log-softmax over the last axis, in float64.

    The DFlash2 selector returns raw logits shaped
    [steps, prev_slot, cur_slot]; each predecessor row is normalized
    separately. Doing this in float64 keeps cumulative sums stable, so exact
    ties only come from genuinely equal scores.
    """
    x = np.asarray(edge_logits, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def build_tree_from_logits(
    candidate_ids: np.ndarray,
    edge_logits: np.ndarray,
    num_nodes: int = 16,
    anchor_token_id: int = -1,
) -> DraftTree:
    """build_tree() on raw selector logits (log-softmax applied here).

    Exact-tie rule (agreed with the fixture author): ascending
    (depth, child_slot, parent_row).
    """
    return build_tree(
        candidate_ids,
        edge_logits_to_logprobs(edge_logits),
        num_nodes=num_nodes,
        anchor_token_id=anchor_token_id,
    )


def chain_tree(
    candidate_ids: np.ndarray,
    edge_logprobs: np.ndarray,
    num_nodes: int = 16,
    anchor_token_id: int = -1,
) -> DraftTree:
    """The current DFlash2 behaviour: follow the top-1 candidate per position.

    Useful as the equivalence baseline: a tree with num_nodes == steps + 1 and
    top_k == 1 must match this.
    """
    candidate_ids = np.asarray(candidate_ids)
    edge_logprobs = np.asarray(edge_logprobs, dtype=np.float64)
    steps = candidate_ids.shape[0]
    n = min(num_nodes, steps + 1)
    token_ids, parents, depths, cand, lp = [anchor_token_id], [-1], [0], [-1], [0.0]
    pred = 0
    for s in range(n - 1):
        j = int(np.argmax(edge_logprobs[s, pred]))
        token_ids.append(int(candidate_ids[s, j]))
        parents.append(s)
        depths.append(s + 1)
        cand.append(j)
        lp.append(lp[-1] + float(edge_logprobs[s, pred, j]))
        pred = j
    return DraftTree(
        np.asarray(token_ids, dtype=np.int64),
        np.asarray(parents, dtype=np.int64),
        np.asarray(depths, dtype=np.int64),
        np.asarray(cand, dtype=np.int64),
        np.asarray(lp, dtype=np.float64),
    )
