"""Fixed-baseline propagation for interactive graph activity seeds."""

from __future__ import annotations

import numpy as np
import pandas as pd


def propagate_activity_seed(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    seed_node: str,
    seed_activity: float,
    *,
    intra_steps: int = 2,
    inter_steps: int = 1,
    baseline: float = 0.5,
    propagation_strength: float = 0.8,
) -> pd.Series:
    """Propagate deviation from a neutral baseline while keeping the seed fixed."""
    required_nodes = {"node_id"}
    required_edges = {"source", "target", "layer", "sign"}
    if not required_nodes.issubset(nodes.columns):
        raise ValueError(f"nodes is missing columns: {sorted(required_nodes - set(nodes.columns))}")
    if not required_edges.issubset(edges.columns):
        raise ValueError(f"edges is missing columns: {sorted(required_edges - set(edges.columns))}")
    if seed_node not in set(nodes["node_id"]):
        raise ValueError(f"Seed node {seed_node!r} is not present in the graph.")
    if not 0.0 <= seed_activity <= 1.0:
        raise ValueError("seed_activity must be between 0 and 1.")
    if intra_steps < 0 or inter_steps < 0:
        raise ValueError("Propagation step counts cannot be negative.")
    if not 0.0 <= propagation_strength <= 1.0:
        raise ValueError("propagation_strength must be between 0 and 1.")

    node_ids = nodes["node_id"].astype(str).tolist()
    known_nodes = set(node_ids)
    unknown_nodes = (
        set(edges["source"].astype(str))
        | set(edges["target"].astype(str))
    ) - known_nodes
    if unknown_nodes:
        raise ValueError(f"Edges refer to unknown graph nodes: {sorted(unknown_nodes)}")

    state = {node_id: baseline for node_id in node_ids}
    state[seed_node] = float(seed_activity)

    for layer, steps in (("1", intra_steps), ("2", inter_steps)):
        neighbors: dict[str, list[tuple[str, float]]] = {}
        layer_edges = edges[edges["layer"].astype(str).eq(layer)]
        for edge in layer_edges.itertuples(index=False):
            sign = -1.0 if str(edge.sign) == "-" else 1.0
            source = str(edge.source)
            target = str(edge.target)
            neighbors.setdefault(source, []).append((target, sign))
            neighbors.setdefault(target, []).append((source, sign))

        for _ in range(steps):
            updated = state.copy()
            for node_id, linked_nodes in neighbors.items():
                if node_id == seed_node:
                    continue
                message = np.mean([
                    sign * (state[neighbor] - baseline)
                    for neighbor, sign in linked_nodes
                    if neighbor in state
                ])
                updated[node_id] = float(np.clip(
                    baseline + propagation_strength * message,
                    0.0,
                    1.0,
                ))
            state = updated
            state[seed_node] = float(seed_activity)

    return pd.Series(state, name="activity")
