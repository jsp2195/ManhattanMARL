from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import networkx as nx
import osmnx as ox
import torch


@dataclass(frozen=True)
class GraphData:
    graph: nx.MultiDiGraph
    num_nodes: int
    num_edges: int
    edge_index: torch.LongTensor  # [2, E]
    edge_length: torch.FloatTensor  # [E]
    edge_speed_mps: torch.FloatTensor  # [E]
    edge_capacity: torch.FloatTensor  # [E]
    edge_free_time: torch.FloatTensor  # [E]
    edge_to_idx: Dict[Tuple[int, int, int], int]
    idx_to_edge: List[Tuple[int, int, int]]
    node_to_idx: Dict[int, int]
    idx_to_node: List[int]
    node_to_out_edges: List[List[int]]
    out_edges_padded: torch.LongTensor  # [V, max_out_degree], -1 padded
    out_edges_mask: torch.BoolTensor  # [V, max_out_degree]
    edge_to_target_node: torch.LongTensor  # [E]
    edge_to_source_node: torch.LongTensor  # [E]
    max_out_degree: int
    boundary_mask: torch.BoolTensor  # [V]


def _parse_speed_to_mps(speed_val: Any, default_mps: float = 13.4) -> float:
    if speed_val is None:
        return default_mps
    if isinstance(speed_val, (int, float)):
        v = float(speed_val)
        if v <= 0:
            return default_mps
        return v / 3.6 if v > 40 else v
    text = str(speed_val).strip().lower().replace("mph", "").replace("km/h", "")
    text = text.split(";")[0].split("|")[0]
    try:
        v = float(text)
        if v <= 0:
            return default_mps
        return v / 3.6 if v > 40 else v
    except ValueError:
        return default_mps


def load_manhattan_graph(graphml_path: str, config: dict) -> GraphData:
    g = ox.load_graphml(graphml_path)
    g = ox.project_graph(g)
    g = nx.MultiDiGraph(g)

    node_list = list(g.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}

    edge_list = list(g.edges(keys=True))
    edge_to_idx = {edge: i for i, edge in enumerate(edge_list)}

    e = len(edge_list)
    v = len(node_list)

    src = torch.empty(e, dtype=torch.long)
    dst = torch.empty(e, dtype=torch.long)
    edge_length = torch.empty(e, dtype=torch.float32)
    edge_speed_mps = torch.empty(e, dtype=torch.float32)
    edge_capacity = torch.empty(e, dtype=torch.float32)
    edge_free_time = torch.empty(e, dtype=torch.float32)

    default_capacity = float(config.get("default_capacity", 20.0))

    node_to_out_edges: List[List[int]] = [[] for _ in range(v)]

    for i, (u, w, k) in enumerate(edge_list):
        data = g[u][w][k]
        su = node_to_idx[u]
        tw = node_to_idx[w]
        src[i] = su
        dst[i] = tw

        length = max(float(data.get("length", 1.0)), 1.0)
        speed_mps = max(_parse_speed_to_mps(data.get("speed_kph"), 13.4), 0.1)
        capacity = max(float(data.get("capacity", default_capacity)), 1.0)
        free_time = length / speed_mps

        edge_length[i] = length
        edge_speed_mps[i] = speed_mps
        edge_capacity[i] = capacity
        edge_free_time[i] = free_time

        node_to_out_edges[su].append(i)

    max_out_degree = max((len(x) for x in node_to_out_edges), default=1)
    out_edges_padded = torch.full((v, max_out_degree), -1, dtype=torch.long)
    out_edges_mask = torch.zeros((v, max_out_degree), dtype=torch.bool)
    for nidx, out in enumerate(node_to_out_edges):
        if not out:
            continue
        size = min(len(out), max_out_degree)
        out_edges_padded[nidx, :size] = torch.tensor(out[:size], dtype=torch.long)
        out_edges_mask[nidx, :size] = True

    boundary_threshold = int(config.get("boundary_degree_threshold", 2))
    boundary_mask = torch.zeros(v, dtype=torch.bool)
    for n_raw, idx in node_to_idx.items():
        if g.degree(n_raw) <= boundary_threshold:
            boundary_mask[idx] = True

    return GraphData(
        graph=g,
        num_nodes=v,
        num_edges=e,
        edge_index=torch.stack([src, dst], dim=0),
        edge_length=edge_length,
        edge_speed_mps=edge_speed_mps,
        edge_capacity=edge_capacity,
        edge_free_time=edge_free_time,
        edge_to_idx=edge_to_idx,
        idx_to_edge=edge_list,
        node_to_idx=node_to_idx,
        idx_to_node=node_list,
        node_to_out_edges=node_to_out_edges,
        out_edges_padded=out_edges_padded,
        out_edges_mask=out_edges_mask,
        edge_to_target_node=dst,
        edge_to_source_node=src,
        max_out_degree=max_out_degree,
        boundary_mask=boundary_mask,
    )
