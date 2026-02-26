from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

import networkx as nx
import osmnx as ox
import torch


@dataclass(frozen=True)
class GraphData:
    graph: nx.MultiDiGraph
    num_nodes: int
    num_edges: int
    edge_index: torch.LongTensor
    edge_length: torch.FloatTensor
    edge_speed: torch.FloatTensor
    edge_capacity: torch.FloatTensor
    edge_free_time: torch.FloatTensor
    edge_to_idx: Dict[Tuple[int, int, int], int]
    idx_to_edge: List[Tuple[int, int, int]]
    node_to_idx: Dict[int, int]
    idx_to_node: List[int]
    node_to_out_edges: List[List[int]]
    edge_to_target_node: torch.LongTensor
    edge_to_source_node: torch.LongTensor
    max_out_degree: int
    boundary_mask: torch.BoolTensor
    free_flow_next_hop: torch.LongTensor
    free_flow_dist: torch.FloatTensor


def _default_speed_kph(highway: Any, default_speed: float) -> float:
    speed_lookup = {
        "motorway": 60.0,
        "trunk": 55.0,
        "primary": 45.0,
        "secondary": 35.0,
        "tertiary": 30.0,
        "residential": 25.0,
        "service": 20.0,
    }
    if highway is None:
        return default_speed
    if isinstance(highway, list):
        highway = highway[0] if highway else None
    if highway is None:
        return default_speed
    return speed_lookup.get(str(highway), default_speed)


def _parse_speed_kph(val: Any, fallback: float) -> float:
    if val is None:
        return fallback
    if isinstance(val, (int, float)):
        return max(float(val), 1.0)
    s = str(val).strip().lower().replace("mph", "")
    s = s.split(";")[0].split("|")[0]
    try:
        return max(float(s), 1.0)
    except ValueError:
        return fallback


def _all_pairs_shortest_with_next_hop(g: nx.MultiDiGraph, node_to_idx: Dict[int, int], edge_to_idx: Dict[Tuple[int, int, int], int]) -> tuple[torch.Tensor, torch.Tensor]:
    n = len(node_to_idx)
    inf = torch.tensor(float("inf"), dtype=torch.float32)
    dist = torch.full((n, n), inf, dtype=torch.float32)
    next_hop = torch.full((n, n), -1, dtype=torch.long)

    for src_raw in g.nodes():
        s = node_to_idx[src_raw]
        dist[s, s] = 0.0
        lengths, paths = nx.single_source_dijkstra(g, source=src_raw, weight="free_time")
        for dst_raw, dval in lengths.items():
            t = node_to_idx[dst_raw]
            dist[s, t] = float(dval)
            if s == t:
                continue
            path_nodes = paths[dst_raw]
            if len(path_nodes) < 2:
                continue
            u = path_nodes[0]
            v = path_nodes[1]
            best_key = None
            best_w = float("inf")
            for k, data in g[u][v].items():
                w = float(data.get("free_time", 1e12))
                if w < best_w:
                    best_w = w
                    best_key = k
            if best_key is not None:
                next_hop[s, t] = edge_to_idx[(u, v, best_key)]

    return next_hop, dist


def load_manhattan_graph(graphml_path: str, config: dict) -> GraphData:
    """Load Manhattan graph with deterministic edge ordering.

    Returns graph tensors where E is edge count and V is node count.
    """
    g = ox.load_graphml(graphml_path)
    g = ox.project_graph(g)
    g = nx.MultiDiGraph(g)

    node_list = list(g.nodes())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    idx_to_node = node_list

    edge_list = list(g.edges(keys=True))
    edge_to_idx = {edge: i for i, edge in enumerate(edge_list)}

    e = len(edge_list)
    src_idx = torch.empty(e, dtype=torch.long)
    dst_idx = torch.empty(e, dtype=torch.long)
    edge_length = torch.empty(e, dtype=torch.float32)
    edge_speed = torch.empty(e, dtype=torch.float32)
    edge_capacity = torch.empty(e, dtype=torch.float32)
    edge_free_time = torch.empty(e, dtype=torch.float32)

    default_speed = float(config.get("default_speed_kph", 30.0))
    default_capacity = float(config.get("default_capacity", 20.0))
    cap_per_meter = float(config.get("capacity_per_meter", 0.03))

    node_to_out_edges: List[List[int]] = [[] for _ in range(len(node_list))]

    for i, (u, v, k) in enumerate(edge_list):
        data = g[u][v][k]
        uidx = node_to_idx[u]
        vidx = node_to_idx[v]
        src_idx[i] = uidx
        dst_idx[i] = vidx

        length = float(data.get("length", 50.0))
        length = max(length, 1.0)
        fallback_speed = _default_speed_kph(data.get("highway"), default_speed)
        speed_kph = _parse_speed_kph(data.get("speed_kph"), fallback_speed)

        capacity = float(data.get("capacity", default_capacity + cap_per_meter * length))
        capacity = max(capacity, 1.0)

        free_time = length / (speed_kph * 1000.0 / 3600.0)

        edge_length[i] = length
        edge_speed[i] = speed_kph
        edge_capacity[i] = capacity
        edge_free_time[i] = free_time

        node_to_out_edges[uidx].append(i)
        g[u][v][k]["free_time"] = free_time

    max_out_degree = max((len(x) for x in node_to_out_edges), default=1)

    degree_threshold = int(config.get("boundary_degree_threshold", 2))
    boundary_mask = torch.zeros(len(node_list), dtype=torch.bool)
    for n_raw, n_idx in node_to_idx.items():
        if g.degree(n_raw) <= degree_threshold:
            boundary_mask[n_idx] = True

    next_hop, dist = _all_pairs_shortest_with_next_hop(g, node_to_idx=node_to_idx, edge_to_idx=edge_to_idx)

    return GraphData(
        graph=g,
        num_nodes=len(node_list),
        num_edges=e,
        edge_index=torch.stack([src_idx, dst_idx], dim=0),
        edge_length=edge_length,
        edge_speed=edge_speed,
        edge_capacity=edge_capacity,
        edge_free_time=edge_free_time,
        edge_to_idx=edge_to_idx,
        idx_to_edge=edge_list,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        node_to_out_edges=node_to_out_edges,
        edge_to_target_node=dst_idx,
        edge_to_source_node=src_idx,
        max_out_degree=max_out_degree,
        boundary_mask=boundary_mask,
        free_flow_next_hop=next_hop,
        free_flow_dist=dist,
    )
