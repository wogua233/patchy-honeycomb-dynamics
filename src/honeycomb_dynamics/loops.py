from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import HoneycombLattice


@dataclass(frozen=True)
class LoopAnalysisResult:
    degree: np.ndarray
    degree_histogram: np.ndarray
    cycle_lengths: np.ndarray
    cycle_winding: np.ndarray
    cycle_contractible: np.ndarray
    n_cycles: int
    n_contractible_cycles: int
    n_winding_cycles: int
    n_length6_cycles: int
    fraction_length6_cycles: float
    f6: float
    mean_cycle_length: float
    max_cycle_length: int
    fraction_vertices_in_cycles: float


def active_22_edges(W11, W22, W12, threshold_W22=0.8, require_channel_dominance=True):
    active = W22 >= threshold_W22
    if require_channel_dominance:
        active &= W22 > W11
        active &= W22 > W12
    return active


def _directed_step_shift(lattice: HoneycombLattice, u: int, v: int, b: int):
    if int(lattice.bond_i[b]) == u and int(lattice.bond_j[b]) == v:
        return lattice.bond_cell_shift[b]
    if int(lattice.bond_j[b]) == u and int(lattice.bond_i[b]) == v:
        return -lattice.bond_cell_shift[b]
    raise ValueError("bond does not connect directed vertices")


def analyze_22_loops(
    lattice: HoneycombLattice,
    W11: np.ndarray,
    W22: np.ndarray,
    W12: np.ndarray,
    threshold_W22: float = 0.8,
    require_channel_dominance: bool = True,
) -> LoopAnalysisResult:
    active = active_22_edges(W11, W22, W12, threshold_W22, require_channel_dominance)
    n = lattice.R0.shape[0]
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    degree = np.zeros(n, dtype=np.int64)
    for b, ok in enumerate(active):
        if not ok:
            continue
        i = int(lattice.bond_i[b])
        j = int(lattice.bond_j[b])
        adjacency[i].append((j, b))
        adjacency[j].append((i, b))
        degree[i] += 1
        degree[j] += 1

    visited_v = np.zeros(n, dtype=bool)
    cycle_lengths = []
    cycle_winding = []
    cycle_contractible = []
    vertices_in_cycles: set[int] = set()
    vertices_in_length6: set[int] = set()
    for start in range(n):
        if visited_v[start] or degree[start] == 0:
            continue
        stack = [start]
        comp = []
        visited_v[start] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for nb, _ in adjacency[v]:
                if not visited_v[nb]:
                    visited_v[nb] = True
                    stack.append(nb)
        if not all(degree[v] == 2 for v in comp):
            continue
        comp_set = set(comp)
        path = [comp[0]]
        prev = -1
        cur = comp[0]
        winding = np.array([0, 0], dtype=np.int64)
        used_edges = set()
        while True:
            options = [(nb, b) for nb, b in adjacency[cur] if nb != prev]
            if not options:
                break
            nb, b = options[0]
            edge_key = tuple(sorted((cur, nb)))
            if edge_key in used_edges:
                break
            used_edges.add(edge_key)
            winding += _directed_step_shift(lattice, cur, nb, b)
            if nb == path[0]:
                break
            path.append(nb)
            prev, cur = cur, nb
        if len(used_edges) == len(comp_set):
            length = len(used_edges)
            cycle_lengths.append(length)
            cycle_winding.append(winding.copy())
            contractible = bool(winding[0] == 0 and winding[1] == 0)
            cycle_contractible.append(contractible)
            vertices_in_cycles.update(comp_set)
            if contractible and length == 6:
                vertices_in_length6.update(comp_set)

    degree_hist = np.bincount(np.minimum(degree, 3), minlength=4)
    lengths = np.asarray(cycle_lengths, dtype=np.int64)
    wind = np.asarray(cycle_winding, dtype=np.int64).reshape((-1, 2)) if cycle_winding else np.zeros((0, 2), dtype=np.int64)
    contract = np.asarray(cycle_contractible, dtype=bool)
    n_cycles = len(lengths)
    n_len6 = int(np.count_nonzero((lengths == 6) & contract)) if n_cycles else 0
    return LoopAnalysisResult(
        degree=degree,
        degree_histogram=degree_hist,
        cycle_lengths=lengths,
        cycle_winding=wind,
        cycle_contractible=contract,
        n_cycles=n_cycles,
        n_contractible_cycles=int(np.count_nonzero(contract)),
        n_winding_cycles=int(np.count_nonzero(~contract)),
        n_length6_cycles=n_len6,
        fraction_length6_cycles=n_len6 / n_cycles if n_cycles else 0.0,
        f6=len(vertices_in_length6) / n,
        mean_cycle_length=float(np.mean(lengths)) if n_cycles else 0.0,
        max_cycle_length=int(np.max(lengths)) if n_cycles else 0,
        fraction_vertices_in_cycles=len(vertices_in_cycles) / n,
    )
