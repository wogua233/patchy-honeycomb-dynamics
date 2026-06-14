from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lattice import HoneycombLattice
from .loops import _directed_step_shift, active_22_edges


@dataclass(frozen=True)
class ChainTopologyResult:
    degree: np.ndarray
    cycle_lengths: np.ndarray
    cycle_winding: np.ndarray
    cycle_alpha_sequences: list[np.ndarray]
    cycle_type_sequences: list[str]
    n_nonparallel_22: int
    n_antiparallel_22: int
    fraction_nonparallel_22: float
    fraction_antiparallel_22: float
    nonparallel_gap_histogram: np.ndarray
    mean_nonparallel_gap: float
    var_nonparallel_gap: float
    fraction_gap2: float
    fraction_gap4: float


def _active_adjacency(lattice: HoneycombLattice, active: np.ndarray):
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
    return adjacency, degree


def _cycle_edge_sequences(lattice: HoneycombLattice, active: np.ndarray):
    adjacency, degree = _active_adjacency(lattice, active)
    visited_v = np.zeros(lattice.R0.shape[0], dtype=bool)
    cycles: list[list[int]] = []
    windings: list[np.ndarray] = []
    for start in range(lattice.R0.shape[0]):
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
        prev = -1
        cur = comp[0]
        edges: list[int] = []
        used_edges = set()
        winding = np.array([0, 0], dtype=np.int64)
        while True:
            options = [(nb, b) for nb, b in adjacency[cur] if nb != prev]
            if not options:
                break
            nb, b = options[0]
            edge_key = tuple(sorted((cur, nb)))
            if edge_key in used_edges:
                break
            used_edges.add(edge_key)
            edges.append(b)
            winding += _directed_step_shift(lattice, cur, nb, b)
            if nb == comp[0]:
                break
            prev, cur = cur, nb
        if len(used_edges) == len(comp_set):
            cycles.append(edges)
            windings.append(winding)
    wind = np.asarray(windings, dtype=np.int64).reshape((-1, 2)) if windings else np.zeros((0, 2), dtype=np.int64)
    return degree, cycles, wind


def analyze_22_chain_topology(
    lattice: HoneycombLattice,
    W11: np.ndarray,
    W22: np.ndarray,
    W12: np.ndarray,
    threshold_W22: float = 0.8,
    require_channel_dominance: bool = True,
) -> ChainTopologyResult:
    active = active_22_edges(W11, W22, W12, threshold_W22, require_channel_dominance)
    degree, cycles, windings = _cycle_edge_sequences(lattice, active)
    alpha_sequences = []
    type_sequences = []
    n_non = 0
    n_anti = 0
    gaps: list[int] = []
    for edges in cycles:
        alpha = lattice.bond_kind[np.asarray(edges, dtype=np.int64)].astype(np.int64)
        alpha_sequences.append(alpha)
        if alpha.size == 0:
            type_sequences.append("")
            continue
        non = np.zeros(alpha.size, dtype=bool)
        for k in range(alpha.size):
            non[k] = alpha[(k - 1) % alpha.size] != alpha[(k + 1) % alpha.size]
        n_non += int(np.count_nonzero(non))
        n_anti += int(alpha.size - np.count_nonzero(non))
        type_sequences.append("".join("N" if x else "A" for x in non))
        idx = np.flatnonzero(non)
        if idx.size:
            for a, b in zip(idx, np.roll(idx, -1)):
                gaps.append(int((b - a) % alpha.size) or int(alpha.size))
    total = n_non + n_anti
    gaps_arr = np.asarray(gaps, dtype=np.int64)
    hist = np.bincount(gaps_arr) if gaps_arr.size else np.zeros(0, dtype=np.int64)
    return ChainTopologyResult(
        degree=degree,
        cycle_lengths=np.asarray([len(c) for c in cycles], dtype=np.int64),
        cycle_winding=windings,
        cycle_alpha_sequences=alpha_sequences,
        cycle_type_sequences=type_sequences,
        n_nonparallel_22=n_non,
        n_antiparallel_22=n_anti,
        fraction_nonparallel_22=n_non / total if total else 0.0,
        fraction_antiparallel_22=n_anti / total if total else 0.0,
        nonparallel_gap_histogram=hist,
        mean_nonparallel_gap=float(np.mean(gaps_arr)) if gaps_arr.size else 0.0,
        var_nonparallel_gap=float(np.var(gaps_arr)) if gaps_arr.size else 0.0,
        fraction_gap2=float(np.mean(gaps_arr == 2)) if gaps_arr.size else 0.0,
        fraction_gap4=float(np.mean(gaps_arr == 4)) if gaps_arr.size else 0.0,
    )
