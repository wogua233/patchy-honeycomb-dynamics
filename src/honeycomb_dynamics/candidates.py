from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .faces import FaceData, enumerate_faces
from .lattice import HoneycombLattice


@dataclass(frozen=True)
class CandidateState:
    bond_type_target: np.ndarray
    theta: np.ndarray
    candidate_type: str
    candidate_variant: str
    matching_seed: int | None = None
    staggered_columnar_variant: int | None = None
    staggered_columnar_phase: int | None = None
    kinked_columnar_variant: int | None = None
    kinked_columnar_phase: int | None = None


def validate_matching(lattice: HoneycombLattice, bond_type_target: np.ndarray) -> None:
    counts11 = np.zeros(lattice.R0.shape[0], dtype=np.int64)
    counts22 = np.zeros(lattice.R0.shape[0], dtype=np.int64)
    for b, (i, j) in enumerate(zip(lattice.bond_i, lattice.bond_j)):
        if bond_type_target[b] == 1:
            counts11[int(i)] += 1
            counts11[int(j)] += 1
        elif bond_type_target[b] == 2:
            counts22[int(i)] += 1
            counts22[int(j)] += 1
        else:
            raise ValueError("all bonds must be classified for candidate matching")
    if not np.all(counts11 == 1):
        raise ValueError("candidate is not a perfect 1-1 matching")
    if not np.all(counts22 == 2):
        raise ValueError("candidate complement is not degree-2")


def theta_from_matching(lattice: HoneycombLattice, bond_type_target: np.ndarray, noise: float = 0.0, seed: int = 0):
    n = lattice.R0.shape[0]
    theta = np.empty(n, dtype=np.float64)
    found = np.zeros(n, dtype=np.int64)
    for b, (i_raw, j_raw) in enumerate(zip(lattice.bond_i, lattice.bond_j)):
        if bond_type_target[b] != 1:
            continue
        i = int(i_raw)
        j = int(j_raw)
        d = lattice.delta0[b]
        theta[i] = np.arctan2(d[1], d[0])
        theta[j] = np.arctan2(-d[1], -d[0])
        found[i] += 1
        found[j] += 1
    if not np.all(found == 1):
        raise ValueError("theta construction requires exactly one 1-1 bond per particle")
    if noise > 0.0:
        theta += np.random.default_rng(seed).normal(0.0, noise, size=n)
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def columnar_matching(
    lattice: HoneycombLattice,
    direction: int,
    orientation_noise: float = 0.0,
    seed: int = 0,
) -> CandidateState:
    if direction not in {0, 1, 2}:
        raise ValueError("columnar direction must be 0, 1, or 2")
    target = np.where(lattice.bond_kind == direction, 1, 2).astype(np.int8)
    validate_matching(lattice, target)
    theta = theta_from_matching(lattice, target, orientation_noise, seed)
    return CandidateState(target, theta, "columnar", str(direction), None)


def plaquette_matching(
    lattice: HoneycombLattice,
    color: int,
    faces: FaceData | None = None,
    orientation_noise: float = 0.0,
    seed: int = 0,
) -> CandidateState:
    if lattice.nx % 3 != 0 or lattice.ny % 3 != 0:
        raise ValueError("plaquette_crystal requires nx and ny divisible by 3")
    if color not in {0, 1, 2}:
        raise ValueError("plaquette color must be 0, 1, or 2")
    faces = enumerate_faces(lattice) if faces is None else faces
    target = np.zeros(len(lattice.bond_i), dtype=np.int8)
    for h in np.flatnonzero(faces.face_colors == color):
        for b in faces.face_boundary_bonds[h]:
            if target[b] == 1:
                raise ValueError("bond marked both 1-1 and 2-2")
            target[b] = 2
        for b in faces.face_spoke_bonds[h]:
            if target[b] == 2:
                raise ValueError("bond marked both 1-1 and 2-2")
            target[b] = 1
    if np.any(target == 0):
        raise ValueError("plaquette construction left unspecified bonds")
    validate_matching(lattice, target)
    theta = theta_from_matching(lattice, target, orientation_noise, seed)
    return CandidateState(target, theta, "plaquette", str(color), None)


def flippable_face(matched: np.ndarray, boundary_bonds: np.ndarray) -> bool:
    vals = matched[boundary_bonds]
    return bool(np.all(vals == np.array([vals[0], 1 - vals[0], vals[0], 1 - vals[0], vals[0], 1 - vals[0]])))


def flip_face(matched: np.ndarray, boundary_bonds: np.ndarray) -> None:
    matched[boundary_bonds] = ~matched[boundary_bonds]


def random_perfect_matching(lattice: HoneycombLattice, rng: np.random.Generator, max_restarts: int = 200) -> np.ndarray:
    a_vertices = np.flatnonzero(lattice.sublattice == 0)
    b_vertices = set(int(v) for v in np.flatnonzero(lattice.sublattice == 1))
    adjacency: dict[int, list[tuple[int, int]]] = {int(a): [] for a in a_vertices}
    for bond, (i_raw, j_raw) in enumerate(zip(lattice.bond_i, lattice.bond_j)):
        i = int(i_raw)
        j = int(j_raw)
        if lattice.sublattice[i] == 0:
            adjacency[i].append((j, bond))
        else:
            adjacency[j].append((i, bond))
    for _ in range(max_restarts):
        order = [int(a) for a in a_vertices]
        rng.shuffle(order)
        edge_order = {}
        for a in a_vertices:
            edges = adjacency[int(a)].copy()
            rng.shuffle(edges)
            edge_order[int(a)] = edges
        match_b_to_a: dict[int, int] = {}
        match_b_to_bond: dict[int, int] = {}

        def augment(a: int, seen: set[int]) -> bool:
            for b, bond in edge_order[a]:
                if b in seen:
                    continue
                seen.add(b)
                old_a = match_b_to_a.get(b)
                if old_a is None or augment(old_a, seen):
                    match_b_to_a[b] = a
                    match_b_to_bond[b] = bond
                    return True
            return False

        if all(augment(a, set()) for a in order) and set(match_b_to_a) == b_vertices:
            matched = np.zeros(len(lattice.bond_i), dtype=bool)
            matched[list(match_b_to_bond.values())] = True
            return matched
    raise ValueError("failed to construct a random perfect matching")


def random_loop_matching(
    lattice: HoneycombLattice,
    faces: FaceData | None = None,
    seed: int = 12345,
    start_direction: int = 0,
    attempts: int = 100000,
    target_flips: int = 10000,
    orientation_noise: float = 0.0,
) -> CandidateState:
    faces = enumerate_faces(lattice) if faces is None else faces
    rng = np.random.default_rng(seed)
    if start_direction in {0, 1, 2} and attempts == 0:
        matched = columnar_matching(lattice, start_direction).bond_type_target == 1
    else:
        matched = random_perfect_matching(lattice, rng)
    successful = 0
    for _ in range(attempts):
        h = int(rng.integers(0, len(faces.face_boundary_bonds)))
        if flippable_face(matched, faces.face_boundary_bonds[h]):
            flip_face(matched, faces.face_boundary_bonds[h])
            successful += 1
            if successful >= target_flips:
                break
    target = np.where(matched, 1, 2).astype(np.int8)
    validate_matching(lattice, target)
    theta = theta_from_matching(lattice, target, orientation_noise, seed)
    return CandidateState(target, theta, "random_loop", f"flips_{successful}", seed)


def _staggered_direction(m: int, n: int, variant: int, phase: int) -> int:
    if variant == 0:
        return 1 if (n + phase) % 2 == 0 else 2
    if variant == 1:
        return 0 if (m + phase) % 2 == 0 else 1
    if variant == 2:
        return 0 if (m + n + phase) % 2 == 0 else 2
    raise ValueError("staggered_columnar_variant must be 0, 1, or 2")


def _kinked_p4_direction(m: int, n: int, variant: int, phase: int) -> int:
    if variant == 0:
        return (1, 2, 2, 1)[(n + phase) % 4]
    if variant == 1:
        return (0, 1, 1, 0)[(m + phase) % 4]
    if variant == 2:
        return (0, 2, 2, 0)[(m + n + phase) % 4]
    raise ValueError("kinked_columnar_variant must be 0, 1, or 2")


def _validate_staggered_parity(lattice: HoneycombLattice, variant: int) -> None:
    if lattice.boundary != "periodic":
        raise ValueError("staggered_columnar_p2_matching requires periodic boundary")
    ok = (
        (variant == 0 and lattice.ny % 2 == 0)
        or (variant == 1 and lattice.nx % 2 == 0)
        or (variant == 2 and lattice.nx % 2 == 0 and lattice.ny % 2 == 0)
    )
    if not ok:
        raise ValueError(
            "The requested staggered-columnar variant is incompatible "
            "with the periodic lattice parity."
        )


def _validate_kinked_p4_parity(lattice: HoneycombLattice, variant: int) -> None:
    if lattice.boundary != "periodic":
        raise ValueError("kinked_columnar_p4_matching requires periodic boundary")
    ok = (
        (variant == 0 and lattice.ny % 4 == 0)
        or (variant == 1 and lattice.nx % 4 == 0)
        or (variant == 2 and lattice.nx % 4 == 0 and lattice.ny % 4 == 0)
    )
    if not ok:
        raise ValueError(
            "The requested kinked-columnar p4 variant is incompatible "
            "with the periodic lattice parity."
        )


def build_staggered_columnar_matching(
    lattice: HoneycombLattice,
    variant: int,
    phase: int,
    orientation_noise: float = 0.0,
    seed: int = 0,
) -> CandidateState:
    if variant not in {0, 1, 2}:
        raise ValueError("staggered_columnar_variant must be 0, 1, or 2")
    if phase not in {0, 1}:
        raise ValueError("staggered_columnar_phase must be 0 or 1")
    _validate_staggered_parity(lattice, variant)

    target = np.full(len(lattice.bond_i), 2, dtype=np.int8)
    for m in range(lattice.nx):
        for n in range(lattice.ny):
            direction = _staggered_direction(m, n, variant, phase)
            a = 2 * (m * lattice.ny + n)
            candidates = np.flatnonzero((lattice.bond_i == a) & (lattice.bond_kind == direction))
            if len(candidates) != 1:
                raise ValueError("failed to locate staggered-columnar target bond")
            target[int(candidates[0])] = 1
    validate_matching(lattice, target)
    theta = theta_from_matching(lattice, target, orientation_noise, seed)
    return CandidateState(
        target,
        theta,
        "staggered_columnar_p2_matching",
        f"variant_{variant}_phase_{phase}",
        None,
        staggered_columnar_variant=variant,
        staggered_columnar_phase=phase,
    )


def build_staggered_columnar_p2_matching(
    lattice: HoneycombLattice,
    variant: int,
    phase: int,
    orientation_noise: float = 0.0,
    seed: int = 0,
) -> CandidateState:
    return build_staggered_columnar_matching(lattice, variant, phase, orientation_noise, seed)


def build_kinked_columnar_p4_matching(
    lattice: HoneycombLattice,
    variant: int,
    phase: int,
    orientation_noise: float = 0.0,
    seed: int = 0,
) -> CandidateState:
    if variant not in {0, 1, 2}:
        raise ValueError("kinked_columnar_variant must be 0, 1, or 2")
    if phase not in {0, 1, 2, 3}:
        raise ValueError("kinked_columnar_phase must be 0, 1, 2, or 3")
    _validate_kinked_p4_parity(lattice, variant)

    target = np.full(len(lattice.bond_i), 2, dtype=np.int8)
    for m in range(lattice.nx):
        for n in range(lattice.ny):
            direction = _kinked_p4_direction(m, n, variant, phase)
            a = 2 * (m * lattice.ny + n)
            candidates = np.flatnonzero((lattice.bond_i == a) & (lattice.bond_kind == direction))
            if len(candidates) != 1:
                raise ValueError("failed to locate kinked-columnar p4 target bond")
            target[int(candidates[0])] = 1
    validate_matching(lattice, target)
    from .chain_topology import analyze_22_chain_topology
    from .hex_order import target_weights_from_bond_type

    W11, W22, W12 = target_weights_from_bond_type(target)
    topology = analyze_22_chain_topology(lattice, W11, W22, W12)
    if not np.isclose(topology.fraction_nonparallel_22, 0.25) or not np.isclose(topology.fraction_gap4, 1.0):
        raise ValueError("constructed kinked-columnar p4 matching failed NAAA chain topology validation")
    theta = theta_from_matching(lattice, target, orientation_noise, seed)
    return CandidateState(
        target,
        theta,
        "kinked_columnar_p4_matching",
        f"variant_{variant}_phase_{phase}",
        None,
        kinked_columnar_variant=variant,
        kinked_columnar_phase=phase,
    )


def apply_candidate_initial_condition(lattice: HoneycombLattice, mode: str, **kwargs) -> CandidateState:
    faces = enumerate_faces(lattice)
    if mode == "plaquette_crystal":
        return plaquette_matching(lattice, int(kwargs.get("plaquette_color", 0)), faces, kwargs.get("orientation_noise", 0.0), kwargs.get("seed", 0))
    if mode == "columnar_matching":
        return columnar_matching(lattice, int(kwargs.get("long_bond_direction", 0)), kwargs.get("orientation_noise", 0.0), kwargs.get("seed", 0))
    if mode in {"staggered_columnar_matching", "zigzag_columnar_matching"}:
        raise ValueError(
            "Ambiguous legacy mode 'staggered_columnar_matching'. "
            "Use 'staggered_columnar_p2_matching' or 'kinked_columnar_p4_matching'."
        )
    if mode == "staggered_columnar_p2_matching":
        return build_staggered_columnar_matching(
            lattice,
            int(kwargs.get("staggered_columnar_variant", 0)),
            int(kwargs.get("staggered_columnar_phase", 0)),
            kwargs.get("orientation_noise", 0.0),
            kwargs.get("seed", 0),
        )
    if mode == "kinked_columnar_p4_matching":
        return build_kinked_columnar_p4_matching(
            lattice,
            int(kwargs.get("kinked_columnar_variant", 0)),
            int(kwargs.get("kinked_columnar_phase", 0)),
            kwargs.get("orientation_noise", 0.0),
            kwargs.get("seed", 0),
        )
    if mode == "random_loop_matching":
        return random_loop_matching(
            lattice,
            faces,
            seed=int(kwargs.get("matching_seed", 12345)),
            start_direction=int(kwargs.get("matching_start_direction", 0)),
            attempts=int(kwargs.get("matching_attempts", 100000)),
            target_flips=int(kwargs.get("matching_target_flips", 10000)),
            orientation_noise=float(kwargs.get("orientation_noise", 0.0)),
        )
    raise ValueError(f"unsupported candidate mode {mode}")
