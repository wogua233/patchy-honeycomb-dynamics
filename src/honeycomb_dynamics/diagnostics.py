from __future__ import annotations

import numpy as np

from .lattice import HoneycombLattice, site_index


def order_parameters(theta: np.ndarray) -> dict[str, float]:
    return {f"order_p{m}": float(abs(np.mean(np.exp(1j * m * theta)))) for m in (1, 2, 3, 6)}


def force_torque_stats(force: np.ndarray, torque: np.ndarray) -> dict[str, float]:
    fn = np.linalg.norm(force, axis=1)
    return {
        "max_force": float(np.max(fn)),
        "rms_force": float(np.sqrt(np.mean(fn * fn))),
        "max_torque": float(np.max(np.abs(torque))),
        "rms_torque": float(np.sqrt(np.mean(torque * torque))),
    }


def local_valence(n_sites: int, bond_i: np.ndarray, bond_j: np.ndarray, W11: np.ndarray, W22: np.ndarray):
    v1 = np.zeros(n_sites, dtype=np.float64)
    v2 = np.zeros(n_sites, dtype=np.float64)
    coord = np.zeros(n_sites, dtype=np.int64)
    for b in range(len(bond_i)):
        i = int(bond_i[b])
        j = int(bond_j[b])
        v1[i] += W11[b]
        v1[j] += W11[b]
        v2[i] += W22[b]
        v2[j] += W22[b]
        coord[i] += 1
        coord[j] += 1
    return v1, v2, coord


def coarse_grained_fields(lattice: HoneycombLattice, u: np.ndarray, theta: np.ndarray, result: dict):
    nx, ny = lattice.nx, lattice.ny
    ux = np.empty((nx, ny), dtype=np.float64)
    uy = np.empty((nx, ny), dtype=np.float64)
    psi3 = np.empty((nx, ny), dtype=np.complex128)
    W11 = np.zeros((3, nx, ny), dtype=np.float64)
    W22 = np.zeros((3, nx, ny), dtype=np.float64)
    bond_length = np.zeros((3, nx, ny), dtype=np.float64)
    bond_strain = np.zeros((3, nx, ny), dtype=np.float64)
    for m in range(nx):
        for n in range(ny):
            ia = site_index(m, n, 0, ny)
            ib = site_index(m, n, 1, ny)
            ux[m, n] = 0.5 * (u[ia, 0] + u[ib, 0])
            uy[m, n] = 0.5 * (u[ia, 1] + u[ib, 1])
            psi3[m, n] = 0.5 * (np.exp(3j * theta[ia]) + np.exp(3j * theta[ib]))
    for b, i in enumerate(lattice.bond_i):
        m = int(lattice.cell_m[int(i)])
        n = int(lattice.cell_n[int(i)])
        slot = int(lattice.bond_kind[b])
        W11[slot, m, n] = result["W11"][b]
        W22[slot, m, n] = result["W22"][b]
        bond_length[slot, m, n] = result["bond_length"][b]
        bond_strain[slot, m, n] = result["bond_strain"][b]

    omega = np.exp(2j * np.pi / 3.0)
    psi_11 = W11[0] + omega * W11[1] + omega * omega * W11[2]
    psi_22 = W22[0] + omega * W22[1] + omega * omega * W22[2]
    chi = W11 - W22
    psi_bond = chi[0] + omega * chi[1] + omega * omega * chi[2]
    return {
        "u_x": ux,
        "u_y": uy,
        "abs_psi3": np.abs(psi3),
        "re_psi3": np.real(psi3),
        "W11_total": W11.sum(axis=0),
        "W22_total": W22.sum(axis=0),
        "W12_total": result_to_cell_sum(lattice, result["W12"]),
        "psi_bond": psi_bond,
        "psi_11": psi_11,
        "psi_22": psi_22,
        "bond_length": bond_length.mean(axis=0),
        "bond_strain": bond_strain.mean(axis=0),
    }


def result_to_cell_sum(lattice: HoneycombLattice, values: np.ndarray):
    out = np.zeros((lattice.nx, lattice.ny), dtype=np.float64)
    for b, i in enumerate(lattice.bond_i):
        out[int(lattice.cell_m[int(i)]), int(lattice.cell_n[int(i)])] += values[b]
    return out


def structure_factor(field: np.ndarray):
    centered = field - np.mean(field)
    fft = np.fft.fft2(centered)
    return (np.abs(fft) ** 2) / field.size


def peak_from_structure_factor(S: np.ndarray, lattice: HoneycombLattice):
    nx, ny = S.shape
    values = S.copy()
    values[0, 0] = -np.inf
    idx = np.unravel_index(np.argmax(values), values.shape)
    k1 = np.fft.fftfreq(nx)[idx[0]] * nx
    k2 = np.fft.fftfreq(ny)[idx[1]] * ny
    qvec = (k1 / nx) * lattice.b1 + (k2 / ny) * lattice.b2
    q = float(np.linalg.norm(qvec))
    nonzero_mask = np.ones(S.shape, dtype=bool)
    nonzero_mask[0, 0] = False
    bg = float(np.median(S[nonzero_mask]))
    peak = float(S[idx])
    wavelength = float(2.0 * np.pi / q) if q > 0 else np.inf
    return {
        "q_peak_x": float(qvec[0]),
        "q_peak_y": float(qvec[1]),
        "q_peak": q,
        "wavelength": wavelength,
        "peak_value": peak,
        "peak_ratio": peak / bg if bg > 0 else np.inf,
    }


def analyze_state(lattice: HoneycombLattice, u: np.ndarray, theta: np.ndarray, result: dict):
    fields = coarse_grained_fields(lattice, u, theta, result)
    spectra = {name: structure_factor(field) for name, field in fields.items()}
    peak = peak_from_structure_factor(spectra["psi_bond"], lattice)
    return fields, spectra, peak
