# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 CryoCloud
#
# The Q-score method is described in Pintilie et al., Nat. Methods 17, 328-334 (2020).
# The Q-score algorithm is also implemented in MapQ (https://github.com/gregdp/mapq),
# Copyright (c) 2019 gregdp, MIT License, and in chimerax-qscore
# (https://github.com/tristanic/chimerax-qscore), Copyright (c) 2023 Tristan Croll, MIT License.
# See NOTICE for the full MIT license texts.
"""
Per-atom Q-score calculation for cryo-EM structures.

A Q-score measures how well a single atom is resolved in a density map by
comparing the observed density profile sampled around the atom with an ideal
reference Gaussian.  Scores are in [-1, 1]; higher values indicate better
map-to-model fit.

Two sampling strategies are available:

* ``calculate_q_scores_emdb`` — Fibonacci spiral sphere sampling with proximity
  filtering; matches the wwPDB/EMDB validation pipeline (sigma=0.4).

* ``calculate_q_scores_chimerax`` — Bauer spiral + Voronoi sphere sampling
  (sigma=0.6), following the ChimeraX Q-score convention.

Public API
----------
calculate_q_scores_emdb(xyzs, data, voxel_size, origin, ...)
    Per-atom Q-scores using Fibonacci sphere sampling (EMDB defaults).
calculate_q_scores_chimerax(xyzs, data, voxel_size, origin, ...)
    Per-atom Q-scores using Bauer spiral + Voronoi sphere sampling.
calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin, ...)
    Annotate a gemmi.Structure with Q-scores (Fibonacci sphere sampling).
calculate_q_scores_for_structure_chimerax(st, data, voxel_size, origin, ...)
    Annotate a gemmi.Structure with Q-scores (Bauer spiral + Voronoi sampling).
get_aggregate_q_scores(st)
    Aggregate atom-level Q-scores to per-residue and per-chain DataFrames.
load_volume(filename)
    Load an MRC/CCP4 map file, returning (data, voxel_size, origin).
"""

import argparse
import functools
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import gemmi
import mrcfile
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree  # type: ignore[attr-defined]
from tqdm import tqdm

logger = logging.getLogger(__name__)

STANDARD_RESIDUES = frozenset(
    {
        "ALA",
        "CYS",
        "ASP",
        "GLU",
        "PHE",
        "GLY",
        "HIS",
        "ILE",
        "LYS",
        "LEU",
        "MET",
        "ASN",
        "PRO",
        "GLN",
        "ARG",
        "SER",
        "THR",
        "VAL",
        "TRP",
        "TYR",
    }
)
STANDARD_NA_RESIDUES = frozenset({"DA", "DC", "DG", "DT", "A", "C", "G", "U", "I"})
BACKBONE_ATOM_NAMES = frozenset({"CA", "C", "O", "N", "OXT"})
NA_BACKBONE_ATOM_NAMES = frozenset({"P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'"})

# Atoms per unit of work; bounds peak memory regardless of structure size.
_CHUNK_SIZE = 1024
# Atoms per (atoms, shell points, neighbours) distance array in ChimeraX-mode ownership tests.
_OWNERSHIP_BLOCK = 256


def load_volume(filename: str, voxel_tolerance: float = 0.01) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Load an MRC / CCP4 map file.

    :param filename: Path to the map file.
    :param voxel_tolerance: Maximum allowed spread in Å between the x, y and z voxel sizes
        (default 0.01).  Q-score sampling assumes cubic voxels.
    :return: ``(data, voxel_size, origin)`` where *data* is a (Z, Y, X) float
        array, *voxel_size* is in Å, and *origin* is a (3,) XYZ array in Å.
    :raises ValueError: If the voxel sizes differ by more than *voxel_tolerance*.
    """
    with mrcfile.open(filename, "r") as mrc:
        data = _as_float_map(mrc.data)
        voxel_sizes = np.array([float(mrc.voxel_size[ax]) for ax in "xyz"])
        if np.ptp(voxel_sizes) > voxel_tolerance:
            raise ValueError(
                f"{filename}: anisotropic voxel size (x, y, z) = {tuple(voxel_sizes.tolist())} Å differs by more than "
                f"{voxel_tolerance} Å; resample the map to cubic voxels first."
            )
        voxel_size = float(voxel_sizes.mean())
        if voxel_size == 0:
            voxel_size = 1.0
        # Header axis maps: array axes are (s, r, c), slowest to fastest, and map{c,r,s} gives
        # the spatial axis (1=x, 2=y, 3=z) stored along each of them.
        mapc, mapr, maps = (int(mrc.header[f"map{a}"]) for a in "crs")
        origin = np.array([mrc.header.origin[ax] for ax in "xyz"], dtype=np.float32)
        if not np.any(origin):
            # nstart is given per file axis (c, r, s); reorder to spatial x, y, z.
            nstart = np.zeros(3, dtype=np.float32)
            for spatial_axis, value in zip((mapc, mapr, maps), (mrc.nstart["x"], mrc.nstart["y"], mrc.nstart["z"])):
                nstart[spatial_axis - 1] = value
            origin = nstart * voxel_size
        data = np.moveaxis(data, [0, 1, 2], [3 - maps, 3 - mapr, 3 - mapc])
    return data, voxel_size, origin


def _as_float_map(data: np.ndarray) -> np.ndarray:
    # scipy.ndimage interpolates in the input dtype: integer maps would be truncated and float16 is unsupported.
    data = np.asarray(data)
    return data if data.dtype in (np.float32, np.float64) else data.astype(np.float32)


class _MapStats(NamedTuple):
    high: float
    low: float
    std: float


def _map_stats(data: np.ndarray) -> _MapStats:
    vmean = float(data.mean())
    # Accumulate the variance per slab: data.std() would allocate a temporary the size of the map.
    sum_sq = sum(float(np.square(slab - vmean, dtype=np.float64).sum()) for slab in data)
    vstd = (sum_sq / data.size) ** 0.5
    return _MapStats(
        high=min(vmean + 10 * vstd, float(data.max())),
        low=max(vmean - 1 * vstd, float(data.min())),
        std=vstd,
    )


def _reference_gaussian(stats: _MapStats, sigma: float, radii: np.ndarray) -> np.ndarray:
    return (stats.high - stats.low) * np.exp(-0.5 * (radii / sigma) ** 2) + stats.low


def calculate_reference_gaussian(data: np.ndarray, sigma: float, radii: np.ndarray) -> np.ndarray:
    """
    Calculate a reference Gaussian profile for cross-correlation.

    :param data: 3-D density array.
    :param sigma: Standard deviation in Å.
    :param radii: Radii at which to evaluate the Gaussian.
    :return: Reference Gaussian values at each radius.
    """
    return _reference_gaussian(_map_stats(data), sigma, radii)


def _interpolate(data: np.ndarray, xyzs: np.ndarray, origin: np.ndarray, voxel_size: float) -> np.ndarray:
    """Trilinear density at (N, 3) XYZ positions in Å, computed in float64; zero outside the map."""
    ijk = (xyzs - origin)[:, ::-1] / voxel_size
    return map_coordinates(data, ijk.T, order=1, mode="constant", cval=0.0, output=np.float64)


def _warn_atoms_outside_map(xyzs: np.ndarray, data: np.ndarray, origin: np.ndarray, voxel_size: float) -> None:
    ijk = (xyzs - origin)[:, ::-1] / voxel_size
    n_outside = int(((ijk < 0) | (ijk > np.array(data.shape) - 1)).any(axis=1).sum())
    if n_outside:
        logger.warning(
            f"{n_outside} of {len(xyzs)} atoms lie outside the map and are scored against zero density; "
            "check that the model and map share the same origin."
        )


def _check_scoring_args(workers: int, flat_tolerance: float) -> None:
    if workers == 0 or workers < -1:
        raise ValueError(f"workers must be 1, -1, or a positive integer; got {workers}")
    if flat_tolerance < 0:
        raise ValueError(f"flat_tolerance must be >= 0; got {flat_tolerance}")


def _score_in_chunks(process_chunk, n_atoms: int, workers: int, progress: bool, desc: str) -> np.ndarray:
    """Run ``process_chunk(atom_indices)`` over fixed-size chunks, serially or on a thread pool."""
    chunks = [np.arange(s, min(s + _CHUNK_SIZE, n_atoms)) for s in range(0, n_atoms, _CHUNK_SIZE)]
    bar = functools.partial(tqdm, disable=not progress, total=len(chunks), desc=desc, unit="chunks")
    if workers == 1:
        return np.concatenate(list(bar(map(process_chunk, chunks))))
    nworkers = (os.cpu_count() or 1) if workers == -1 else workers
    with ThreadPoolExecutor(max_workers=nworkers) as pool:
        return np.concatenate(list(bar(pool.map(process_chunk, chunks))))


# ---------------------------------------------------------------------------
# Fibonacci sphere sampling (EMDB path)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _compute_fibonacci_dirs(N: int) -> np.ndarray:
    """
    Compute N unit vectors evenly distributed on a sphere via the golden spiral.

    :param N: Number of directions.
    :return: (N, 3) unit vectors.
    """
    if N == 1:
        return np.array([[0.0, 0.0, 1.0]])
    hs = np.clip(-1.0 + 2.0 * np.arange(N) / (N - 1), -1.0, 1.0)
    phis = np.arccos(hs)
    sin_phi = np.sin(phis)
    deltas = np.zeros(N)
    deltas[1:-1] = 3.6 / np.sqrt(np.maximum(N * sin_phi[1:-1] ** 2, 1e-12))
    thetas = np.cumsum(deltas) % (2.0 * np.pi)
    thetas[0] = 0.0
    thetas[-1] = 0.0
    dirs = np.column_stack([sin_phi * np.cos(thetas), sin_phi * np.sin(thetas), hs])
    dirs.flags.writeable = False
    return dirs


class FibonacciSampler:
    """
    Vectorised sphere-point sampler using the Fibonacci golden-spiral algorithm.

    Points are filtered: a candidate at radius *r* is accepted only when no atom
    centre lies within *r × 0.9*.  When fewer than *points_per_shell* valid candidates
    are found the candidate count is incremented by 2 and the process retries.
    """

    RETRIES = 50

    def __init__(self, atom_xyzs: np.ndarray):
        self.atoms = atom_xyzs
        self.kdtree = cKDTree(atom_xyzs)

    def get_radial_points(
        self,
        sphere_radius: float,
        points_per_shell: int,
        precomputed: dict | None = None,
        p_max: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return Fibonacci sphere sample points at *sphere_radius* around each atom.

        :param sphere_radius: Shell radius in Å.
        :param points_per_shell: Minimum sample points required per atom.
        :param precomputed: Optional precomputed neighbour data from
            :meth:`precompute_neighbors`.
        :param p_max: Output buffer size per atom (>= points_per_shell). When a
            retry yields more than points_per_shell valid candidates all of them
            are kept, up to p_max.  Defaults to points_per_shell (original
            behaviour: take exactly points_per_shell points).
        :return: ``(radial_points, shell_valid)`` — (C, p_max, 3) and (C, p_max) bool.
        """
        if p_max is None:
            p_max = points_per_shell
        subset = precomputed["subset"] if precomputed is not None else self.atoms
        C = len(subset)

        if sphere_radius == 0.0:
            pts = np.zeros((C, p_max, 3))
            pts[:, :points_per_shell, :] = subset[:, None, :]
            valid = np.zeros((C, p_max), dtype=bool)
            valid[:, :points_per_shell] = True
            return pts, valid

        out_rad2 = (sphere_radius * 0.9) ** 2
        max_dist = sphere_radius * 1.9

        if precomputed is not None:
            max_nb_global = precomputed["max_nb"]
            if max_nb_global == 0:
                max_nb, nb_xyz, nb_mask, nb_sq_full = 0, None, None, None
            else:
                nb_mask_full = precomputed["dists_k"] < max_dist
                max_nb = int(np.count_nonzero(nb_mask_full.any(axis=0)))
                if max_nb == 0:
                    nb_xyz = nb_mask = nb_sq_full = None
                else:
                    nb_xyz = precomputed["nb_xyz"][:, :max_nb]
                    nb_mask = nb_mask_full[:, :max_nb]
                    nb_sq_full = precomputed["nb_sq"][:, :max_nb]
        else:
            counts = self.kdtree.query_ball_point(subset, r=max_dist, return_length=True)
            max_nb = int(counts.max()) if counts.size > 0 else 0
            if max_nb:
                k = max(2, min(max_nb, len(self.atoms)))
                dists_k, idxs_k = self.kdtree.query(subset, k=k)
                dists_k = dists_k[:, :max_nb]
                nb_mask = dists_k < max_dist
                nb_xyz = self.atoms[idxs_k[:, :max_nb]]
                nb_sq_full = (nb_xyz * nb_xyz).sum(axis=-1)
            else:
                nb_xyz = nb_mask = nb_sq_full = None

        return self._retry_loop(
            subset,
            nb_xyz,
            nb_mask,
            nb_sq_full,
            max_nb,
            out_rad2,
            sphere_radius,
            points_per_shell,
            p_max,
        )

    def _retry_loop(
        self,
        subset: np.ndarray,
        nb_xyz: np.ndarray | None,
        nb_mask: np.ndarray | None,
        nb_sq_full: np.ndarray | None,
        max_nb: int,
        out_rad2: float,
        sphere_radius: float,
        points_per_shell: int,
        p_max: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        C = len(subset)
        radial_points = np.zeros((C, p_max, 3))
        valid_counts = np.zeros(C, dtype=np.intp)
        shell_done = np.zeros(C, dtype=bool)

        for attempt in range(self.RETRIES):
            atoms_left_mask = ~shell_done
            if not np.any(atoms_left_mask):
                break

            atoms_left_idx = np.where(atoms_left_mask)[0]
            n_try = points_per_shell + attempt * 2
            dirs = _compute_fibonacci_dirs(n_try)
            candidates = subset[atoms_left_mask, None, :] + dirs[None, :, :] * sphere_radius

            if max_nb == 0:
                valid_mask = np.ones((len(atoms_left_idx), n_try), dtype=bool)
            else:
                nb_xyz_l = nb_xyz[atoms_left_mask]
                nb_mask_l = nb_mask[atoms_left_mask]
                nb_sq_l = nb_sq_full[atoms_left_mask]
                cand_sq = (candidates * candidates).sum(axis=-1)
                dot = candidates @ nb_xyz_l.transpose(0, 2, 1)
                dist2 = np.maximum(cand_sq[:, :, None] + nb_sq_l[:, None, :] - 2.0 * dot, 0.0)
                valid_mask = ~((dist2 < out_rad2) & nb_mask_l[:, None, :]).any(axis=-1)

            n_valid = valid_mask.sum(axis=1)
            success = n_valid >= points_per_shell
            if not np.any(success):
                continue

            succ_local = np.where(success)[0]
            succ_global = atoms_left_idx[succ_local]
            vm_s = valid_mask[succ_local]
            cands_s = candidates[succ_local]
            cumsum_vm = np.cumsum(vm_s, axis=1)
            # Take ALL valid points from this attempt, up to p_max
            select = vm_s & (cumsum_vm <= p_max)
            sel_rows, sel_cols = np.nonzero(select)
            ranks = cumsum_vm[sel_rows, sel_cols] - 1

            result = np.zeros((len(succ_local), p_max, 3))
            result[sel_rows, ranks] = cands_s[sel_rows, sel_cols]
            radial_points[succ_global] = result
            valid_counts[succ_global] = np.minimum(n_valid[succ_local], p_max).astype(np.intp)
            shell_done[succ_global] = True

        shell_valid = np.arange(p_max, dtype=np.intp)[None, :] < valid_counts[:, None]
        return radial_points, shell_valid

    def precompute_neighbors(self, atom_indices: np.ndarray, max_radius: float) -> dict:
        """
        Pre-query the KDTree at *max_radius* for a set of atoms.

        Subsequent :meth:`get_radial_points` calls with the returned dict apply
        a tighter distance mask without re-querying the tree.

        :param atom_indices: Atom indices to precompute neighbours for.
        :param max_radius: Largest shell radius that will be requested.
        :return: Neighbour data dict for passing to :meth:`get_radial_points`.
        """
        subset = self.atoms[atom_indices]
        counts = self.kdtree.query_ball_point(subset, r=max_radius * 1.9, return_length=True)
        max_nb = int(counts.max()) if counts.size > 0 else 0
        if max_nb:
            k = max(2, min(max_nb, len(self.atoms)))
            dists_k, idxs_k = self.kdtree.query(subset, k=k)
            dists_k = dists_k[:, :max_nb]
            nb_xyz = self.atoms[idxs_k[:, :max_nb]]
            nb_sq = (nb_xyz * nb_xyz).sum(axis=-1)
        else:
            dists_k = nb_xyz = nb_sq = None
        return {
            "subset": subset,
            "dists_k": dists_k,
            "nb_xyz": nb_xyz,
            "nb_sq": nb_sq,
            "max_nb": max_nb,
        }


def _masked_pearson(u: np.ndarray, valid: np.ndarray, v_flat: np.ndarray, min_std: float = 0.0) -> np.ndarray:
    """
    Pearson correlation using only valid sample positions.

    :param u: (C, R*P) raw density values.
    :param valid: (C, R*P) bool mask.
    :param v_flat: (R*P,) reference Gaussian in radius-major order.
    :param min_std: Profiles whose standard deviation is at or below this are flat and score 0; their
        correlation would only measure floating-point round-off.
    :return: (C,) Q-scores in [-1, 1].
    """
    n_valid_raw = valid.sum(axis=1, keepdims=True)
    n_valid = n_valid_raw.clip(1)
    u_mean = (u * valid).sum(axis=1, keepdims=True) / n_valid
    v_mean = (v_flat[None, :] * valid).sum(axis=1, keepdims=True) / n_valid
    u_c = (u - u_mean) * valid
    v_c = (v_flat[None, :] - v_mean) * valid
    numer = (u_c * v_c).sum(axis=1)
    ss_u = (u_c**2).sum(axis=1)
    ss_v = (v_c**2).sum(axis=1)
    denom = np.sqrt(ss_u * ss_v)
    scored = (denom > 0) & (ss_u > n_valid[:, 0] * min_std**2)
    result = np.divide(numer, denom, out=np.zeros_like(numer), where=scored)
    result[n_valid_raw[:, 0] == 0] = np.nan
    return result


def calculate_q_scores_emdb(
    xyzs: np.ndarray,
    data: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float = 0.4,
    points_per_shell: int = 8,
    max_radius: float = 2.0,
    step_size: float = 0.1,
    progress: bool = False,
    workers: int = 1,
    flat_tolerance: float = 1e-6,
) -> np.ndarray:
    """
    Calculate per-atom Q-scores using Fibonacci sphere sampling.

    Matches the wwPDB/EMDB validation pipeline (Pintilie et al.) with the same
    Fibonacci sphere sampling, 0.9*R proximity filter, and sigma=0.4 default.

    :param xyzs: (N, 3) atom XYZ coordinates in Å.
    :param data: (Z, Y, X) density array.
    :param voxel_size: Voxel size in Å.
    :param origin: (3,) XYZ origin in Å.
    :param sigma: Reference Gaussian width in Å (default 0.4).
    :param points_per_shell: Sample points per radial shell (default 8).
    :param max_radius: Maximum shell radius in Å (default 2.0).
    :param step_size: Radial step size in Å (default 0.1).
    :param progress: Show tqdm progress bar.
    :param workers: Thread count; 1 = serial, -1 = all CPUs (default 1).
    :param flat_tolerance: An atom whose sampled density has a standard deviation at or below
        ``flat_tolerance`` times the map's standard deviation scores 0 (default 1e-6). 0 scores
        every non-constant profile.
    :return: (N,) Q-scores in [-1, 1].
    """
    data = _as_float_map(data)
    return _q_scores_emdb(
        xyzs,
        data,
        _map_stats(data),
        voxel_size,
        origin,
        sigma=sigma,
        points_per_shell=points_per_shell,
        max_radius=max_radius,
        step_size=step_size,
        progress=progress,
        workers=workers,
        flat_tolerance=flat_tolerance,
    )


def _q_scores_emdb(
    xyzs: np.ndarray,
    data: np.ndarray,
    stats: _MapStats,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float,
    points_per_shell: int,
    max_radius: float,
    step_size: float,
    progress: bool,
    workers: int,
    flat_tolerance: float,
) -> np.ndarray:
    _check_scoring_args(workers, flat_tolerance)
    if len(xyzs) == 0:
        return np.empty(0, dtype=np.float64)
    _warn_atoms_outside_map(xyzs, data, origin, voxel_size)
    if stats.high <= stats.low:  # constant map: the reference Gaussian has no peak to correlate with
        return np.zeros(len(xyzs))

    radii = np.linspace(0, max_radius, int(max_radius / step_size + 0.5) + 1)
    R, P = len(radii), points_per_shell
    # Extra slots so retries that yield > points_per_shell valid candidates keep them all (each retry adds 2).
    P_MAX = P + 2 * 10
    max_r = float(radii[-1])

    sampler = FibonacciSampler(xyzs)
    v_flat = np.repeat(_reference_gaussian(stats, sigma, radii), P_MAX)
    min_std = flat_tolerance * stats.std

    def _process_chunk(atom_idxs: np.ndarray) -> np.ndarray:
        C = len(atom_idxs)
        precomp = sampler.precompute_neighbors(atom_idxs, max_r)
        stacked = np.empty((C, R, P_MAX, 3), dtype=np.float64)
        valid_mat = np.empty((C, R, P_MAX), dtype=bool)
        for ri, radius in enumerate(radii):
            stacked[:, ri], valid_mat[:, ri] = sampler.get_radial_points(radius, P, precomputed=precomp, p_max=P_MAX)
        vals = _interpolate(data, stacked.reshape(-1, 3), origin, voxel_size)
        return _masked_pearson(vals.reshape(C, R * P_MAX), valid_mat.reshape(C, R * P_MAX), v_flat, min_std)

    return _score_in_chunks(_process_chunk, len(xyzs), workers, progress, "Q-scores (emdb)")


def calculate_q_scores_for_structure_emdb(
    st: gemmi.Structure,
    data: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float = 0.4,
    points_per_shell: int = 8,
    max_radius: float = 2.0,
    step_size: float = 0.1,
    progress: bool = False,
    workers: int = 1,
    flat_tolerance: float = 1e-6,
) -> gemmi.Structure:
    """
    Annotate a structure with Q-scores (Fibonacci sphere / wwPDB convention).

    Sets each atom's ``occ`` field to its Q-score.

    :param st: gemmi.Structure (remove hydrogens, waters and alternate conformations beforehand).
    :param data: (Z, Y, X) density array.
    :param voxel_size: Voxel size in Å.
    :param origin: (3,) XYZ origin in Å.
    :param sigma: Reference Gaussian width in Å (default 0.4).
    :param points_per_shell: Sample points per shell (default 8).
    :param max_radius: Maximum shell radius in Å (default 2.0).
    :param step_size: Radial step size in Å (default 0.1).
    :param progress: Show tqdm progress bar.
    :param workers: Thread count.
    :param flat_tolerance: See :func:`calculate_q_scores_emdb` (default 1e-6).
    :return: The modified structure.
    """
    data = _as_float_map(data)
    stats = _map_stats(data)
    return _annotate_structure(
        st,
        lambda xyzs: _q_scores_emdb(
            xyzs,
            data,
            stats,
            voxel_size,
            origin,
            sigma=sigma,
            points_per_shell=points_per_shell,
            max_radius=max_radius,
            step_size=step_size,
            progress=progress,
            workers=workers,
            flat_tolerance=flat_tolerance,
        ),
    )


# ---------------------------------------------------------------------------
# Bauer spiral + Voronoi Q-score sampling (ChimeraX mode)
# ---------------------------------------------------------------------------

_CHIMERAX_RANDOM_SEED = 1985


@functools.lru_cache(maxsize=None)
def _bauer_sphere_dirs(N: int) -> np.ndarray:
    """
    N uniformly distributed unit vectors using the Bauer (2000) spiral algorithm.

    Reference: R. Bauer, "Distribution of Points on a Sphere with Application
    to Star Catalogs", J. Guidance Control Dynamics 23(1), 130-137 (2000).

    For point i in 0..N-1:
        phi   = acos(-1 + (2*i + 1) / N)          # polar angle; z = cos(phi)
        theta = sqrt(N * pi) * phi                  # azimuthal angle (Bauer spiral)
        p[i]  = (sin(phi)*cos(theta), sin(phi)*sin(theta), cos(phi))
    """
    phis = np.arccos(-1.0 + (2 * np.arange(N) + 1) / N)
    thetas = np.sqrt(N * np.pi) * phis
    sin_phi = np.sin(phis)
    p = np.column_stack([sin_phi * np.cos(thetas), sin_phi * np.sin(thetas), np.cos(phis)])
    p.flags.writeable = False
    return p


@functools.lru_cache(maxsize=None)
def _shell_picks(n: int, k: int, seed: int) -> np.ndarray:
    """
    Indices of k of n candidate points, chosen at random with a fixed seed per shell.
    """
    picks = np.random.default_rng(seed).choice(n, size=k, replace=False)
    picks.flags.writeable = False
    return picks


def _neighbours(
    kdtree: cKDTree, xyzs: np.ndarray, atom_idxs: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Atoms within *reach* of each atom, nearest first, padded with far-away dummies.

    :return: ``(distances, indices, offsets)`` — (C, M), (C, M) and (C, M, 3) offsets from the atom.
    """
    centres = xyzs[atom_idxs]
    reach *= 1 + 1e-9  # keep atoms at exactly *reach*
    m = max(2, int(kdtree.query_ball_point(centres, r=reach, return_length=True).max()))
    dists, idxs = kdtree.query(centres, k=m, distance_upper_bound=reach)
    padded = np.vstack([xyzs, np.full((1, 3), 1e9)])  # kdtree pads missing neighbours with index len(xyzs)
    return dists, idxs, padded[idxs] - centres[:, None]


def _owned(
    dirs: np.ndarray,
    radius: float,
    nb_dists: np.ndarray,
    nb_idxs: np.ndarray,
    nb_offsets: np.ndarray,
    atom_idxs: np.ndarray,
) -> np.ndarray:
    """
    (G, D) mask of shell points ``atom + radius * dirs`` that have no atom closer than their own.

    Same rule as a nearest-atom KD-tree query, except that exact ties (coincident atoms, e.g. alternate
    conformers) go to the lower index rather than to whichever atom the tree visits first. Only atoms within
    2 * radius of the centre can be closer to a point on the shell.
    """
    pts = dirs * radius
    own_d2 = (pts * pts).sum(axis=1)[None, :, None]  # the atom itself sits at offset 0
    owned = np.empty((len(atom_idxs), len(dirs)), dtype=bool)
    for s in range(0, len(atom_idxs), _OWNERSHIP_BLOCK):
        b = slice(s, s + _OWNERSHIP_BLOCK)
        m = max(1, int((nb_dists[b] < 2 * radius * (1 + 1e-9)).sum(axis=1).max()))
        nb, nb_idx, idx = nb_offsets[b, :m], nb_idxs[b, :m], atom_idxs[b, None]
        d2 = own_d2 + (nb * nb).sum(axis=2)[:, None, :] - 2.0 * (pts @ nb.transpose(0, 2, 1))
        beats = ((d2 < own_d2) | ((d2 == own_d2) & (nb_idx < idx)[:, None, :])) & (nb_idx != idx)[:, None, :]
        owned[b] = ~beats.any(axis=2)
    return owned


def _select_shell_points(
    own: np.ndarray, dirs: np.ndarray, k: int, seed: int, clustering_iterations: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Choose up to *k* of each atom's own candidate points: all of them when there are at most *k*,
    otherwise random seeds, refined by spherical k-means when *clustering_iterations* > 0.

    :return: ``(picked, n_kept)`` — (G, k) indices into *dirs*, of which the first ``n_kept`` are used.
    """
    n_own = own.sum(axis=1)
    ranks = np.tile(np.arange(k), (len(own), 1))
    for n in np.unique(n_own[n_own > k]):
        ranks[n_own == n] = _shell_picks(int(n), k, seed)
    own_first = np.argsort(~own, axis=1, kind="stable")
    picked = np.take_along_axis(own_first, ranks, axis=1)
    cluster = n_own > k
    if clustering_iterations and cluster.any():
        picked[cluster] = _spherical_kmeans(
            dirs, own[cluster], picked[cluster], clustering_iterations, own_first[cluster, 0]
        )
    return picked, np.minimum(n_own, k)


def _spherical_kmeans(
    dirs: np.ndarray, own: np.ndarray, seeds: np.ndarray, iterations: int, fallback: np.ndarray
) -> np.ndarray:
    """
    Spherical k-means over each atom's candidate points, for many atoms at once.

    Each iteration assigns every own candidate to its most similar centroid and moves each non-empty
    centroid to the normalised mean of its cell, stopping once no assignment changes. The result is the
    candidate in each cell most similar to its final centroid, or *fallback* for an empty cell. Ties go
    to the lowest index.

    :param dirs: (D, 3) unit candidate directions.
    :param own: (G, D) candidates each atom may use.
    :param seeds: (G, k) candidate indices of the initial centroids.
    :param iterations: Maximum number of iterations.
    :param fallback: (G,) candidate index used for an empty cell.
    :return: (G, k) candidate indices.
    """
    k = seeds.shape[1]
    centroids = dirs[seeds]
    labels = np.zeros(own.shape, dtype=np.intp)
    active = np.ones(len(own), dtype=bool)
    for _ in range(iterations):
        a = np.nonzero(active)[0]
        if len(a) == 0:
            break
        new = _first_argmax(dirs @ centroids[a].transpose(0, 2, 1), axis=2)
        changed = ((new != labels[a]) & own[a]).any(axis=1)
        labels[a] = new
        members = (new[:, :, None] == np.arange(k)) & own[a][:, :, None]
        sums = members.transpose(0, 2, 1).astype(np.float64) @ dirs
        norms = np.linalg.norm(sums, axis=2, keepdims=True)
        filled = members.any(axis=1)[:, :, None]
        centroids[a] = np.where(filled, sums / np.where(filled, norms, 1.0), centroids[a])
        active[a] = changed
    members = (labels[:, :, None] == np.arange(k)) & own[:, :, None]
    sims = np.where(members, dirs @ centroids.transpose(0, 2, 1), -np.inf)
    return np.where(members.any(axis=1), _first_argmax(sims, axis=1), fallback[:, None])


def _first_argmax(x: np.ndarray, axis: int, tol: float = 1e-12) -> np.ndarray:
    """
    Index of the first value within *tol* of the maximum along *axis*.

    Spherical k-means hits exact ties routinely (a two-point cell's centroid is equidistant from both
    points); this resolves them as exact arithmetic would, instead of by rounding noise.
    """
    return np.argmax(x >= x.max(axis=axis, keepdims=True) - tol, axis=axis)


def calculate_q_scores_chimerax(
    xyzs: np.ndarray,
    data: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float = 0.6,
    points_per_shell: int = 8,
    max_radius: float = 2.0,
    step_size: float = 0.1,
    candidate_points: int = 128,
    progress: bool = False,
    workers: int = 1,
    flat_tolerance: float = 1e-6,
    clustering_iterations: int = 0,
) -> np.ndarray:
    """
    Calculate per-atom Q-scores using Bauer spiral + Voronoi sphere sampling.

    :param xyzs: (N, 3) atom XYZ coordinates in Å.
    :param data: (Z, Y, X) density array.
    :param voxel_size: Voxel size in Å.
    :param origin: (3,) XYZ origin in Å.
    :param sigma: Reference Gaussian width in Å (default 0.6).
    :param points_per_shell: Target sample points per shell (default 8).
    :param max_radius: Maximum shell radius in Å (default 2.0).
    :param step_size: Radial step size in Å (default 0.1).
    :param candidate_points: Candidate points per shell before filtering (default 128).
    :param progress: Show tqdm progress bar.
    :param workers: Thread count; 1 = serial, -1 = all CPUs (default 1).
    :param flat_tolerance: An atom whose sampled density has a standard deviation at or below
        ``flat_tolerance`` times the map's standard deviation scores 0 (default 1e-6). 0 scores
        every non-constant profile.
    :param clustering_iterations: When an atom has more than ``points_per_shell`` candidate points on a
        shell, run up to this many spherical k-means iterations to spread the kept points over the
        shell (default 0: keep a random subset).
    :return: (N,) Q-scores in [-1, 1].
    """
    data = _as_float_map(data)
    return _q_scores_chimerax(
        xyzs,
        data,
        _map_stats(data),
        voxel_size,
        origin,
        sigma=sigma,
        points_per_shell=points_per_shell,
        max_radius=max_radius,
        step_size=step_size,
        candidate_points=candidate_points,
        progress=progress,
        workers=workers,
        flat_tolerance=flat_tolerance,
        clustering_iterations=clustering_iterations,
    )


def _q_scores_chimerax(
    xyzs: np.ndarray,
    data: np.ndarray,
    stats: _MapStats,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float,
    points_per_shell: int,
    max_radius: float,
    step_size: float,
    candidate_points: int,
    progress: bool,
    workers: int,
    flat_tolerance: float,
    clustering_iterations: int,
) -> np.ndarray:
    _check_scoring_args(workers, flat_tolerance)
    if clustering_iterations < 0:
        raise ValueError(f"clustering_iterations must be >= 0; got {clustering_iterations}")
    if len(xyzs) == 0:
        return np.empty(0, dtype=np.float64)
    _warn_atoms_outside_map(xyzs, data, origin, voxel_size)
    if stats.high <= stats.low:  # constant map: the reference Gaussian has no peak to correlate with
        return np.zeros(len(xyzs))

    kdtree = cKDTree(xyzs)

    radii = np.arange(0, max_radius + step_size / 2, step_size)
    reach = 2 * float(radii[-1])

    test_dirs = _bauer_sphere_dirs(candidate_points)
    small_dirs = _bauer_sphere_dirs(points_per_shell)

    R, P = len(radii), points_per_shell
    v_flat = np.repeat(_reference_gaussian(stats, sigma, radii), P)
    min_std = flat_tolerance * stats.std

    def _process_chunk(atom_idxs: np.ndarray) -> np.ndarray:
        C = len(atom_idxs)
        chunk_xyzs = xyzs[atom_idxs]
        nb_dists, nb_idxs, nb_offsets = _neighbours(kdtree, xyzs, atom_idxs, reach)

        measured = np.zeros((C, R, P))
        valid = np.zeros((C, R, P), dtype=bool)

        measured[:, 0, :] = _interpolate(data, chunk_xyzs, origin, voxel_size)[:, None]
        valid[:, 0, :] = True

        for j, shell_rad in enumerate(radii[1:], start=1):
            pending = np.ones(C, dtype=bool)

            if shell_rad < 0.7:
                quick = _owned(small_dirs, shell_rad, nb_dists, nb_idxs, nb_offsets, atom_idxs).all(axis=1)
                if quick.any():
                    pts_s = small_dirs[None] * shell_rad + chunk_xyzs[quick, None]
                    measured[quick, j, :] = _interpolate(data, pts_s.reshape(-1, 3), origin, voxel_size).reshape(-1, P)
                    valid[quick, j, :] = True
                    pending[quick] = False

            gen = np.where(pending)[0]
            if len(gen) == 0:
                continue

            own = _owned(test_dirs, shell_rad, nb_dists[gen], nb_idxs[gen], nb_offsets[gen], atom_idxs[gen])
            picked, n_kept = _select_shell_points(own, test_dirs, P, _CHIMERAX_RANDOM_SEED + j, clustering_iterations)
            rows, cols = np.nonzero(np.arange(P) < n_kept[:, None])
            pts = test_dirs[picked[rows, cols]] * shell_rad + chunk_xyzs[gen[rows]]
            measured[gen[rows], j, cols] = _interpolate(data, pts, origin, voxel_size)
            valid[gen[rows], j, cols] = True

        return _masked_pearson(measured.reshape(C, R * P), valid.reshape(C, R * P), v_flat, min_std)

    return _score_in_chunks(_process_chunk, len(xyzs), workers, progress, "Q-scores (chimerax)")


def calculate_q_scores_for_structure_chimerax(
    st: gemmi.Structure,
    data: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
    sigma: float = 0.6,
    points_per_shell: int = 8,
    max_radius: float = 2.0,
    step_size: float = 0.1,
    candidate_points: int = 128,
    progress: bool = False,
    workers: int = 1,
    flat_tolerance: float = 1e-6,
    clustering_iterations: int = 0,
) -> gemmi.Structure:
    """
    Annotate a structure with Q-scores (Bauer spiral + Voronoi sampling).

    Sets each atom's ``occ`` field to its Q-score.

    :param st: gemmi.Structure (remove hydrogens, waters and alternate conformations beforehand; an atom
        that coincides with its alternate conformer gets no sampling points of its own).
    :param data: (Z, Y, X) density array.
    :param voxel_size: Voxel size in Å.
    :param origin: (3,) XYZ origin in Å.
    :param sigma: Reference Gaussian width in Å (default 0.6).
    :param points_per_shell: Target sample points per shell (default 8).
    :param max_radius: Maximum shell radius in Å (default 2.0).
    :param step_size: Radial step size in Å (default 0.1).
    :param candidate_points: Candidate points per shell before filtering (default 128).
    :param progress: Show tqdm progress bar.
    :param workers: Thread count.
    :param flat_tolerance: See :func:`calculate_q_scores_chimerax` (default 1e-6).
    :param clustering_iterations: See :func:`calculate_q_scores_chimerax` (default 0).
    :return: The modified structure.
    """
    data = _as_float_map(data)
    stats = _map_stats(data)
    return _annotate_structure(
        st,
        lambda xyzs: _q_scores_chimerax(
            xyzs,
            data,
            stats,
            voxel_size,
            origin,
            sigma=sigma,
            points_per_shell=points_per_shell,
            max_radius=max_radius,
            step_size=step_size,
            candidate_points=candidate_points,
            progress=progress,
            workers=workers,
            flat_tolerance=flat_tolerance,
            clustering_iterations=clustering_iterations,
        ),
    )


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _model_id(model: gemmi.Model) -> str:
    """Model identifier as a string (gemmi < 0.7 exposes ``name``, gemmi >= 0.7 exposes ``num``)."""
    return str(model.num if hasattr(model, "num") else model.name)


def _extract_model_atom_xyzs(model: gemmi.Model) -> tuple[np.ndarray, list]:
    atoms = [atom for chain in model for residue in chain for atom in residue]
    xyzs = np.asarray([[a.pos.x, a.pos.y, a.pos.z] for a in atoms], dtype=np.float64)
    return xyzs, atoms


def _annotate_structure(st: gemmi.Structure, score_fn) -> gemmi.Structure:
    """Write ``score_fn(xyzs)`` into each atom's ``occ``, scoring every model independently."""
    for model in st:
        xyzs, atoms = _extract_model_atom_xyzs(model)
        _write_atom_occ(atoms, score_fn(xyzs))
    return st


def _write_atom_occ(atoms: list, q_scores: np.ndarray) -> None:
    for atom, q in zip(atoms, q_scores):
        atom.occ = float(q)


def get_aggregate_q_scores(st: gemmi.Structure) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aggregate atom-level Q-scores to per-residue and per-chain DataFrames.

    Requires that Q-scores have already been written to ``atom.occ`` fields.

    :param st: gemmi.Structure with Q-scores in the occ field.
    :return: ``(per_residue_df, per_chain_df)``.
    """
    qscore_per_residue = []
    qscore_per_chain = []
    for model in st:
        for chain in model:
            chain_qscores = []
            for residue in chain:
                is_protein = residue.name in STANDARD_RESIDUES
                is_na = residue.name in STANDARD_NA_RESIDUES
                backbone_names = BACKBONE_ATOM_NAMES if is_protein else NA_BACKBONE_ATOM_NAMES if is_na else set()
                residue_qscores, backbone_qscores, sidechain_qscores = [], [], []
                for atom in residue:
                    residue_qscores.append(atom.occ)
                    if is_protein or is_na:
                        if atom.name in backbone_names:
                            backbone_qscores.append(atom.occ)
                        else:
                            sidechain_qscores.append(atom.occ)
                qscore_per_residue.append(
                    {
                        "model": _model_id(model),
                        "chain": chain.name,
                        "seqid": residue.seqid.num,
                        "icode": residue.seqid.icode.strip(),
                        "name": residue.name,
                        "qscore": np.mean(residue_qscores) if residue_qscores else None,
                        "qscore_backbone": np.mean(backbone_qscores) if backbone_qscores else None,
                        "qscore_sidechain": np.mean(sidechain_qscores) if sidechain_qscores else None,
                    }
                )
                chain_qscores += residue_qscores
            if chain_qscores:
                qscore_per_chain.append(
                    {
                        "model": _model_id(model),
                        "chain": chain.name,
                        "qscore": np.mean(chain_qscores),
                    }
                )
    return pd.DataFrame(qscore_per_residue), pd.DataFrame(qscore_per_chain)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_cli_logger = logging.getLogger("calculate_qscores")


def _non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0; got {value}")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0; got {value}")
    return number


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Calculate per-atom Q-scores for a structure against a cryo-EM density map."
    )
    parser.add_argument("structure", help="Path to the input structure file (PDB / mmCIF).")
    parser.add_argument("volume", help="Path to the input density map (MRC / CCP4).")
    parser.add_argument(
        "--mode",
        choices=["emdb", "chimerax"],
        default="emdb",
        help="Sampling strategy: 'emdb' (Fibonacci sphere, default) or 'chimerax' (Voronoi sphere).",
    )
    parser.add_argument(
        "--keep-waters",
        action="store_true",
        help="Keep water molecules (default: remove them).",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write output files (default: current directory).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Thread count. 1=serial (default), -1=all CPUs.",
    )

    shared = parser.add_argument_group(
        "Sampling options",
        "Shared by both modes. Defaults differ by mode when not specified.",
    )
    shared.add_argument(
        "--sigma",
        type=float,
        default=None,
        help="Reference Gaussian width in Å (default: 0.4 for emdb, 0.6 for chimerax).",
    )
    shared.add_argument(
        "--points-per-shell",
        type=int,
        default=8,
        help="Sample points per radial shell (default: 8).",
    )
    shared.add_argument(
        "--max-radius",
        type=float,
        default=2.0,
        help="Maximum shell radius in Å (default: 2.0).",
    )
    shared.add_argument(
        "--step-size",
        type=float,
        default=0.1,
        help="Radial step size in Å (default: 0.1).",
    )
    shared.add_argument(
        "--flat-tolerance",
        type=_non_negative_float,
        default=1e-6,
        help="Score an atom 0 when the standard deviation of its sampled density is at or below this fraction "
        "of the map's standard deviation, instead of correlating round-off noise (default: 1e-6; "
        "0 zeroes only exactly flat profiles).",
    )

    cx = parser.add_argument_group("ChimeraX mode options", "Options specific to --mode chimerax.")
    cx.add_argument(
        "--candidate-points",
        type=int,
        default=128,
        help="Candidate points per shell before Voronoi selection (default: 128).",
    )
    cx.add_argument(
        "--clustering-iterations",
        type=_non_negative_int,
        default=0,
        help="Spherical k-means iterations that spread the selected points over each shell when an atom "
        "has more than --points-per-shell candidates (default: 0, keep a random subset).",
    )

    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
    )
    start = time.time()
    args = _parse_args(argv)

    _cli_logger.info(f"Reading structure from {args.structure}")
    st = gemmi.read_structure(args.structure)
    if not args.keep_waters:
        _cli_logger.info("Removing waters from structure")
        st.remove_waters()
    _cli_logger.info("Removing hydrogens from structure")
    st.remove_hydrogens()
    _cli_logger.info("Keeping only the first alternate conformation")
    st.remove_alternative_conformations()

    if not any(True for model in st for chain in model for residue in chain for _ in residue):
        raise SystemExit("No atoms left in the structure after removing waters/hydrogens; nothing to score.")

    _cli_logger.info(f"Reading map from {args.volume}")
    data, voxel_size, origin = load_volume(args.volume)

    sigma = args.sigma if args.sigma is not None else (0.4 if args.mode == "emdb" else 0.6)

    if args.mode == "emdb":
        _cli_logger.info(
            f"Mode: emdb  sigma={sigma}  points_per_shell={args.points_per_shell}"
            f"  max_radius={args.max_radius}  step_size={args.step_size}  flat_tolerance={args.flat_tolerance}"
        )
        calculate_q_scores_for_structure_emdb(
            st,
            data,
            voxel_size,
            origin,
            sigma=sigma,
            points_per_shell=args.points_per_shell,
            max_radius=args.max_radius,
            step_size=args.step_size,
            progress=True,
            workers=args.workers,
            flat_tolerance=args.flat_tolerance,
        )
    else:
        _cli_logger.info(
            f"Mode: chimerax  sigma={sigma}  points_per_shell={args.points_per_shell}"
            f"  max_radius={args.max_radius}  step_size={args.step_size}"
            f"  candidate_points={args.candidate_points}  clustering_iterations={args.clustering_iterations}"
            f"  flat_tolerance={args.flat_tolerance}"
        )
        calculate_q_scores_for_structure_chimerax(
            st,
            data,
            voxel_size,
            origin,
            sigma=sigma,
            points_per_shell=args.points_per_shell,
            max_radius=args.max_radius,
            step_size=args.step_size,
            candidate_points=args.candidate_points,
            progress=True,
            workers=args.workers,
            flat_tolerance=args.flat_tolerance,
            clustering_iterations=args.clustering_iterations,
        )

    os.makedirs(args.output_dir, exist_ok=True)

    fn_cif = os.path.join(args.output_dir, "structure_with_qscore.cif")
    st.make_mmcif_document().write_file(fn_cif)
    _cli_logger.info(f"Wrote annotated structure to {fn_cif}")

    df_residue, df_chain = get_aggregate_q_scores(st)

    fn_res = os.path.join(args.output_dir, "qscores_per_residue.csv")
    df_residue.to_csv(fn_res, index=False)
    _cli_logger.info(f"Wrote {fn_res}")

    fn_chain = os.path.join(args.output_dir, "qscores_per_chain.csv")
    df_chain.to_csv(fn_chain, index=False)
    _cli_logger.info(f"Wrote {fn_chain}")

    # PDB format cannot represent every structure (e.g. chain IDs longer than 2 characters), so write it last.
    fn_pdb = os.path.join(args.output_dir, "structure_with_qscore.pdb")
    try:
        pdb_text = st.make_pdb_string()
    except RuntimeError as exc:
        if os.path.exists(fn_pdb):
            os.remove(fn_pdb)  # a PDB left by an earlier run would not match the new scores
        _cli_logger.warning(f"Skipping PDB output ({exc}); use the mmCIF file instead")
    else:
        with open(fn_pdb, "w") as fh:
            fh.write(pdb_text)
        _cli_logger.info(f"Wrote {fn_pdb}")

    _cli_logger.info(f"    Mean: {df_residue['qscore'].mean():.3f}")
    _cli_logger.info(f"    Min:  {df_residue['qscore'].min():.3f}")
    _cli_logger.info(f"    Max:  {df_residue['qscore'].max():.3f}")
    _cli_logger.info("Per-chain statistics\n" + df_chain.to_string(index=False, float_format="%.3f"))
    _cli_logger.info(f"Finished in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
