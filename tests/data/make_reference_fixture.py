# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 CryoCloud
"""
Regenerate ``6n4b_fragment.npz``: four residues of 6N4B / EMD-0339 with their wwPDB Q-scores.

The fixture holds the residues' atoms, every other atom within 4.5 Å of them (the proximity filter
looks up to 2 Å * 1.9 = 3.8 Å away) and the map cropped on its own voxel grid around those atoms.
The cropped map changes the reference Gaussian's height and baseline, but Q is a Pearson correlation
and is unaffected by an affine change of the reference, so the scores match the full-map run.

Needs the benchmark data: ``python benchmark/run_benchmark.py --entries 6N4B`` downloads it.

Usage: python tests/data/make_reference_fixture.py
"""

import sys
from pathlib import Path

import gemmi
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "benchmark")]

from run_benchmark import parse_validation_xml  # noqa: E402

from qscore.qscore import calculate_q_scores_chimerax, calculate_q_scores_emdb, load_volume  # noqa: E402

CHAIN, RESIDUES = "A", (243, 244, 245, 246)
NEIGHBOUR_RADIUS = 4.5
MARGIN = 2.0  # Å beyond the outermost atom: the 2 Å sampling shell, plus interpolation voxels below


def main() -> None:
    data_dir = ROOT / "benchmark" / "data"
    st = gemmi.read_structure(str(data_dir / "6N4B.cif"))
    st.remove_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    data, voxel_size, origin = load_volume(str(data_dir / "emd_0339.map"))
    _, ref = parse_validation_xml(data_dir / "6n4b_validation.xml")

    atoms = [(chain.name, res.seqid.num, atom) for chain in st[0] for res in chain for atom in res]
    xyz_all = np.array([a.pos.tolist() for _, _, a in atoms])
    scored_all = np.array([c == CHAIN and n in RESIDUES for c, n, _ in atoms])
    near = cKDTree(xyz_all).query_ball_point(xyz_all[scored_all], r=NEIGHBOUR_RADIUS)
    keep = np.zeros(len(atoms), dtype=bool)
    keep[np.unique(np.concatenate(near))] = True
    xyz, scored = xyz_all[keep], scored_all[keep]
    residue = np.array([n for (_, n, _), k in zip(atoms, keep) if k])

    full_emdb = calculate_q_scores_emdb(xyz_all, data, voxel_size, origin, workers=-1)[keep][scored]

    lo = np.floor((xyz.min(axis=0) - MARGIN - origin) / voxel_size).astype(int) - 1
    hi = np.ceil((xyz.max(axis=0) + MARGIN - origin) / voxel_size).astype(int) + 2
    crop = np.ascontiguousarray(data[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]], dtype=np.float32)
    crop_origin = (origin + lo * voxel_size).astype(np.float64)

    emdb = calculate_q_scores_emdb(xyz, crop, voxel_size, crop_origin)
    chimerax = calculate_q_scores_chimerax(xyz, crop, voxel_size, crop_origin)
    assert np.allclose(emdb[scored], full_emdb, atol=1e-6), "cropped map does not reproduce the full-map scores"

    ref_a = ref[ref["chain"] == CHAIN].set_index("seqid")["q_ref"]
    np.savez_compressed(
        Path(__file__).with_name("6n4b_fragment.npz"),
        map=crop,
        origin=crop_origin,
        voxel_size=voxel_size,
        xyz=xyz,
        scored=scored,
        residue=residue,
        residues=np.array(RESIDUES),
        wwpdb_q=np.array([ref_a[n] for n in RESIDUES]),
        emdb_q=emdb,
        chimerax_q=chimerax,
    )
    print(f"{len(xyz)} atoms ({scored.sum()} scored), map {crop.shape}")


if __name__ == "__main__":
    main()
