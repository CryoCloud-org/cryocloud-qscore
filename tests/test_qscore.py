# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 CryoCloud

import logging
from pathlib import Path

import gemmi
import mrcfile
import numpy as np
import pandas as pd
import pytest

import qscore.qscore as qscore_module
from qscore.qscore import (
    FibonacciSampler,
    calculate_q_scores_chimerax,
    calculate_q_scores_emdb,
    calculate_q_scores_for_structure_chimerax,
    calculate_q_scores_for_structure_emdb,
    calculate_reference_gaussian,
    get_aggregate_q_scores,
    load_volume,
    main,
)


@pytest.fixture
def gemmi_structure():
    st = gemmi.Structure()
    m = gemmi.Model("1")
    c = gemmi.Chain("A")
    r = gemmi.Residue()
    r.name = "ALA"
    r.seqid = gemmi.SeqId(1, " ")
    for name in ["N", "CA", "C", "O"]:
        a = gemmi.Atom()
        a.name = name
        a.pos = gemmi.Position(2.0, 2.0, 2.0)
        r.add_atom(a)
    c.add_residue(r)
    m.add_chain(c)
    st.add_model(m)
    return st


@pytest.fixture
def rna_structure():
    st = gemmi.Structure()
    m = gemmi.Model("1")
    c = gemmi.Chain("R")
    r = gemmi.Residue()
    r.name = "A"
    r.seqid = gemmi.SeqId(1, " ")
    for name in [
        "P",
        "OP1",
        "OP2",
        "O5'",
        "C5'",
        "C4'",
        "C3'",
        "O3'",
        "N9",
        "C8",
        "N7",
        "C5",
        "C6",
        "N6",
        "N1",
    ]:
        a = gemmi.Atom()
        a.name = name
        a.pos = gemmi.Position(2.0, 2.0, 2.0)
        r.add_atom(a)
    c.add_residue(r)
    m.add_chain(c)
    st.add_model(m)
    return st


def test_calculate_reference_gaussian(dummy_volume):
    data, voxel_size, origin = dummy_volume
    radii = np.linspace(0, 2.0, 5)
    ref = calculate_reference_gaussian(data, 0.5, radii)
    assert ref.shape == radii.shape
    assert np.allclose(ref[0], ref.max())
    assert np.all(ref <= ref[0])


def test_fibonacci_sampler_basic():
    xyzs = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    sampler = FibonacciSampler(xyzs)
    pts, valid = sampler.get_radial_points(1.0, 8)
    assert pts.shape == (2, 8, 3)
    assert valid.dtype == bool
    assert valid.all()


def test_calculate_q_scores_emdb_range(dummy_volume):
    data, voxel_size, origin = dummy_volume
    xyzs = np.array([[2.0, 2.0, 2.0]], dtype=np.float64)
    qs = calculate_q_scores_emdb(xyzs, data, voxel_size, origin, sigma=0.4)
    assert qs.shape == (1,)
    assert np.all(np.abs(qs) <= 1 + 1e-6)


def test_calculate_q_scores_emdb_for_structure(dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    st_out = calculate_q_scores_for_structure_emdb(gemmi_structure, data, voxel_size, origin)
    for atom in st_out[0][0][0]:
        assert -1 <= atom.occ <= 1


def test_calculate_q_scores_emdb_workers_consistent(dummy_volume):
    data, voxel_size, origin = dummy_volume
    xyzs = np.tile([2.0, 2.0, 2.0], (12, 1)).astype(np.float64)
    q_serial = calculate_q_scores_emdb(xyzs, data, voxel_size, origin, workers=1)
    q_parallel = calculate_q_scores_emdb(xyzs, data, voxel_size, origin, workers=2)

    assert np.allclose(q_serial, q_parallel, atol=1e-6)


def test_calculate_q_scores_chimerax_range(dummy_volume):
    data, voxel_size, origin = dummy_volume
    xyzs = np.array([[2.0, 2.0, 2.0]], dtype=np.float64)
    qs = calculate_q_scores_chimerax(xyzs, data, voxel_size, origin, sigma=0.6)
    assert qs.shape == (1,)
    assert np.all(np.abs(qs) <= 1 + 1e-6)


def test_calculate_q_scores_chimerax_for_structure(dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    st_out = calculate_q_scores_for_structure_chimerax(gemmi_structure, data, voxel_size, origin)
    for atom in st_out[0][0][0]:
        assert -1 <= atom.occ <= 1


def test_calculate_q_scores_chimerax_workers_consistent(dummy_volume):
    data, voxel_size, origin = dummy_volume
    xyzs = np.tile([2.0, 2.0, 2.0], (12, 1)).astype(np.float64)
    q_serial = calculate_q_scores_chimerax(xyzs, data, voxel_size, origin, workers=1)
    q_parallel = calculate_q_scores_chimerax(xyzs, data, voxel_size, origin, workers=2)
    assert np.allclose(q_serial, q_parallel, atol=1e-6)


def test_get_aggregate_q_scores_returns_dataframes(dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    st_out = calculate_q_scores_for_structure_emdb(gemmi_structure, data, voxel_size, origin)
    res, chain = get_aggregate_q_scores(st_out)
    assert isinstance(res, pd.DataFrame)
    assert isinstance(chain, pd.DataFrame)


def test_get_aggregate_q_scores_columns(dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    st_out = calculate_q_scores_for_structure_emdb(gemmi_structure, data, voxel_size, origin)
    res, chain = get_aggregate_q_scores(st_out)
    for col in (
        "chain",
        "seqid",
        "name",
        "qscore",
        "qscore_backbone",
        "qscore_sidechain",
    ):
        assert col in res.columns
    assert "chain" in chain.columns and "qscore" in chain.columns


def test_na_backbone_split(dummy_volume, rna_structure):
    data, voxel_size, origin = dummy_volume
    st_out = calculate_q_scores_for_structure_emdb(rna_structure, data, voxel_size, origin)
    res, _ = get_aggregate_q_scores(st_out)
    row = res.iloc[0]
    assert row["qscore_backbone"] is not None and not np.isnan(row["qscore_backbone"])
    assert row["qscore_sidechain"] is not None and not np.isnan(row["qscore_sidechain"])


def _write_map(path, voxel_size):
    with mrcfile.new(str(path)) as m:
        m.set_data(np.zeros((4, 5, 6), dtype=np.float32))
        m.voxel_size = voxel_size


def test_load_volume_isotropic_within_tolerance(tmp_path):
    _write_map(tmp_path / "a.mrc", (1.5, 1.505, 1.51))
    _, voxel_size, _ = load_volume(str(tmp_path / "a.mrc"))
    assert voxel_size == pytest.approx(1.505, abs=1e-3)


def test_load_volume_anisotropic_raises(tmp_path):
    _write_map(tmp_path / "a.mrc", (1.5, 2.0, 2.5))
    with pytest.raises(ValueError, match="anisotropic"):
        load_volume(str(tmp_path / "a.mrc"))
    _, voxel_size, _ = load_volume(str(tmp_path / "a.mrc"), voxel_tolerance=1.0)
    assert voxel_size == pytest.approx(2.0)


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_empty_xyzs_returns_empty(fn, dummy_volume):
    data, voxel_size, origin = dummy_volume
    qs = fn(np.zeros((0, 3)), data, voxel_size, origin)
    assert qs.shape == (0,)


def test_empty_structure_unchanged(dummy_volume):
    data, voxel_size, origin = dummy_volume
    st = gemmi.Structure()
    assert calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin) is st
    res, chain = get_aggregate_q_scores(st)
    assert res.empty and chain.empty


def test_aggregate_skips_empty_chain():
    st = gemmi.Structure()
    m = gemmi.Model("1")
    m.add_chain(gemmi.Chain("A"))
    st.add_model(m)
    res, chain = get_aggregate_q_scores(st)
    assert res.empty and chain.empty


def _gaussian_blob_map(scale=1.0, n=24):
    zz, yy, xx = np.meshgrid(*(np.arange(n, dtype=np.float64),) * 3, indexing="ij")
    c = n / 2
    blob = np.exp(-((xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2) / (2 * 0.8**2))
    return (blob * scale).astype(np.float64), np.array([[c, c, c]])


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_scores_independent_of_map_scale(fn):
    origin = np.zeros(3, dtype=np.float32)
    scores = []
    for scale in (1.0, 1e-2, 1e-4):
        data, xyz = _gaussian_blob_map(scale)
        scores.append(fn(xyz, data, 1.0, origin)[0])
    assert scores[0] > 0.8
    assert np.allclose(scores, scores[0], atol=1e-4)


@pytest.mark.parametrize("order", [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)])
def test_load_volume_axis_orders(tmp_path, order):
    zyx = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)  # (z, y, x)
    mapc, mapr, maps = order
    # file array axes are (s, r, c); each holds the spatial axis named by maps / mapr / mapc
    spatial_to_zyx_axis = {1: 2, 2: 1, 3: 0}
    arr = np.ascontiguousarray(np.transpose(zyx, [spatial_to_zyx_axis[a] for a in (maps, mapr, mapc)]))
    path = tmp_path / "a.mrc"
    with mrcfile.new(str(path)) as m:
        m.set_data(arr)
        m.header.mapc, m.header.mapr, m.header.maps = order
        m.voxel_size = 1.0
        # nstart is per file axis (c, r, s): encode the spatial axis it belongs to
        m.header.nxstart, m.header.nystart, m.header.nzstart = (10 * mapc, 10 * mapr, 10 * maps)
    data, _, origin = load_volume(str(path))
    assert np.array_equal(data, zyx)
    assert origin.tolist() == [10.0, 20.0, 30.0]  # x, y, z


def test_multi_model_scored_independently(dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    alone = calculate_q_scores_for_structure_emdb(gemmi_structure.clone(), data, voxel_size, origin)
    ref = [a.occ for a in alone[0][0][0]]

    st = gemmi_structure.clone()
    second = gemmi.Model("2")
    for chain in st[0]:
        second.add_chain(chain)
    st.add_model(second)  # identical coordinates: would collide if the models shared a neighbour search
    calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin)
    for model in st:
        assert [a.occ for a in model[0][0]] == pytest.approx(ref)

    res, chain = get_aggregate_q_scores(st)
    assert set(res["model"]) == {"1", "2"} and set(chain["model"]) == {"1", "2"}


def test_cli_writes_outputs_when_pdb_impossible(tmp_path, dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    gemmi_structure[0][0].name = "LONGID"
    out = tmp_path / "out"
    out.mkdir()
    (out / "structure_with_qscore.pdb").write_text("stale output of an earlier run\n")
    main([*_write_inputs(tmp_path, gemmi_structure, data, voxel_size), "--output-dir", str(out)])
    assert (out / "structure_with_qscore.cif").exists()
    assert (out / "qscores_per_residue.csv").exists()
    assert (out / "qscores_per_chain.csv").exists()
    assert not (out / "structure_with_qscore.pdb").exists()


FRAGMENT = Path(__file__).with_name("data") / "6n4b_fragment.npz"


@pytest.fixture
def fragment():
    """Four residues of 6N4B in a crop of EMD-0339; see tests/data/make_reference_fixture.py."""
    return dict(np.load(FRAGMENT))


def test_matches_wwpdb_reference(fragment):
    f = fragment
    q = calculate_q_scores_emdb(f["xyz"], f["map"], float(f["voxel_size"]), f["origin"])
    per_residue = [q[f["scored"] & (f["residue"] == n)].mean() for n in f["residues"]]
    # The validation XML rounds to 3 decimals; the full benchmark agrees to a mean absolute error of 0.0005.
    assert per_residue == pytest.approx(f["wwpdb_q"], abs=1e-3)


@pytest.mark.parametrize("fn, key", [(calculate_q_scores_emdb, "emdb_q"), (calculate_q_scores_chimerax, "chimerax_q")])
def test_reference_scores_unchanged(fragment, fn, key):
    f = fragment
    q = fn(f["xyz"], f["map"], float(f["voxel_size"]), f["origin"])
    assert q == pytest.approx(f[key], abs=1e-6)


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
@pytest.mark.parametrize("workers", [1, 3])
def test_chunking_does_not_change_scores(monkeypatch, fragment, fn, workers):
    f = fragment
    args = (f["xyz"], f["map"], float(f["voxel_size"]), f["origin"])
    whole = fn(*args)
    monkeypatch.setattr(qscore_module, "_CHUNK_SIZE", 7)
    assert fn(*args, workers=workers) == pytest.approx(whole, abs=1e-12)


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.float16])
def test_load_volume_returns_float_for_any_mode(tmp_path, dtype):
    blob, xyz = _gaussian_blob_map(scale=100)
    with mrcfile.new(str(tmp_path / "m.mrc")) as m:
        m.set_data(blob.astype(dtype))
        m.voxel_size = 1.0
    data, voxel_size, origin = load_volume(str(tmp_path / "m.mrc"))
    assert data.dtype == np.float32
    assert calculate_q_scores_emdb(xyz, data, voxel_size, origin)[0] > 0.8


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_integer_map_is_not_truncated(fn):
    blob, xyz = _gaussian_blob_map(scale=100)
    origin = np.zeros(3)
    as_float = fn(xyz, np.round(blob).astype(np.float32), 1.0, origin)
    assert fn(xyz, np.round(blob).astype(np.int16), 1.0, origin) == pytest.approx(as_float, abs=1e-6)


def _masked_map():
    """Constant non-zero solvent, as in a masked map, with one resolved atom in the middle."""
    blob, xyz = _gaussian_blob_map()
    return blob - 0.37, xyz


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_flat_density_scores_zero(fn):
    data, atom = _masked_map()
    solvent = np.random.default_rng(1).uniform(4, 8, (8, 3))
    q = fn(np.vstack([atom, solvent]), data, 1.0, np.zeros(3))
    assert q[0] > 0.8
    assert np.all(q[1:] == 0)


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_flat_tolerance_does_not_touch_resolved_atoms(fn):
    data, atom = _masked_map()
    strict = fn(atom, data, 1.0, np.zeros(3), flat_tolerance=0.0)
    assert fn(atom, data, 1.0, np.zeros(3), flat_tolerance=1e-6) == pytest.approx(strict)
    # The blob is the map's only feature, so the map std is small and the atom's spread is ~30 of them.
    assert fn(atom, data, 1.0, np.zeros(3), flat_tolerance=1e3)[0] == 0


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_negative_flat_tolerance_raises(fn, dummy_volume):
    data, voxel_size, origin = dummy_volume
    with pytest.raises(ValueError, match="flat_tolerance"):
        fn(np.array([[2.0, 2.0, 2.0]]), data, voxel_size, origin, flat_tolerance=-1.0)


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_constant_map_scores_zero(fn):
    data = np.full((12, 12, 12), -0.37)
    q = fn(np.random.default_rng(0).uniform(3, 8, (5, 3)), data, 1.0, np.zeros(3), flat_tolerance=0.0)
    assert np.all(q == 0)


@pytest.mark.parametrize("fn", [calculate_q_scores_emdb, calculate_q_scores_chimerax])
def test_warns_about_atoms_outside_map(fn, dummy_volume, caplog):
    data, voxel_size, origin = dummy_volume
    with caplog.at_level(logging.WARNING, logger="qscore.qscore"):
        fn(np.array([[2.0, 2.0, 2.0], [50.0, 2.0, 2.0]]), data, voxel_size, origin)
    assert "1 of 2 atoms lie outside the map" in caplog.text


def test_structure_scoring_computes_map_stats_once(monkeypatch, dummy_volume, gemmi_structure):
    data, voxel_size, origin = dummy_volume
    st = gemmi_structure
    for name in ("2", "3"):
        model = gemmi.Model(name)
        model.add_chain(st[0][0])
        st.add_model(model)
    calls = []
    real = qscore_module._map_stats
    monkeypatch.setattr(qscore_module, "_map_stats", lambda d: calls.append(1) or real(d))
    calculate_q_scores_for_structure_chimerax(st, data, voxel_size, origin)
    assert len(calls) == 1


def _write_inputs(tmp_path, st, data, voxel_size):
    st.setup_entities()
    st.make_mmcif_document().write_file(str(tmp_path / "in.cif"))
    with mrcfile.new(str(tmp_path / "m.mrc")) as m:
        m.set_data(data)
        m.voxel_size = voxel_size
    return [str(tmp_path / "in.cif"), str(tmp_path / "m.mrc")]


def test_cli_keeps_first_alternate_conformation(tmp_path, dummy_volume, gemmi_structure):
    data, voxel_size, _ = dummy_volume
    residue = gemmi_structure[0][0][0]
    for atom in residue:
        atom.altloc, atom.occ = "A", 0.5
    for name in ("N", "CA", "C", "O"):
        atom = gemmi.Atom()
        atom.name, atom.altloc, atom.occ = name, "B", 0.5
        atom.pos = gemmi.Position(3.0, 3.0, 3.0)
        residue.add_atom(atom)
    out = tmp_path / "out"
    main([*_write_inputs(tmp_path, gemmi_structure, data, voxel_size), "--output-dir", str(out)])
    result = gemmi.read_structure(str(out / "structure_with_qscore.cif"))
    assert [atom.pos.x for atom in result[0][0][0]] == [2.0] * 4


@pytest.mark.parametrize("value", ["0", "1e-3"])
def test_cli_flat_tolerance_flag(tmp_path, dummy_volume, gemmi_structure, value):
    data, voxel_size, _ = dummy_volume
    out = tmp_path / "out"
    main(
        [
            *_write_inputs(tmp_path, gemmi_structure, data, voxel_size),
            "--output-dir",
            str(out),
            "--flat-tolerance",
            value,
        ]
    )
    assert (out / "qscores_per_residue.csv").exists()


def test_cli_rejects_negative_flat_tolerance(capsys):
    with pytest.raises(SystemExit):
        main(["model.cif", "map.mrc", "--flat-tolerance", "-1"])
    assert "must be >= 0" in capsys.readouterr().err


TIE = 1e-12


def _kmeans_oracle(points, seeds, iterations):
    """
    Spherical k-means written out one atom and one point at a time.

    ``> best + TIE`` keeps the first of tied candidates, including ties that rounding would otherwise
    break arbitrarily.
    """
    centroids = [points[s].copy() for s in seeds]
    labels = [0] * len(points)
    for _ in range(iterations):
        converged = True
        clusters = [[] for _ in centroids]
        for p, point in enumerate(points):
            best, best_j = -np.inf, 0
            for j, c in enumerate(centroids):
                sim = float(point @ c)
                if sim > best + TIE:
                    best, best_j = sim, j
            if labels[p] != best_j:
                converged = False
                labels[p] = best_j
            clusters[best_j].append(point)
        for j, cluster in enumerate(clusters):
            if cluster:
                total = np.sum(cluster, axis=0)
                centroids[j] = total / np.linalg.norm(total)
        if converged:
            break
    closest = []
    for j, c in enumerate(centroids):
        best, best_p = -np.inf, 0
        for p, point in enumerate(points):
            if labels[p] == j and float(point @ c) > best + TIE:
                best, best_p = float(point @ c), p
        closest.append(best_p)
    return closest


@pytest.mark.parametrize("iterations", [1, 2, 5, 20])
def test_spherical_kmeans_matches_reference_algorithm(iterations):
    dirs = qscore_module._bauer_sphere_dirs(128)
    rng = np.random.default_rng(iterations)
    own = rng.random((40, 128)) < rng.uniform(0.1, 1.0, (40, 1))
    own[:, :9] = True
    own_first = np.argsort(~own, axis=1, kind="stable")
    seeds = np.array([own_first[g, rng.choice(own[g].sum(), 8, replace=False)] for g in range(len(own))])
    got = qscore_module._spherical_kmeans(dirs, own, seeds, iterations, own_first[:, 0])
    for g in range(len(own)):
        cand = np.nonzero(own[g])[0]  # the reference sees only the atom's own candidates, in order
        local_seeds = [int(np.nonzero(cand == s)[0][0]) for s in seeds[g]]
        assert got[g].tolist() == cand[_kmeans_oracle(dirs[cand], local_seeds, iterations)].tolist()


def test_clustering_spreads_points_and_changes_scores(fragment):
    f = fragment
    args = (f["xyz"], f["map"], float(f["voxel_size"]), f["origin"])
    seeds_only = calculate_q_scores_chimerax(*args)
    clustered = calculate_q_scores_chimerax(*args, clustering_iterations=5)
    assert np.all(np.abs(clustered) <= 1) and not np.allclose(clustered, seeds_only)
    with pytest.raises(ValueError, match="clustering_iterations"):
        calculate_q_scores_chimerax(*args, clustering_iterations=-1)


def test_coincident_atoms_first_one_owns_the_shell():
    blob, xyz = _gaussian_blob_map()
    q = calculate_q_scores_chimerax(np.vstack([xyz, xyz]), blob, 1.0, np.zeros(3))
    assert q[0] > 0.8 and q[1] == 0


def test_cli_clustering_iterations_flag(tmp_path, dummy_volume, gemmi_structure, capsys):
    data, voxel_size, _ = dummy_volume
    inputs = _write_inputs(tmp_path, gemmi_structure, data, voxel_size)
    main([*inputs, "--mode", "chimerax", "--clustering-iterations", "5", "--output-dir", str(tmp_path / "out")])
    assert (tmp_path / "out" / "qscores_per_residue.csv").exists()
    with pytest.raises(SystemExit):
        main([*inputs, "--mode", "chimerax", "--clustering-iterations", "-1"])
    assert "must be >= 0" in capsys.readouterr().err
