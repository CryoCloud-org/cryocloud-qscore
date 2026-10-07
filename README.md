# cryocloud-qscore

[![Tests](https://github.com/CryoCloud-org/cryocloud-qscore/actions/workflows/tests.yml/badge.svg)](https://github.com/CryoCloud-org/cryocloud-qscore/actions/workflows/tests.yml)

Per-atom Q-score calculation for cryo-EM map-to-model fit assessment.

A Q-score measures how well a single atom is resolved in a density map by comparing the observed
density profile sampled around the atom with an ideal reference Gaussian. Scores are in [-1, 1];
higher values indicate better fit (typically > 0.5 for well-resolved atoms at high resolution).

Two sampling strategies are available:

- **EMDB mode** — Fibonacci spiral sphere sampling with proximity filtering; matches the
  wwPDB/EMDB validation pipeline (Pintilie et al. 2020, sigma=0.4).
- **ChimeraX mode** — Bauer spiral + Voronoi k-means sphere sampling following the
  ChimeraX Q-score convention (sigma=0.6).

## Installation

```bash
pip install cryocloud-qscore
```

**Requirements:** Python ≥ 3.10, gemmi, mrcfile, numpy, pandas, scipy, tqdm.

## Quick start

### Python API

```python
import gemmi
from qscore import load_volume, calculate_q_scores_for_structure_emdb, get_aggregate_q_scores

st = gemmi.read_structure("model.cif")
st.remove_waters()
st.remove_hydrogens()
st.remove_alternative_conformations()

data, voxel_size, origin = load_volume("map.mrc")

st = calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin, workers=-1)

per_residue, per_chain = get_aggregate_q_scores(st)
print(per_residue.head())
```

Q-scores are written to each atom's `occ` field; `get_aggregate_q_scores` aggregates them to
per-residue and per-chain DataFrames (with a `model` column; each model is scored independently) with backbone/sidechain splits for protein and nucleic acid
residues.

### Command-line interface

```bash
calculate-qscores model.cif map.mrc --mode emdb --workers -1 --output-dir results/
```

The CLI removes waters (unless `--keep-waters`), hydrogens, and all but the first alternate
conformation before scoring. This writes:
- `results/structure_with_qscore.cif` / `.pdb` — annotated structure (Q-score in the occupancy column; the PDB format keeps only 2 decimals, so prefer the `.cif`; the PDB is skipped with a warning if the structure cannot be written in PDB format)
- `results/qscores_per_residue.csv`
- `results/qscores_per_chain.csv`

Run `calculate-qscores --help` for all options.

An atom whose sampled density is flat (standard deviation at or below `--flat-tolerance` times the
map's standard deviation, default `1e-6`) scores 0 instead of correlating floating-point round-off,
which matters for masked maps with a constant non-zero solvent value. `--flat-tolerance 0` zeroes
only exactly flat profiles.

In ChimeraX mode, an atom with more than `--points-per-shell` usable candidate points on a shell
keeps a random subset of them by default. `--clustering-iterations N` (Python:
`clustering_iterations=N`) instead runs up to N spherical k-means iterations to spread the kept points
over the shell. Expect slightly higher scores (about +0.015 mean Q at N=5 on the benchmark maps) and
roughly 4–5× the ChimeraX-mode run time.

## API reference

| Function | Description |
|---|---|
| `load_volume(filename)` | Load an MRC/CCP4 map → `(data, voxel_size, origin)` |
| `calculate_q_scores_emdb(xyzs, data, voxel_size, origin, ...)` | Per-atom Q-scores, EMDB mode |
| `calculate_q_scores_chimerax(xyzs, data, voxel_size, origin, ...)` | Per-atom Q-scores, ChimeraX mode |
| `calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin, ...)` | Annotate a `gemmi.Structure`, EMDB mode |
| `calculate_q_scores_for_structure_chimerax(st, data, voxel_size, origin, ...)` | Annotate a `gemmi.Structure`, ChimeraX mode |
| `get_aggregate_q_scores(st)` | Aggregate atom Q-scores to residue/chain DataFrames |

All `calculate_q_scores_*` functions accept a `workers` parameter (`1` for serial, the default;
`-1` to use all CPU cores) and a `flat_tolerance` parameter (default `1e-6`, see above).

## Reference

Pintilie G, et al. *Measurement of atom resolvability in cryo-EM maps with Q-scores.*
Nature Methods 17, 328–334 (2020). https://doi.org/10.1038/s41592-020-0731-1

## License

AGPL-3.0-only — see [LICENSE](LICENSE). Third-party attributions (MapQ, chimerax-qscore, both MIT)
are in [NOTICE](NOTICE).
