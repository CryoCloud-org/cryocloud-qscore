# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 CryoCloud

"""
cryocloud-qscore Q-score validation against wwPDB/EMDB reference values.

Computes per-residue Q-scores with cryocloud-qscore (sigma=0.4, emdb mode)
for three deposited structures and checks agreement with the Q-scores
published in the official wwPDB validation report for each entry.

Reference entries
-----------------
  6N4B  EMD-0339   3.0 Å   8 453 non-H atoms   1 124 residues
  7TZC  EMD-26205  2.45 Å  149 472 non-H atoms  18 648 residues
  7S8O  EMD-24899  2.58 Å   8 331 non-H atoms   1 102 residues

Data sources
------------
  Structures   : RCSB PDB  (deposited .cif)
  Maps         : EMDB at EBI  (official deposited map)
  Reference    : wwPDB validation XML  (per-residue Q_score attribute)

Note on XML precision
---------------------
The wwPDB validation XML stores per-residue Q-scores rounded to 3 decimal
places (±0.0005 quantisation error).  Scores are therefore compared after
rounding both sides to 3 decimal places so the metrics reflect algorithmic
accuracy rather than quantisation noise.  The raw (unrounded) MAE is also
reported; ~0.00025 of it is expected from XML rounding alone.

Pass criteria (all three entries):
  Pearson r    > 0.999
  |bias(3dp)|  < 0.001

Usage
-----
  python benchmark/run_benchmark.py [--data-dir benchmark/data] [--workers 4]

Maps are large (65–1 200 MB); they are downloaded once and cached in
--data-dir.  Pass --skip-download to use previously cached files.
"""

import argparse
import gzip
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from qscore.qscore import calculate_q_scores_for_structure_emdb, get_aggregate_q_scores, load_volume

# ---------------------------------------------------------------------------
# Entry definitions
# ---------------------------------------------------------------------------

ENTRIES = [
    {
        "pdb_id": "6N4B",
        "emdb_id": "EMD-0339",
        "emdb_num": "0339",
        "resolution_A": 3.0,
    },
    {
        "pdb_id": "7TZC",
        "emdb_id": "EMD-26205",
        "emdb_num": "26205",
        "resolution_A": 2.45,
    },
    {
        "pdb_id": "7S8O",
        "emdb_id": "EMD-24899",
        "emdb_num": "24899",
        "resolution_A": 2.58,
    },
]

RCSB_CIF_URL = "https://files.rcsb.org/download/{pdb_id}.cif"
RCSB_XML_URL = (
    "https://files.rcsb.org/pub/pdb/validation_reports/{mid2}/{pdb_id_lower}/{pdb_id_lower}_validation.xml.gz"
)
EMDB_MAP_URL = "https://ftp.ebi.ac.uk/pub/databases/emdb/structures/{emdb_id}/map/emd_{emdb_num}.map.gz"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _download(url: str, dest: Path, desc: str) -> None:
    print(f"  Downloading {desc} …", flush=True)
    with urllib.request.urlopen(url) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def _ensure_file(path: Path, url: str, desc: str, skip: bool) -> Path:
    if path.exists():
        return path
    if skip:
        raise FileNotFoundError(f"{path} not found and --skip-download was set.\nDownload it manually from:\n  {url}")
    _download(url, path, desc)
    return path


def _ensure_map(gz_path: Path, map_path: Path, url: str, skip: bool) -> Path:
    if map_path.exists():
        return map_path
    _ensure_file(gz_path, url, gz_path.name, skip)
    print(f"  Decompressing {gz_path.name} …", flush=True)
    with gzip.open(gz_path, "rb") as fi, open(map_path, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return map_path


def _ensure_xml(gz_path: Path, xml_path: Path, url: str, skip: bool) -> Path:
    if xml_path.exists():
        return xml_path
    _ensure_file(gz_path, url, gz_path.name, skip)
    with gzip.open(gz_path, "rb") as fi, open(xml_path, "wb") as fo:
        shutil.copyfileobj(fi, fo)
    return xml_path


def parse_validation_xml(xml_path: Path) -> tuple[float | None, pd.DataFrame]:
    """Return (overall_Q, per_residue_df) from a wwPDB validation XML."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    entry = root.find("Entry")
    overall_q = float(entry.get("Q_score")) if entry is not None and entry.get("Q_score") else None
    rows = []
    for sg in root.iter("ModelledSubgroup"):
        q = sg.get("Q_score")
        if q is None:
            continue
        rows.append(
            {
                "chain": sg.get("chain"),
                "seqid": int(sg.get("resnum")),
                "icode": (sg.get("icode") or " ").strip(),
                "resname": sg.get("resname"),
                "q_ref": float(q),
            }
        )
    return overall_q, pd.DataFrame(rows)


def run_entry(entry: dict, data_dir: Path, workers: int, skip_download: bool) -> dict:
    pdb_id = entry["pdb_id"]
    emdb_id = entry["emdb_id"]
    emdb_num = entry["emdb_num"]
    mid2 = pdb_id[1:3].lower()

    print(f"\n{'=' * 60}")
    print(f"  {pdb_id} / {emdb_id}  ({entry['resolution_A']} Å)")
    print(f"{'=' * 60}")

    # --- acquire files ---
    cif_path = _ensure_file(
        data_dir / f"{pdb_id}.cif",
        RCSB_CIF_URL.format(pdb_id=pdb_id),
        f"{pdb_id}.cif",
        skip_download,
    )
    xml_gz = data_dir / f"{pdb_id.lower()}_validation.xml.gz"
    xml_path = data_dir / f"{pdb_id.lower()}_validation.xml"
    _ensure_xml(
        xml_gz,
        xml_path,
        RCSB_XML_URL.format(mid2=mid2, pdb_id_lower=pdb_id.lower()),
        skip_download,
    )
    map_gz = data_dir / f"emd_{emdb_num}.map.gz"
    map_path = data_dir / f"emd_{emdb_num}.map"
    _ensure_map(
        map_gz,
        map_path,
        EMDB_MAP_URL.format(emdb_id=emdb_id, emdb_num=emdb_num),
        skip_download,
    )

    # --- load structure ---
    st = gemmi.read_structure(str(cif_path))
    st.remove_waters()
    st.remove_hydrogens()
    st.remove_alternative_conformations()
    n_atoms = st[0].count_atom_sites()
    data, voxel_size, origin = load_volume(str(map_path))
    print(f"  Atoms: {n_atoms:,}   Map: {data.shape}  voxel {voxel_size:.3f} Å")

    # --- parse wwPDB validation reference ---
    overall_q, df_ref = parse_validation_xml(xml_path)
    print(f"  wwPDB overall Q: {overall_q}   residues with Q: {len(df_ref):,}")

    # --- compute Q-scores with cryocloud-qscore (sigma=0.4, wwPDB convention) ---
    print(f"  Computing Q-scores (sigma=0.4, {workers} worker(s)) …", flush=True)
    calculate_q_scores_for_structure_emdb(st, data, voxel_size, origin, sigma=0.4, workers=workers, progress=True)
    df_res, _ = get_aggregate_q_scores(st)
    df_res["icode"] = df_res["icode"].fillna("").str.strip()

    # --- compare against wwPDB reference ---
    # The XML stores per-residue Q-scores to 3 decimal places; round both sides
    # to the same precision so the metrics reflect algorithmic accuracy rather
    # than XML quantisation noise (which alone contributes ~0.00025 MAE).
    merged = df_res.merge(df_ref, on=["chain", "seqid", "icode"], how="inner")
    q_cryocloud = merged["qscore"].round(3)
    q_ref = merged["q_ref"]  # already at 3 dp in the XML
    diff = q_cryocloud - q_ref
    diff_raw = merged["qscore"] - q_ref
    r = float(np.corrcoef(merged["qscore"], q_ref)[0, 1])
    mae_raw = float(np.mean(np.abs(diff_raw)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(diff.mean())

    result = {
        "pdb_id": pdb_id,
        "emdb_id": emdb_id,
        "resolution_A": entry["resolution_A"],
        "n_atoms": n_atoms,
        "n_residues": len(merged),
        "wwpdb_mean_q": round(q_ref.mean(), 4),
        "cryocloud_mean_q": round(merged["qscore"].mean(), 4),
        "pearson_r": round(r, 4),
        "mae_raw": round(mae_raw, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "pass": r > 0.999 and abs(bias) < 0.001,
    }

    print(f"  wwPDB mean Q: {result['wwpdb_mean_q']:.4f}   cryocloud: {result['cryocloud_mean_q']:.4f}")
    print(
        f"  Pearson r={r:.4f}   MAE(raw)={mae_raw:.4f}   MAE(3dp)={mae:.4f}   "
        f"bias={bias:+.4f}   {'PASS ✓' if result['pass'] else 'FAIL ✗'}"
    )
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "data",
        help="Directory for cached structures, maps, and validation XMLs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU threads for Q-score calculation (default: 4).",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not attempt to download missing files; raise instead.",
    )
    parser.add_argument(
        "--entries",
        nargs="*",
        metavar="PDB_ID",
        help="Restrict to specific entries, e.g. --entries 6N4B 7S8O.",
    )
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)

    entries = ENTRIES
    if args.entries:
        ids = {e.upper() for e in args.entries}
        entries = [e for e in ENTRIES if e["pdb_id"] in ids]
        if not entries:
            parser.error(f"No matching entries for {args.entries}. Valid IDs: {[e['pdb_id'] for e in ENTRIES]}")

    results = []
    for entry in entries:
        results.append(run_entry(entry, args.data_dir, args.workers, args.skip_download))

    # --- summary table ---
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")
    header = (
        f"{'PDB':6}  {'EMDB':10}  {'Res':5}  {'N_res':>7}  "
        f"{'wwPDB_Q':>7}  {'cryo_Q':>6}  {'r':>6}  "
        f"{'MAE(raw)':>8}  {'MAE(3dp)':>8}  {'bias(3dp)':>9}  {'status':>6}"
    )
    print(header)
    print("-" * len(header))
    all_pass = True
    for res in results:
        status = "PASS ✓" if res["pass"] else "FAIL ✗"
        if not res["pass"]:
            all_pass = False
        print(
            f"{res['pdb_id']:6}  {res['emdb_id']:10}  {res['resolution_A']:5.2f}  "
            f"{res['n_residues']:>7,}  {res['wwpdb_mean_q']:>7.4f}  {res['cryocloud_mean_q']:>6.4f}  "
            f"{res['pearson_r']:>6.4f}  {res['mae_raw']:>8.4f}  {res['mae']:>8.4f}  "
            f"{res['bias']:>+9.4f}  {status:>6}"
        )

    print()
    print("wwPDB_Q   = mean per-residue Q-score from the wwPDB validation report")
    print("cryo_Q    = mean per-residue Q-score from cryocloud-qscore (sigma=0.4)")
    print("MAE(raw)  = mean absolute error at full precision; ~0.00025 expected from XML rounding alone")
    print("MAE(3dp)  = mean absolute error after rounding both values to 3 decimal places")
    print("bias(3dp) = mean signed error at 3 dp  (positive = cryocloud slightly higher)")
    print()
    if all_pass:
        print("All entries PASSED  (r > 0.999, |bias(3dp)| < 0.001)")
    else:
        print("One or more entries FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
