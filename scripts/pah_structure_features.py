#!/usr/bin/env python
"""Build PAH residue features from the RCSB 1J8U biological assembly."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO
from Bio.PDB.SASA import ShrakeRupley
from Bio.SeqUtils import seq1
from scipy.stats import spearmanr

if __package__:
    from .variant_analysis import bootstrap_spearman_ci, ppml_allele_severity_table
else:
    from variant_analysis import bootstrap_spearman_ci, ppml_allele_severity_table


ROOT = Path(__file__).resolve().parents[1]
VARIANT_DIR = ROOT / "processed" / "variant_evidence"
STRUCTURE_URL = "https://files.rcsb.org/download/1J8U-assembly1.cif.gz"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/P00439.json"
PDB_URL = "https://www.rcsb.org/structure/1J8U"
UNIPROT_ACT_DOMAIN = {"name": "ACT domain (UniProt)", "start": 36, "end": 114}
CATALYTIC_DOMAIN = {
    "name": "Catalytic domain (PDB 1J8U)",
    "start": 118,
    "end": 424,
}

MAX_ACCESSIBILITY = {
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167,
    "Q": 225, "E": 223, "G": 104, "H": 224, "I": 197,
    "L": 201, "K": 236, "M": 224, "F": 240, "P": 159,
    "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174,
}


def build_position_bins(
    variants: pd.DataFrame,
    *,
    protein_length: int = 452,
) -> pd.DataFrame:
    required = {"position", "clinical_significance", "variant_name"}
    if not required.issubset(variants.columns):
        raise ValueError(f"Variant table is missing columns: {sorted(required - set(variants.columns))}")
    pathogenic_like = variants[
        variants["clinical_significance"].isin(
            {"Pathogenic", "Likely pathogenic", "Pathogenic/Likely pathogenic"}
        )
    ].copy()
    pathogenic_like["position"] = pd.to_numeric(
        pathogenic_like["position"],
        errors="coerce",
    )
    pathogenic_like = pathogenic_like.dropna(subset=["position"])
    pathogenic_like["position"] = pathogenic_like["position"].astype(int)
    if not pathogenic_like["position"].between(1, protein_length).all():
        raise ValueError("A PAH missense variant position is outside the protein sequence.")
    if "clinvar_allele_id" in pathogenic_like.columns:
        pathogenic_like = pathogenic_like.drop_duplicates("clinvar_allele_id")
    pathogenic_like["bin_start"] = (
        (pathogenic_like["position"] - 1) // 10
    ) * 10 + 1
    records = []
    for bin_start, group in pathogenic_like.groupby("bin_start", sort=True):
        bin_end = min(int(bin_start) + 9, protein_length)
        bin_center = (int(bin_start) + bin_end) / 2
        representative = group.iloc[
            (group["position"] - bin_center).abs().argmin()
        ]
        records.append(
            {
                "bin_start": int(bin_start),
                "bin_end": bin_end,
                "bin_center": bin_center,
                "variant_count": int(len(group)),
                "representative_variant_name": str(
                    representative["variant_name"]
                ),
                "representative_position": int(representative["position"]),
            }
        )
    return pd.DataFrame(records)


def download_assembly(path: Path) -> None:
    request = Request(
        STRUCTURE_URL,
        headers={"User-Agent": "PKU-multi-organ-dashboard/1.0"},
    )
    with urlopen(request, timeout=60) as response:
        content = gzip.decompress(response.read())
    if not content.startswith(b"data_"):
        raise ValueError("RCSB did not return a valid 1J8U assembly mmCIF file.")
    path.write_bytes(content)


def extract_residue_features(
    mmcif_path: Path,
    *,
    chain_id: str = "A",
    n_points: int = 960,
) -> pd.DataFrame:
    structure = MMCIFParser(QUIET=True).get_structure("PAH_1J8U", str(mmcif_path))
    model = structure[0]
    if chain_id not in model:
        raise ValueError(f"PAH chain {chain_id!r} is missing from the assembly.")
    chain = model[chain_id]

    iron_atoms = [
        atom for atom in chain.get_atoms()
        if atom.element.strip().upper() == "FE"
    ]
    if len(iron_atoms) != 1:
        raise ValueError(
            f"Expected one active-site iron in chain {chain_id}; found {len(iron_atoms)}."
        )
    if not any(residue.resname == "H4B" for residue in chain):
        raise ValueError(f"BH4 (H4B) is missing from PAH chain {chain_id}.")

    ShrakeRupley(probe_radius=1.4, n_points=n_points).compute(
        model,
        level="R",
    )
    iron_coordinate = iron_atoms[0].coord
    records = []
    for residue in chain:
        if residue.id[0] != " " or "CA" not in residue:
            continue
        one_letter = seq1(residue.resname)
        if one_letter not in MAX_ACCESSIBILITY:
            continue
        heavy_atoms = [
            atom for atom in residue
            if atom.element.strip().upper() not in {"H", "D"}
        ]
        if not heavy_atoms:
            continue
        distance = min(
            float(np.linalg.norm(atom.coord - iron_coordinate))
            for atom in heavy_atoms
        )
        relative_sasa = float(residue.sasa) / MAX_ACCESSIBILITY[one_letter]
        ca = residue["CA"].coord
        records.append(
            {
                "position": int(residue.id[1]),
                "residue_name": one_letter,
                "residue_name3": residue.resname,
                "iron_distance_angstrom": distance,
                "sasa_angstrom2": float(residue.sasa),
                "relative_sasa": relative_sasa,
                "relative_sasa_percent": relative_sasa * 100.0,
                "burial_class": (
                    "buried" if relative_sasa < 0.10
                    else "partially exposed" if relative_sasa < 0.40
                    else "exposed"
                ),
                "ca_x": float(ca[0]),
                "ca_y": float(ca[1]),
                "ca_z": float(ca[2]),
            }
        )
    features = pd.DataFrame(records).sort_values("position").reset_index(drop=True)
    if features.empty or features["position"].duplicated().any():
        raise ValueError("Could not produce unique PAH residue structural features.")
    return features


def build_ppml_structure_join(
    features: pd.DataFrame,
    lookup: pd.DataFrame,
    variants: pd.DataFrame,
) -> pd.DataFrame:
    allele_severity = ppml_allele_severity_table(lookup, variants)
    allele_severity = allele_severity[allele_severity["n_records"] >= 5].copy()

    variant_positions = variants.copy()
    variant_positions["c_change"] = variant_positions["variant_name"].astype(
        str
    ).str.extract(r"(c\.[^ )|]+)", expand=False)
    position_map = (
        variant_positions.dropna(subset=["c_change", "position"])
        .groupby("c_change")
        .agg(
            position=("position", "first"),
            n_positions=("position", "nunique"),
        )
        .reset_index()
    )
    ambiguous = position_map["n_positions"].ne(1)
    if ambiguous.any():
        changes = position_map.loc[ambiguous, "c_change"].tolist()
        raise ValueError(f"c. changes map to multiple PAH positions: {changes}")

    joined = allele_severity.merge(
        position_map.drop(columns="n_positions"),
        on="c_change",
        how="left",
        validate="one_to_one",
    )
    joined["position"] = pd.to_numeric(joined["position"], errors="coerce")
    joined["position"] = joined["position"].astype("Int64")
    joined = joined.merge(
        features,
        on="position",
        how="left",
        validate="many_to_one",
    )
    return joined


def correlation_summary(
    frame: pd.DataFrame,
    feature_column: str,
) -> dict[str, int | float | list[float] | None]:
    valid = frame.dropna(
        subset=[feature_column, "mean_observed_severity"]
    )
    if len(valid) < 3 or valid[feature_column].nunique() < 2:
        return {"n": len(valid), "rho": None, "p_value": None, "ci95": None}
    result = spearmanr(
        valid[feature_column].to_numpy(dtype=float),
        valid["mean_observed_severity"].to_numpy(dtype=float),
    )
    interval = bootstrap_spearman_ci(
        valid[feature_column].to_numpy(dtype=float),
        valid["mean_observed_severity"].to_numpy(dtype=float),
    )
    return {
        "n": int(len(valid)),
        "rho": float(result.statistic),
        "p_value": float(result.pvalue),
        "ci95": list(interval) if interval is not None else None,
    }


def build_outputs(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    assembly_path = output_dir / "pah_1j8u_assembly1.cif"
    viewer_structure_path = output_dir / "pah_1j8u_assembly1.pdb"
    feature_path = output_dir / "pah_1j8u_residue_features.csv"
    joined_path = output_dir / "pah_1j8u_ppml_structural_join.csv"
    manifest_path = output_dir / "pah_1j8u_structure_manifest.json"

    if not assembly_path.exists():
        download_assembly(assembly_path)

    features = extract_residue_features(assembly_path)
    features.to_csv(feature_path, index=False)

    structure = MMCIFParser(QUIET=True).get_structure(
        "PAH_1J8U",
        str(assembly_path),
    )
    model = structure[0]
    for chain, new_id in zip(model, ("A", "B")):
        chain.id = new_id
    writer = PDBIO()
    writer.set_structure(structure)
    writer.save(str(viewer_structure_path))

    lookup_path = ROOT / "processed" / "severity" / "ppml_genotype_lookup.csv"
    variants_path = output_dir / "pah_blosum62_missense.csv"
    if not lookup_path.exists() or not variants_path.exists():
        raise FileNotFoundError(
            "Expected processed PPML lookup and PAH missense variant files."
        )
    joined = build_ppml_structure_join(
        features,
        pd.read_csv(lookup_path),
        pd.read_csv(variants_path),
    )
    joined.to_csv(joined_path, index=False)
    manifest = {
        "structure_id": "1J8U",
        "structure_title": (
            "Catalytic Domain of Human Phenylalanine Hydroxylase Fe(II) "
            "in Complex with Tetrahydrobiopterin"
        ),
        "resolution_angstrom": 1.5,
        "structure_url": PDB_URL,
        "uniprot_accession": "P00439",
        "uniprot_url": UNIPROT_URL,
        "uniprot_domain_annotations": [UNIPROT_ACT_DOMAIN],
        "structure_domain": CATALYTIC_DOMAIN,
        "chain": "A",
        "assembly": "RCSB biological assembly 1; dimer",
        "residue_count": int(len(features)),
        "position_start": int(features["position"].min()),
        "position_end": int(features["position"].max()),
        "sasa_method": (
            "Biopython Shrake-Rupley, 1.4 A probe, 960 points per atom, "
            "assembly-level; normalized to residue-specific maximum ASA"
        ),
        "ppml_alleles_minimum_n5": int(len(joined)),
        "ppml_alleles_with_structure": int(
            joined["iron_distance_angstrom"].notna().sum()
        ),
        "distance_vs_severity": correlation_summary(
            joined,
            "iron_distance_angstrom",
        ),
        "relative_sasa_vs_severity": correlation_summary(
            joined,
            "relative_sasa",
        ),
        "files": {
            "assembly_mmcif": assembly_path.name,
            "viewer_pdb": viewer_structure_path.name,
            "residue_features": feature_path.name,
            "ppml_structural_join": joined_path.name,
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=VARIANT_DIR)
    args = parser.parse_args()
    manifest = build_outputs(args.output_dir.resolve())
    print(json.dumps(manifest, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
