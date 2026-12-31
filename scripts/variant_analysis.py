"""Statistical helpers for ClinVar and PPML variant evidence."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


_C_CHANGE = re.compile(r"(c\.[^ )|]+)")
_PAIR_C_CHANGE = re.compile(r"(?<![A-Za-z0-9])c\.[^ |]+")
_PAIR_C_POSITION = re.compile(r"^c\.(\d+)")
_PAIR_P_CHANGE = re.compile(
    r"(?<![A-Za-z0-9])p\.([ACDEFGHIKLMNPQRSTVWY])(\d+)"
    r"([ACDEFGHIKLMNPQRSTVWY])"
)
_ONE_TO_THREE_AA = {
    "A": "Ala", "C": "Cys", "D": "Asp", "E": "Glu", "F": "Phe",
    "G": "Gly", "H": "His", "I": "Ile", "K": "Lys", "L": "Leu",
    "M": "Met", "N": "Asn", "P": "Pro", "Q": "Gln", "R": "Arg",
    "S": "Ser", "T": "Thr", "V": "Val", "W": "Trp", "Y": "Tyr",
}


def format_ppml_allele_pair(allele_pair: str) -> str:
    """Format the flattened PPML allele label without changing its join key."""
    components = str(allele_pair).split(" | ")
    c_changes = [value for value in components if value.startswith("c.")]
    p_changes = [
        match.groups()
        for value in components
        if (match := _PAIR_P_CHANGE.search(value))
    ]
    if not c_changes:
        label = " / ".join(
            value for value in components if not _PAIR_P_CHANGE.search(value)
        )
        if p_changes:
            protein_labels = [
                f"p.{_ONE_TO_THREE_AA[wild_type]}{position}"
                f"{_ONE_TO_THREE_AA[mutant]}"
                for wild_type, position, mutant in p_changes
            ]
            label += (
                " · unpaired protein annotation: "
                + ", ".join(protein_labels)
            )
        return label

    formatted_changes = []
    matched_proteins = set()
    for c_change in c_changes:
        position_match = _PAIR_C_POSITION.match(c_change)
        matching_protein = None
        if position_match:
            codon_position = (int(position_match.group(1)) - 1) // 3 + 1
            matching_protein = next(
                (
                    protein
                    for protein in p_changes
                    if int(protein[1]) == codon_position
                ),
                None,
            )
        if matching_protein:
            wild_type, protein_position, mutant = matching_protein
            protein_label = (
                f"p.{_ONE_TO_THREE_AA[wild_type]}{protein_position}"
                f"{_ONE_TO_THREE_AA[mutant]}"
            )
            formatted_changes.append(f"{c_change} ({protein_label})")
            matched_proteins.add(matching_protein)
        else:
            formatted_changes.append(c_change)

    unmatched = [protein for protein in p_changes if protein not in matched_proteins]
    label = " / ".join(formatted_changes)
    if unmatched:
        protein_labels = [
            f"p.{_ONE_TO_THREE_AA[wild_type]}{position}{_ONE_TO_THREE_AA[mutant]}"
            for wild_type, position, mutant in unmatched
        ]
        label += f" · unpaired protein annotation: {', '.join(protein_labels)}"
    return label


def bootstrap_auroc_ci(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Return a stratified percentile interval; require at least two records per class."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.size != scores.size:
        raise ValueError("labels and scores must be one-dimensional arrays of equal size.")
    if not np.isfinite(scores).all():
        raise ValueError("AUROC scores must all be finite.")
    if set(np.unique(labels)) != {0, 1}:
        return None

    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    if min(len(negative), len(positive)) < 2:
        return None

    rng = np.random.default_rng(seed)
    bootstrap_aucs = []
    for _ in range(resamples):
        sample = np.concatenate([
            rng.choice(negative, size=len(negative), replace=True),
            rng.choice(positive, size=len(positive), replace=True),
        ])
        bootstrap_aucs.append(roc_auc_score(labels[sample], scores[sample]))
    lower, upper = np.quantile(bootstrap_aucs, [0.025, 0.975])
    return float(lower), float(upper)


def bootstrap_spearman_ci(
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float] | None:
    """Return a paired percentile bootstrap interval for Spearman's rho."""
    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    if x_values.ndim != 1 or y_values.ndim != 1 or x_values.size != y_values.size:
        raise ValueError("x_values and y_values must be one-dimensional arrays of equal size.")
    finite = np.isfinite(x_values) & np.isfinite(y_values)
    x_values = x_values[finite]
    y_values = y_values[finite]
    if len(x_values) < 3:
        return None

    rng = np.random.default_rng(seed)
    bootstrap_correlations = []
    for _ in range(resamples):
        sample = rng.integers(0, len(x_values), size=len(x_values))
        sample_x = x_values[sample]
        sample_y = y_values[sample]
        if np.unique(sample_x).size < 2 or np.unique(sample_y).size < 2:
            continue
        correlation = spearmanr(sample_x, sample_y).statistic
        if np.isfinite(correlation):
            bootstrap_correlations.append(float(correlation))
    if len(bootstrap_correlations) < 100:
        return None
    lower, upper = np.quantile(bootstrap_correlations, [0.025, 0.975])
    return float(lower), float(upper)


def ppml_allele_severity_table(
    genotype_lookup: pd.DataFrame,
    blosum_variants: pd.DataFrame,
    *,
    homozygous_only: bool = False,
) -> pd.DataFrame:
    """Join missense BLOSUM scores to PPML alleles using exact c. notation."""
    lookup_columns = {"allele_pair", "MHP", "MPKU", "CPKU"}
    variant_columns = {
        "variant_name",
        "protein_change",
        "wild_type_aa",
        "mutant_aa",
        "blosum62_score",
    }
    if not lookup_columns.issubset(genotype_lookup.columns):
        raise ValueError(f"PPML lookup is missing columns: {sorted(lookup_columns - set(genotype_lookup.columns))}")
    if not variant_columns.issubset(blosum_variants.columns):
        raise ValueError(f"BLOSUM table is missing columns: {sorted(variant_columns - set(blosum_variants.columns))}")

    scored = blosum_variants.copy()
    scored["c_change"] = scored["variant_name"].astype(str).str.extract(_C_CHANGE)
    scored = scored.dropna(subset=["c_change", "protein_change", "blosum62_score"])
    scored = scored[scored["wild_type_aa"].astype(str).ne(scored["mutant_aa"].astype(str))]
    scores_by_c_change = {}
    for c_change, rows in scored.groupby("c_change", sort=False):
        scores = pd.to_numeric(rows["blosum62_score"], errors="coerce").dropna().unique()
        if len(scores) != 1:
            raise ValueError(f"Conflicting BLOSUM62 scores for {c_change}.")
        scores_by_c_change[c_change] = float(scores[0])

    allele_counts: dict[str, dict[str, int]] = {}
    for row in genotype_lookup.itertuples(index=False):
        c_changes = _PAIR_C_CHANGE.findall(str(row.allele_pair))
        if homozygous_only and (
            len(c_changes) != 2 or c_changes[0] != c_changes[1]
        ):
            continue
        for c_change in set(c_changes):
            if c_change not in scores_by_c_change:
                continue
            counts = allele_counts.setdefault(
                c_change, {"MHP": 0, "MPKU": 0, "CPKU": 0}
            )
            for severity in ("MHP", "MPKU", "CPKU"):
                counts[severity] += int(getattr(row, severity))

    result_rows = []
    for c_change, counts in allele_counts.items():
        n_records = sum(counts.values())
        if n_records == 0:
            continue
        mean_severity = (
            counts["MHP"] * 0
            + counts["MPKU"] * 1
            + counts["CPKU"] * 2
        ) / n_records
        result_rows.append({
            "c_change": c_change,
            "blosum62_score": scores_by_c_change[c_change],
            "mean_observed_severity": mean_severity,
            "n_records": n_records,
            "MHP": counts["MHP"],
            "MPKU": counts["MPKU"],
            "CPKU": counts["CPKU"],
        })
    return pd.DataFrame(result_rows)
