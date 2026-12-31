"""Prepare donor-level, covariate-adjusted expression pairs for graph detail views."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def residualize(values: pd.DataFrame, covariates: pd.DataFrame) -> np.ndarray:
    matrix = values.to_numpy(dtype=float)
    result = np.empty_like(matrix)
    for column in range(matrix.shape[1]):
        response = matrix[:, column]
        finite = np.isfinite(response)
        if finite.sum() < 3:
            result[:, column] = response
            continue
        predictors = covariates.loc[finite].to_numpy(dtype=float)
        model = LinearRegression()
        model.fit(predictors, response[finite])
        result[finite, column] = response[finite] - model.predict(predictors)
        result[~finite, column] = np.nan
    return result


_COVARIATE_COLUMNS = {
    "sex": "SEX",
    "ischemic_time": "SMTSPAX",
    "rin": "SMRIN",
    "death_circumstance": "DTHHRDY",
    "batch": "SMGEBTCH",
}


def donor_gene_pair_residuals(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    mapping: pd.DataFrame,
    gene: str,
    source_organ: str,
    target_organ: str,
) -> pd.DataFrame:
    """Return paired donor residual TPM values using the empirical graph covariates."""
    required_metadata = {
        "SAMPID",
        "organ",
        "SUBJID",
        "AGE",
        *_COVARIATE_COLUMNS.values(),
    }
    if not required_metadata.issubset(metadata.columns):
        raise ValueError(
            f"Sample metadata is missing columns: "
            f"{sorted(required_metadata - set(metadata.columns))}"
        )
    if not {"gene_symbol", "ensembl_gene_id"}.issubset(mapping.columns):
        raise ValueError("Gene mapping must include gene_symbol and ensembl_gene_id.")
    if "SAMPID" not in expression.columns:
        raise ValueError("Expression data must contain SAMPID.")
    if metadata["SAMPID"].duplicated().any():
        raise ValueError("Sample metadata must have unique SAMPID values.")
    if expression["SAMPID"].duplicated().any():
        raise ValueError("Expression data must have unique SAMPID values.")

    gene_rows = mapping[mapping["gene_symbol"].astype(str).eq(gene)]
    if "present_in_gct" in gene_rows.columns:
        gene_rows = gene_rows[gene_rows["present_in_gct"].fillna(False)]
    if gene_rows.empty:
        raise ValueError(f"No measured Ensembl mapping is available for {gene}.")
    ensembl_id = str(gene_rows.iloc[0]["ensembl_gene_id"]).split(".", 1)[0]
    expression_column = next(
        (
            column
            for column in expression.columns
            if column.startswith("expr__")
            and column.split("__", 1)[1].split(".", 1)[0] == ensembl_id
        ),
        None,
    )
    if expression_column is None:
        raise ValueError(f"No retained TPM column is available for {gene} ({ensembl_id}).")

    organs = [source_organ, target_organ]
    if source_organ == target_organ:
        raise ValueError("Source and target organs must differ.")
    sample_data = metadata.loc[
        metadata["organ"].astype(str).str.lower().isin(organs),
        ["SAMPID", "organ", "SUBJID", "AGE", *_COVARIATE_COLUMNS.values()],
    ].merge(
        expression[["SAMPID", expression_column]],
        on="SAMPID",
        how="inner",
        validate="one_to_one",
    )
    if sample_data.empty:
        raise ValueError("No matching expression samples were found for the selected organs.")
    sample_data["organ"] = sample_data["organ"].astype(str).str.lower()
    sample_data = sample_data.dropna(subset=["SUBJID"])

    donor_expression: dict[str, pd.Series] = {}
    donor_covariates: dict[str, pd.DataFrame] = {}
    for organ in organs:
        organ_data = sample_data[sample_data["organ"].eq(organ)]
        if organ_data.empty:
            raise ValueError(f"No matched samples exist for {organ}.")
        grouped = organ_data.groupby("SUBJID", sort=True)
        donor_expression[organ] = pd.to_numeric(
            grouped[expression_column].median(),
            errors="coerce",
        )
        covariates = grouped.agg(
            SEX=("SEX", "median"),
            SMTSPAX=("SMTSPAX", "median"),
            SMRIN=("SMRIN", "median"),
            DTHHRDY=("DTHHRDY", "median"),
            AGE=("AGE", "first"),
            SMGEBTCH=("SMGEBTCH", "first"),
        )
        covariates["sex"] = pd.to_numeric(covariates["SEX"], errors="coerce").fillna(0)
        covariates["ischemic_time"] = pd.to_numeric(
            covariates["SMTSPAX"], errors="coerce"
        ).fillna(covariates["SMTSPAX"].median())
        covariates["rin"] = pd.to_numeric(
            covariates["SMRIN"], errors="coerce"
        ).fillna(covariates["SMRIN"].median())
        covariates["death_circumstance"] = pd.to_numeric(
            covariates["DTHHRDY"], errors="coerce"
        ).fillna(covariates["DTHHRDY"].median())
        covariates["age_code"] = pd.Categorical(covariates["AGE"]).codes
        covariates["batch_code"] = pd.Categorical(covariates["SMGEBTCH"]).codes
        covariates["intercept"] = 1.0
        donor_covariates[organ] = covariates[
            [
                "sex",
                "ischemic_time",
                "rin",
                "death_circumstance",
                "age_code",
                "batch_code",
                "intercept",
            ]
        ]

    paired_donors = sorted(
        set(donor_expression[source_organ].index)
        & set(donor_expression[target_organ].index)
    )
    if len(paired_donors) < 3:
        raise ValueError("At least three paired donors are required for an expression scatter.")

    residual_by_organ: dict[str, np.ndarray] = {}
    raw_by_organ: dict[str, np.ndarray] = {}
    for organ in organs:
        raw = donor_expression[organ].reindex(paired_donors).to_numpy(dtype=float)
        covariates = donor_covariates[organ].reindex(paired_donors)
        finite = np.isfinite(raw)
        if finite.sum() < 3:
            raise ValueError(f"Fewer than three finite donor TPM values are available for {organ}.")
        residual = residualize(
            pd.DataFrame({expression_column: raw}),
            covariates,
        )[:, 0]
        residual_by_organ[organ] = residual
        raw_by_organ[organ] = raw

    pair_frame = pd.DataFrame({
        "donor_id": paired_donors,
        "source_residual_tpm": residual_by_organ[source_organ],
        "target_residual_tpm": residual_by_organ[target_organ],
        "source_median_tpm": raw_by_organ[source_organ],
        "target_median_tpm": raw_by_organ[target_organ],
    })
    finite_pair = np.isfinite(pair_frame["source_residual_tpm"]) & np.isfinite(
        pair_frame["target_residual_tpm"]
    )
    return pair_frame.loc[finite_pair].reset_index(drop=True)
