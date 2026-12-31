# PKU Multi-Organ Research Dashboard

Interactive Streamlit dashboard for exploring phenylketonuria (PKU) evidence
across gut microbiome data, patient-derived cell models, healthy-reference
cross-organ expression, genotype severity, and PAH variants.

## Run locally

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The prepared datasets used by the dashboard are included under `processed/`.
The app does not download data at startup.

## Dashboard sections

- Pediatric gut microbiome comparisons
- GSE294755 iPSC expression PCA
- Interactive hierarchical graph propagation
- GTEx donor-level cross-organ expression associations
- Exploratory PKU genotype-severity analysis
- PAH variant, structure, and expression views

## Interpretation

This is a research and visualization tool, not a diagnostic or treatment
system. GTEx is healthy-reference data, the gut cohort is small, and the
displayed associations and graph propagation do not establish causality or
individual clinical outcomes.
