"""Interactive Streamlit dashboard for the PKU evidence and graph project."""

from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from scripts.graph_activity import propagate_activity_seed
from scripts.empirical_graph_view import donor_gene_pair_residuals
from scripts.variant_analysis import (
    bootstrap_spearman_ci,
    format_ppml_allele_pair,
    ppml_allele_severity_table,
)
from scripts.pah_structure_features import build_position_bins


ROOT = Path(__file__).resolve().parent
TRACKS = ROOT / "processed" / "attached_tracks"
GRAPH = ROOT / "processed" / "hierarchical_graph"
EXTERNAL = ROOT / "processed" / "external"

st.set_page_config(
    page_title="PKU Multi-Organ Systems Modelling",
    page_icon=":test_tube:",
    layout="wide",
)

def two_decimal(value: object) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"

def fdr_bh(p_values: pd.Series) -> pd.Series:
    p = pd.to_numeric(p_values, errors="coerce").to_numpy(dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.minimum.accumulate(
        (ranked * len(p) / np.arange(1, len(p) + 1))[::-1]
    )[::-1]
    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1.0)
    return pd.Series(result, index=p_values.index)

def evidence_card(dataset: str, method: str) -> None:
    """Render a compact, collapsible data-source and methods card."""
    with st.expander("Data sources & methods", expanded=False):
        st.markdown(
            f"""
            <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
              <p><b>Dataset:</b> {dataset}</p>
              <p><b>Machine learning / analysis:</b> {method}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #eef8ff 0%, #f7fbff 55%, #edf7ff 100%); }
    [data-testid="stAppViewContainer"] { background: transparent; }
    [data-testid="stHeader"] { background: rgba(238, 248, 255, 0.75); }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #c9dcef;
        border-radius: 16px;
        padding: 14px;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.06);
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #ececf4;
        border-radius: 16px;
        padding: 14px;
        box-shadow: 0 4px 16px rgba(78, 69, 130, 0.08);
    }
    .hero {
        background: #18324a;
        color: white;
        padding: 24px 28px;
        border-radius: 20px;
        margin-bottom: 18px;
    }
    .hero h1 { color: white; margin-bottom: 4px; }
    .hero p { color: #f5f3ff; margin: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>PKU Multi-Organ Systems Modelling</h1>
      <p>PAH variants | Protein structure | Genotype–severity patterns | Cross-organ gene coupling | Organ-level gene networks</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "Overview",
    "Gut microbiome",
    "GSE294755 iPSC validation",
    "Hierarchical graph",
    "GTEx empirical graph",
    "PKU severity classifier",
    "PAH variants",
])

with tabs[0]:
    st.subheader("Project snapshot")
    evidence_rows = [
        ("Pediatric gut 16S", "Homo sapiens", "stool", "9"),
        ("GSE294755 iPSC", "Homo sapiens", "cultured iPSC", "19"),
        ("GSE148349", "mouse/human", "liver/cell", "40"),
        ("GTEx v11", "Homo sapiens", "liver/brain/gut/kidney", "117 donors"),
        ("ClinVar PAH", "Homo sapiens", "PAH variants", "1,729"),
        ("Biopython BLOSUM62", "Homo sapiens", "PAH missense substitutions", "789 parseable"),
    ]
    for track, species, tissue, n in evidence_rows:
        st.markdown(
            f"""
            <div style="border:1px solid #cbd5e1;border-radius:14px;padding:12px;margin-bottom:8px;background:white;">
              <b>{track}</b><br>
              <span>{species} · {tissue} · n={n}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### External resources used")
    st.markdown(
        "- [GTEx v11](https://gtexportal.org/home/datasets) — healthy-tissue "
        "expression and donor/sample annotations.\n"
        "- [NCBI GEO](https://www.ncbi.nlm.nih.gov/geo/) / "
        "[SRA](https://www.ncbi.nlm.nih.gov/sra) — GSE294755, GSE148349 and "
        "PRJNA1161376 study data.\n"
        "- [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) — PAH variant "
        "annotations and clinical classifications.\n"
        "- [BLOSUM62](https://biopython.org/docs/latest/api/Bio.Align.substitution_matrices.html) "
        "via Biopython — missense substitution scores.\n"
        "- [RCSB PDB 1J8U](https://www.rcsb.org/structure/1J8U) — PAH catalytic-domain "
        "structure with Fe and BH4 for the linked 3D viewer and structural features.\n"
        "- [UniProtKB P00439](https://www.uniprot.org/uniprotkb/P00439/entry) — "
        "PAH ACT-domain annotation (residues 36–114)."
    )

with tabs[1]:
    st.subheader("Pediatric gut 16S - 9 stool samples")
    evidence_card(
        "PRJNA1161376 pediatric stool 16S (5 PKU, 4 control)",
        "Relative-abundance normalization, Shannon diversity, PERMANOVA and genus-level tests",
    )
    with st.expander("What am I looking at?"):
        st.markdown(
            """
            This tab compares bacteria in stool from **5 children with PKU and 4 controls**.

            - **PCoA:** each dot is one stool sample. Points that overlap mean the bacterial communities looked similar.
            - **Shannon p-value:** whether bacterial diversity differed. A p-value above 0.05 is not enough to claim a difference.
            - **PERMANOVA p-value:** whether the overall bacterial community differed.
            - **q-value:** the same idea as a p-value, after accounting for testing many bacteria.

            The study is too small to prove that PKU changes the microbiome.
            """
        )
    genus_path = TRACKS / "gut_pediatric_genus_tests.csv"
    pcoa_path = TRACKS / "gut_pediatric_pcoa.csv"
    audit_path = TRACKS / "attached_track_audit.csv"

    if genus_path.exists():
        genus = pd.read_csv(genus_path)
        pcoa = pd.read_csv(pcoa_path)
        gut_audit = pd.read_csv(audit_path)
        gut_audit = gut_audit[gut_audit["dataset"] == "pediatric gut"].iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Shannon p", f"{float(gut_audit['shannon_p_value']):.2f}")
        c2.metric("PERMANOVA p", f"{float(gut_audit['permanova_p_value']):.2f}")
        c3.metric("Null-risk sample size", "9")

        left, right = st.columns([1.25, 1])
        with left:
            fig = px.scatter(
                pcoa,
                x="PCoA1",
                y="PCoA2",
                color="group",
                symbol="group",
                hover_data=["sample_accession"],
                title="Bray-Curtis PCoA",
                color_discrete_map={"PKU": "#db2777", "control": "#2563eb"},
            )
            fig.update_traces(marker=dict(size=13, line=dict(width=1, color="white")))
            fig.update_layout(height=430, plot_bgcolor="#fafafa")
            st.plotly_chart(fig, use_container_width=True)

        top_n = st.slider("Bar chart genera", 5, min(30, len(genus)), 10, key="gut_bar")
        bar = genus.head(top_n).sort_values("median_clr_difference_pku_minus_control")
        fig = px.bar(
            bar,
            x="median_clr_difference_pku_minus_control",
            y="genus",
            orientation="h",
            color="median_clr_difference_pku_minus_control",
            color_continuous_scale="RdBu",
            title="PKU minus control median CLR difference",
        )
        st.plotly_chart(fig, use_container_width=True)
        selected_genus = st.selectbox(
            "Gut genus",
            sorted(
                [
                    value for value in genus["genus"].dropna().astype(str).unique()
                    if not re.match(r"^(?:\d|[a-z]{1,2}_?\d|[A-Z]{1,3}\d+[A-Z]*_?D?)$", value)
                    and value not in {"cc_115", "ph2", "WAL_1855D", "RFN20", "BF311", "SMB53", "YRC22", "CF231", "1-68", "rc4-4", "5-7N15"}
                ],
                key=lambda value: value.lower(),
            ),
            key="gut_genus_results",
        )
        genus_detail = genus[genus["genus"].astype(str).eq(selected_genus)]
        detail = genus_detail.iloc[0]
        st.markdown(
            f"""
            <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
              <h4>{detail['genus']}</h4>
              <p><b>Median CLR difference:</b> {two_decimal(detail.get('median_clr_difference_pku_minus_control'))}</p>
              <p><b>Mean relative abundance:</b> {two_decimal(detail.get('mean_relative_abundance'))}</p>
              <p><b>p-value:</b> {two_decimal(detail.get('p_value'))}</p>
              <p><b>q-value:</b> {two_decimal(detail.get('q_value'))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Run scripts/preprocess_attached_tracks.py first.")

with tabs[2]:
    st.subheader("GSE294755 iPSC line-level validation")
    evidence_card(
        "GSE294755 cultured iPSC arrays (19 arrays: 9 matched low/high line pairs and 1 low-Phe-only line)",
        "Unsupervised PCA by Phe condition and cell line; no paired differential-expression test",
    )
    labels_path = EXTERNAL / "gse294755_sample_labels.csv"

    if labels_path.exists():
        labels = pd.read_csv(labels_path)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", len(labels))
        c2.metric("Carrier", int((labels["slc7a5_group"] == "carrier").sum()))
        c3.metric("Noncarrier", int((labels["slc7a5_group"] == "noncarrier").sum()))
        c4.metric("Inferred line groups", labels["line_id"].nunique())

    if labels_path.exists():
        expression_path = EXTERNAL / "gse294755_expression.parquet"
        if expression_path.exists():
            expression = pd.read_parquet(expression_path)
            sample_columns = [column for column in expression.columns if column.startswith("expr__GSM")]
            X = expression[sample_columns].T
            X.index = [column.removeprefix("expr__") for column in X.index]
            labels_indexed = labels.set_index("gsm")
            X = X.loc[labels_indexed.index]
            numeric_x = X.to_numpy(dtype=float)
            finite_columns = np.isfinite(numeric_x).all(axis=0)
            numeric_x = numeric_x[:, finite_columns]
            numeric_x = (numeric_x - numeric_x.mean(axis=0)) / np.where(numeric_x.std(axis=0) > 0, numeric_x.std(axis=0), 1)
            pca_model = PCA(n_components=2, random_state=42)
            pcs = pca_model.fit_transform(numeric_x)
            pca = pd.DataFrame(pcs, columns=["PC1", "PC2"])
            pca["gsm"] = X.index
            pca = pca.merge(labels_indexed.reset_index()[["gsm", "phe_condition", "slc7a5_group", "line_id"]], on="gsm")
            fig = px.scatter(
                pca,
                x="PC1",
                y="PC2",
                color="phe_condition",
                symbol="line_id",
                hover_data=["gsm", "slc7a5_group"],
                title="GSE294755 PCA",
                color_discrete_map={"low_Phe": "#2563eb", "high_Phe": "#db2777"},
            )
            fig.update_layout(height=430)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(
                f"""
                <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                  <h4>PCA summary</h4>
                  <p><b>PC1 variance:</b> {float(pca_model.explained_variance_ratio_[0]):.2f}</p>
                  <p><b>PC2 variance:</b> {float(pca_model.explained_variance_ratio_[1]):.2f}</p>
                  <p><b>Lowest PC1:</b> {pca.sort_values('PC1').iloc[0]['gsm']} ({pca.sort_values('PC1').iloc[0]['phe_condition']})</p>
                  <p><b>Highest PC1:</b> {pca.sort_values('PC1', ascending=False).iloc[0]['gsm']} ({pca.sort_values('PC1', ascending=False).iloc[0]['phe_condition']})</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tabs[3]:
    st.subheader("Hierarchical graph propagation")
    evidence_card(
        "GTEx v11 healthy tissue + curated organ-gene/pathway graph",
        "Fixed-baseline two-layer propagation from the liver PAH residual-activity slider",
    )
    with st.expander("How to read the graph"):
        st.markdown(
            """
            The graph connects organs, genes, pathways and stool bacteria.

            - **Node:** a gene, pathway, organ or bacterium.
            - **Line:** an association; it does not prove cause and effect.
            - **Layer 1:** intra-organ gene/pathway and organ/gut-bacteria propagation.
            - **Layer 2:** same-gene propagation from one organ to another.
            - **Red edge:** inhibitory sign in the illustrative graph.
            - **Blue edge:** activating/positive association.
            """
        )
    ranking_path = GRAPH / "hierarchical_graph_node_ranking.csv"
    edges_path = GRAPH / "hierarchical_graph_edges.csv"
    if ranking_path.exists():
        ranking = pd.read_csv(ranking_path)
        st.markdown("### Two-layer graph propagation")
        st.caption(
            "Set an illustrative PAH residual-activity seed and propagate it through "
            "the intra-organ and inter-organ graph layers."
        )
        pah_residual_percent = st.slider(
            "PAH residual activity (%)",
            min_value=0,
            max_value=100,
            value=100,
            step=1,
            key="graph_pah_residual_activity",
            help="Illustrative enzyme-activity seed from 0% to 100%; not an individual clinical estimate.",
        )
        pah_activity = pah_residual_percent / 100.0
        selected_layers = st.multiselect(
            "Graph layers",
            ["1 - intra-organ", "2 - inter-organ"],
            default=["1 - intra-organ", "2 - inter-organ"],
        )
        selected_node_types = st.multiselect(
            "Node types",
            ["organ", "gene", "pathway", "genus"],
            default=["organ", "gene", "pathway"],
        )
        all_graph_nodes = pd.read_csv(GRAPH / "hierarchical_graph_nodes.csv")
        all_graph_edges = pd.read_csv(edges_path)
        allowed_layers = {layer.split(" - ")[0] for layer in selected_layers}
        edges = all_graph_edges[
            all_graph_edges["layer"].astype(str).isin(allowed_layers)
        ]
        propagated_activity = propagate_activity_seed(
            all_graph_nodes,
            edges,
            "gene::liver::PAH",
            pah_activity,
            intra_steps=2 if "1" in allowed_layers else 0,
            inter_steps=1 if "2" in allowed_layers else 0,
        )
        activity_by_node = propagated_activity.to_dict()
        nodes = all_graph_nodes[
            all_graph_nodes["node_type"].isin(selected_node_types)
        ].copy()
        allowed_ids = set(nodes["node_id"])
        blood_node_id = "organ::blood"
        blood_node = pd.DataFrame([{
            "node_id": blood_node_id,
            "node_type": "organ",
            "name": "Blood",
            "organ": "blood",
        }])
        nodes = pd.concat([nodes, blood_node], ignore_index=True)
        allowed_ids.add(blood_node_id)
        genus_count = int((all_graph_nodes["node_type"] == "genus").sum())
        genus_cluster_id = "cluster::gut_microbiome"
        if genus_count:
            allowed_ids.add(genus_cluster_id)

        organ_x = {"liver": 0, "brain": 1, "gut": 2, "kidney": 3}
        positions = {}
        positions[blood_node_id] = (1.5, 1.10)
        for organ in ("liver", "brain", "gut", "kidney"):
            organ_nodes = nodes[
                (nodes["organ"] == organ)
                | (nodes["node_id"] == f"organ::{organ}")
            ].copy()
            gene_nodes = organ_nodes[organ_nodes["node_type"] == "gene"]
            for i, row in enumerate(gene_nodes.itertuples(index=False)):
                positions[row.node_id] = (
                    organ_x[organ] + (-0.08 if i % 2 else 0.08),
                    0.72 - i * 0.035,
                )
            pathway_nodes = organ_nodes[organ_nodes["node_type"] == "pathway"]
            for i, row in enumerate(pathway_nodes.itertuples(index=False)):
                positions[row.node_id] = (organ_x[organ], 0.88 - i * 0.09)
            if f"organ::{organ}" in allowed_ids:
                positions[f"organ::{organ}"] = (organ_x[organ], 1.0)

        if genus_count:
            positions[genus_cluster_id] = (2.15, 0.55)

        unpositioned = [node_id for node_id in allowed_ids if node_id not in positions]
        for i, node_id in enumerate(unpositioned):
            positions[node_id] = (1.0, 0.5 - i * 0.05)

        fig = go.Figure()

        focused_node = st.selectbox(
            "Focus node",
            ["None", "All gut microbes"] + sorted(
                node_id for node_id in allowed_ids
                if node_id.startswith(("gene::", "organ::"))
            ),
            index=0,
            key="hierarchical_graph_focus",
            help="Dims nodes and edges outside the focused node's direct neighbourhood.",
        )
        if focused_node == "All gut microbes":
            all_microbe_nodes = pd.read_csv(GRAPH / "hierarchical_graph_nodes.csv")
            all_microbe_nodes = all_microbe_nodes[
                all_microbe_nodes["node_type"].eq("genus")
            ].copy()
            nodes = pd.concat([nodes, all_microbe_nodes], ignore_index=True)
            nodes = nodes.drop_duplicates("node_id")
            allowed_ids.update(all_microbe_nodes["node_id"].tolist())
            for index, row in enumerate(all_microbe_nodes.itertuples(index=False)):
                positions[row.node_id] = (2.15, 0.52 - index * 0.038)

        visible_edges = edges[
            edges["source"].isin(allowed_ids) & edges["target"].isin(allowed_ids)
        ]
        for edge in visible_edges.itertuples(index=False):
            if edge.source not in positions or edge.target not in positions:
                continue
            x0, y0 = positions[edge.source]
            x1, y1 = positions[edge.target]
            if focused_node != "None":
                focused = focused_node == "All gut microbes" and (
                    edge.source.startswith("genus::") or edge.target.startswith("genus::")
                ) or (
                    edge.source == focused_node
                    or edge.target == focused_node
                )
                opacity = 0.88 if focused else 0.035
            else:
                opacity = 0.22 if edge.edge_type == "intraorgan" else 0.35
            is_interorgan = edge.edge_type == "interorgan"
            mid_x = (x0 + x1) / 2
            mid_y = (y0 + y1) / 2
            curve = 0.12 if is_interorgan else 0
            color = "#ef4444" if getattr(edge, "sign", "+") == "-" else "#94a3b8"
            if is_interorgan:
                color = "#2563eb" if getattr(edge, "sign", "+") == "+" else "#db2777"
            fig.add_trace(go.Scatter(
                x=[x0, mid_x, x1, None],
                y=[y0, mid_y + curve, y1, None],
                mode="lines",
                line=dict(color=color, width=1.3 if is_interorgan else 0.7),
                opacity=opacity,
                hoverinfo="skip",
                showlegend=False,
            ))

        for _, node in nodes.iterrows():
            node_id = node["node_id"]
            if node_id not in positions:
                continue
            x, y = positions[node_id]
            name = node["name"]
            activation = float(activity_by_node.get(node_id, 0.5))
            if node["node_type"] == "gene":
                state = "two-layer propagated activity"
                color = "#ef4444" if activation < 0.5 else "#2563eb"
            elif node["node_type"] == "organ":
                state = "two-layer propagated activity"
                color = "#0d9488" if activation >= 0.5 else "#ef4444"
            else:
                state = "association"
                color = "#7c3aed"
            focused_dim = (
                focused_node != "None"
                and node_id != focused_node
                and not (
                    focused_node == "All gut microbes"
                    and node["node_type"] == "genus"
                )
                and focused_node not in {edge.source if edge.target == node_id else edge.target
                                         for edge in visible_edges.itertuples(index=False)
                                         if edge.source == node_id or edge.target == node_id}
            )
            symbol = (
                "diamond" if node["node_type"] == "organ"
                else ("square" if node["node_type"] == "genus"
                      else ("circle" if node["node_type"] == "gene" else "diamond"))
            )
            marker_size = (
                26 if node["node_type"] == "organ"
                else (18 if node["node_type"] == "pathway" else 12)
            )
            fig.add_trace(go.Scatter(
                x=[x],
                y=[y],
                mode="markers+text",
                marker=dict(
                    symbol=symbol,
                    size=marker_size,
                    color=color,
                    line=dict(width=1, color="white"),
                    opacity=0.18 if focused_dim else 1.0,
                ),
                text=name[:14],
                textposition="top center",
                name=node["node_type"],
                hovertext=f"{name}<br>{state}<br>activation={activation:.2f}",
                hoverinfo="text",
                showlegend=False,
            ))

        if genus_count and focused_node == "None":
            fig.add_trace(go.Scatter(
                x=[positions[genus_cluster_id][0]],
                y=[positions[genus_cluster_id][1]],
                mode="markers+text",
                marker=dict(symbol="square", size=18, color="#f59e0b", line=dict(color="white", width=1)),
                text=["Gut microbiome"],
                textposition="top center",
                hovertext=f"{genus_count} genus nodes collapsed",
                hoverinfo="text",
                showlegend=False,
            ))

        fig.update_layout(
            title="Two-layer hierarchical graph · selected-node focus",
            height=650,
            plot_bgcolor="#f8fbff",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        )
        graph_column, legend_column = st.columns([4, 1])
        with graph_column:
            st.plotly_chart(fig, use_container_width=True)
        with legend_column:
            st.markdown(
                """
                <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                  <h4>Graph legend</h4>
                  <p><b>◆</b> Organ / metabolite</p>
                  <p><b>○</b> Gene</p>
                  <p><b>◇</b> Pathway</p>
                  <p><b>■</b> Gut genus</p>
                  <hr>
                  <p><b>Grey</b> intra-organ</p>
                  <p><b>Blue</b> positive inter-organ</p>
                  <p><b>Pink</b> negative inter-organ</p>
                  <p><b>Red</b> lower PAH/node activation or inhibitory edge</p>
                  <p><b>Orange</b> gut-microbe focus</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    else:
        st.info("Run the hierarchical graph preprocessing pipeline first.")


with tabs[4]:
    st.subheader("GTEx empirical cross-organ graph")
    empirical_dir = ROOT / "processed" / "empirical_graph"
    manifest_path = empirical_dir / "empirical_graph_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Complete GTEx donors", int(manifest["complete_donors"]))
        c2.metric("Measured genes", int(manifest["available_measured_genes"]))
        c3.metric("Kept coupling edges", int(manifest["kept_coupling_edges"]))
        c4.metric("Permutations", int(manifest["permutations"]))
        evidence_card(
            "GTEx v11 healthy-reference bulk RNA-seq; 117 complete liver-brain-gut donors and 205 measured genes",
            "Covariate-adjusted donor-level Spearman coupling; 1,000 permutations with Benjamini-Hochberg correction; retained edges pass |r| ≥ 0.20 and q ≤ 0.05",
        )
        with st.expander("How to read this graph and kidney coverage", expanded=False):
            st.markdown(
                """
                **What this graph means.** GTEx v11 healthy tissue expression is
                summarized per donor and organ, adjusted for age, sex, ischemic time,
                RIN, death circumstance and sequencing batch, then tested across
                liver-brain-gut pairs using Spearman correlation. Benjamini-Hochberg
                correction was applied across gene-organ-pair tests. Retained edges
                meet the correlation and adjusted-q filters. They are healthy-tissue
                associations, not causal blood-flow or PKU mechanisms.

                **Why kidney is not in this coupling graph.** Kidney reference
                expression is available (115 samples from 111 donors), but only 31
                donors overlap the complete liver-brain-gut cohort. Including kidney
                would reduce the empirical coupling analysis from 117 to 31 donors.
                Kidney expression remains available in PAH expression and regulation.
                """
            )
        couplings_path = empirical_dir / "empirical_gene_couplings.csv"
        empirical_nodes_path = empirical_dir / "empirical_graph_nodes.csv"
        expression_path = ROOT / "processed" / "cleaned" / "gtex_three_organ_complete_expression.parquet"
        metadata_path = ROOT / "processed" / "cleaned" / "gtex_three_organ_complete_sample_metadata.parquet"
        mapping_path = ROOT / "gtex_gene_mapping.csv"
        if all(path.exists() for path in (
            couplings_path,
            empirical_nodes_path,
            expression_path,
            metadata_path,
            mapping_path,
        )):
            couplings = pd.read_csv(couplings_path)
            couplings = couplings[couplings["keep"].fillna(False).astype(bool)].copy()
            graph_nodes = pd.read_csv(empirical_nodes_path)
            if couplings.empty:
                st.info("No cross-organ couplings pass the current correlation and FDR thresholds.")
            else:
                couplings = couplings.sort_values(
                    "partial_spearman_r",
                    key=lambda values: values.abs(),
                    ascending=False,
                ).reset_index(drop=True)

                def q_label(value: float) -> str:
                    return "<0.01" if value < 0.005 else f"{value:.2f}"

                def edge_label(row: pd.Series) -> str:
                    source_name = str(row["source_organ"]).title()
                    target_name = str(row["target_organ"]).title()
                    return f"{row['gene']} - {source_name}-{target_name}"

                edge_labels = [edge_label(row) for _, row in couplings.iterrows()]
                selected_label = st.selectbox(
                    "Retained gene coupling",
                    edge_labels,
                    key="empirical_coupling_choice",
                    help=                    "Only edges passing the |r| and Benjamini-Hochberg q thresholds are listed.",
                )
                selected_edge = couplings.iloc[edge_labels.index(selected_label)]
                selected_gene = str(selected_edge["gene"])
                selected_pair = (
                    str(selected_edge["source_organ"]),
                    str(selected_edge["target_organ"]),
                )
                gene_edges = couplings[couplings["gene"].astype(str).eq(selected_gene)]
                organ_positions = {
                    "liver": (0.0, 0.0),
                    "brain": (1.0, 1.0),
                    "gut": (2.0, 0.0),
                }
                focus_fig = go.Figure()
                for _, edge in gene_edges.iterrows():
                    source_organ = str(edge["source_organ"])
                    target_organ = str(edge["target_organ"])
                    x0, y0 = organ_positions[source_organ]
                    x1, y1 = organ_positions[target_organ]
                    is_selected = (
                        source_organ,
                        target_organ,
                    ) == selected_pair
                    r_value = float(edge["partial_spearman_r"])
                    q_value = float(edge["bh_p_value"])
                    line_color = "#2563eb" if is_selected else "#94a3b8"
                    line_width = 1.5 + 7.0 * abs(r_value)
                    focus_fig.add_trace(go.Scatter(
                        x=[x0, x1],
                        y=[y0, y1],
                        mode="lines",
                        line=dict(color=line_color, width=line_width),
                        hovertemplate=(
                            f"{source_organ.title()}-{target_organ.title()} · "
                            f"r={r_value:.2f} · BH q={q_label(q_value)}"
                            f"<extra>{selected_gene}</extra>"
                        ),
                        showlegend=False,
                    ))
                    midpoint_x = (x0 + x1) / 2
                    midpoint_y = (y0 + y1) / 2
                    label_offset = 0.12 if source_organ == "liver" and target_organ == "gut" else 0.0
                    focus_fig.add_annotation(
                        x=midpoint_x,
                        y=midpoint_y + label_offset,
                        text=f"r={r_value:.2f}<br>q={q_label(q_value)}",
                        showarrow=False,
                        bgcolor="rgba(255,255,255,0.88)",
                        bordercolor=line_color,
                        borderwidth=1,
                        font=dict(size=11, color="#1e293b"),
                    )

                gene_nodes = graph_nodes[
                    graph_nodes["node_type"].eq("gene")
                    & graph_nodes["name"].astype(str).eq(selected_gene)
                    & graph_nodes["organ"].isin(organ_positions)
                ].copy()
                gene_nodes = gene_nodes.drop_duplicates("organ").set_index("organ")
                node_organs = list(organ_positions)
                node_colors = [
                    "#2563eb" if organ in gene_nodes.index else "#cbd5e1"
                    for organ in node_organs
                ]
                node_tpm = [
                    float(gene_nodes.loc[organ, "median_tpm"])
                    if organ in gene_nodes.index
                    and pd.notna(gene_nodes.loc[organ, "median_tpm"])
                    else float("nan")
                    for organ in node_organs
                ]
                focus_fig.add_trace(go.Scatter(
                    x=[organ_positions[organ][0] for organ in node_organs],
                    y=[organ_positions[organ][1] for organ in node_organs],
                    mode="markers+text",
                    marker=dict(
                        size=24,
                        color=node_colors,
                        line=dict(color="white", width=2),
                    ),
                    text=[f"{organ.title()}<br>{selected_gene}" for organ in node_organs],
                    textposition="middle center",
                    customdata=np.asarray(node_tpm, dtype=float),
                    hovertemplate=(
                        f"{selected_gene} · %{{text}}<br>"
                        "Median GTEx TPM=%{customdata:.2f}<extra></extra>"
                    ),
                    showlegend=False,
                ))
                focus_fig.update_layout(
                    title=f"GTEx empirical coupling · {selected_gene}",
                    height=430,
                    plot_bgcolor="#f8fbff",
                    xaxis=dict(
                        visible=False,
                        range=[-0.35, 2.35],
                        showgrid=False,
                        zeroline=False,
                    ),
                    yaxis=dict(
                        visible=False,
                        range=[-0.35, 1.35],
                        showgrid=False,
                        zeroline=False,
                    ),
                    margin=dict(l=20, r=20, t=60, b=20),
                )
                st.plotly_chart(focus_fig, use_container_width=True)

                selected_p = float(selected_edge["permutation_p_value"])
                selected_q = float(selected_edge["bh_p_value"])
                selected_r = float(selected_edge["partial_spearman_r"])
                st.markdown(
                    f"""
                    <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                      <h4>Selected empirical edge</h4>
                      <p><b>Source:</b> {selected_gene} in {selected_pair[0].title()}</p>
                      <p><b>Target:</b> {selected_gene} in {selected_pair[1].title()}</p>
                      <p><b>Spearman r:</b> {selected_r:.2f}</p>
                      <p><b>Benjamini–Hochberg q:</b> {q_label(selected_q)}</p>
                      <p><b>Permutation p (secondary):</b> {selected_p:.3f}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                try:
                    donor_pairs = donor_gene_pair_residuals(
                        pd.read_parquet(expression_path),
                        pd.read_parquet(metadata_path),
                        pd.read_csv(mapping_path),
                        selected_gene,
                        selected_pair[0],
                        selected_pair[1],
                    )
                except (ValueError, KeyError) as error:
                    st.error(f"Could not prepare donor-level scatter: {error}")
                else:
                    scatter_r = float(spearmanr(
                        donor_pairs["source_residual_tpm"],
                        donor_pairs["target_residual_tpm"],
                    ).statistic)
                    st.markdown("#### Donor-level expression scatter")
                    st.caption(
                        f"{len(donor_pairs)} complete donors; correlation of "
                        f"covariate-adjusted expression residuals is r={scatter_r:.2f}, "
                        f"matching the plotted edge estimate."
                    )
                    scatter_fig = px.scatter(
                        donor_pairs,
                        x="source_residual_tpm",
                        y="target_residual_tpm",
                        hover_data={
                            "donor_id": True,
                            "source_median_tpm": ":.2f",
                            "target_median_tpm": ":.2f",
                            "source_residual_tpm": ":.2f",
                            "target_residual_tpm": ":.2f",
                        },
                        labels={
                            "source_residual_tpm": f"{selected_pair[0].title()} residual TPM",
                            "target_residual_tpm": f"{selected_pair[1].title()} residual TPM",
                        },
                        title=f"{selected_gene} donor expression: {selected_pair[0].title()} vs {selected_pair[1].title()}",
                        color_discrete_sequence=["#2563eb"],
                    )
                    scatter_fig.update_layout(height=430)
                    st.plotly_chart(scatter_fig, use_container_width=True)
                st.caption(
                    "The triangle shows only BH-retained couplings for the selected gene. "
                    "Line width scales with |r|; the selected organ pair is highlighted. "
                    "No blood hub or blood-flow path is drawn. These are associations in "
                    "healthy-reference GTEx tissue, not causal or PKU patient evidence."
                )
        else:
            st.info(
                "The empirical coupling table or complete-donor GTEx expression files "
                "are missing; run the GTEx empirical graph pipeline first."
            )
    else:
        st.info("Run scripts/build_empirical_gtex_graph.py first.")

with tabs[5]:
    st.subheader("Exploratory PKU severity classification")
    st.caption(
        "Class labels: CPKU = classical phenylketonuria; "
        "MPKU = mild phenylketonuria; "
        "MHP = mild hyperphenylalaninemia."
    )
    evidence_card(
        "PPML patient genotype-to-severity database",
        "Histogram gradient boosting against the 40.60% majority baseline",
    )
    severity_dir = ROOT / "processed" / "severity"
    metrics_path = severity_dir / "severity_model_metrics.csv"
    audit_path = severity_dir / "severity_data_audit.json"

    if not all(path.exists() for path in (metrics_path, audit_path)):
        st.info(
            "Severity model outputs are not available yet. Run "
            "`python scripts/train_severity_classifier.py` from the project root."
        )
    else:
        metrics = pd.read_csv(metrics_path)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))[0]
        model_name = "Histogram gradient boosting"
        model_metrics = metrics[metrics["model"].eq(model_name)]
        if model_metrics.empty:
            st.info("Histogram gradient boosting metrics are unavailable.")
        else:
            model_row = model_metrics.iloc[0]
            n = int(model_row["n_samples"])
            accuracy = float(model_row["accuracy"])
            z = 1.96
            denominator = 1 + z*z/n
            centre = (accuracy + z*z/(2*n)) / denominator
            half_width = z * np.sqrt(accuracy*(1-accuracy)/n + z*z/(4*n*n)) / denominator
            ci_low = max(0.0, centre-half_width)
            ci_high = min(1.0, centre+half_width)
            c1, c2, c3 = st.columns(3)
            c1.metric("Accuracy", f"{accuracy:.2f}")
            c2.metric("Balanced accuracy", f"{float(model_row['balanced_accuracy']):.2f}")
            c3.metric("95% accuracy CI", f"{ci_low:.2f}–{ci_high:.2f}")
            st.caption(
                "Baseline: 279/687 = 40.60% majority-class accuracy. "
                "Three-class balanced chance is approximately 33.33%."
            )

        lookup_path = severity_dir / "ppml_genotype_lookup.csv"
        classifier_results_path = severity_dir / "ppml_ablation.json"
        grouped_oof_path = severity_dir / "ppml_genotype_grouped_oof_predictions.csv"
        grouped_n = None
        if classifier_results_path.exists():
            grouped_summary = json.loads(
                classifier_results_path.read_text(encoding="utf-8")
            ).get("sequence_and_graph", {})
            if grouped_summary.get("n_samples") is not None:
                grouped_n = int(grouped_summary["n_samples"])
        if grouped_n is not None:
            st.markdown(
                f"**Data flow:** {int(audit['raw_rows'])} aligned rows → "
                f"{int(audit['unique_feature_patterns'])} unique feature patterns → "
                f"{int(audit['ambiguous_feature_patterns_excluded'])} ambiguous patterns excluded → "
                f"{int(audit['model_rows'])} cleaned patterns → {grouped_n} evaluated "
                "(genotype-grouped CV additionally excludes conflicting allele-pair groups "
                "and deduplicates after dropping features 11–13)."
            )

        if lookup_path.exists():
            lookup = pd.read_csv(lookup_path)
            lookup = lookup.sort_values(
                ["n_total", "allele_pair"],
                ascending=[False, True],
                kind="stable",
            ).reset_index(drop=True)
            grouped_oof = (
                pd.read_csv(grouped_oof_path)
                if grouped_oof_path.exists()
                else pd.DataFrame()
            )
            predicted_pairs = (
                set(grouped_oof["allele_pair"].dropna().astype(str))
                if not grouped_oof.empty
                else set()
            )
            st.markdown("### Allele-pair lookup")
            pair_choices = lookup["allele_pair"].dropna().astype(str).tolist()
            observations_by_pair = lookup.set_index("allele_pair")["n_total"].to_dict()
            default_pair = next(
                (pair for pair in pair_choices if pair in predicted_pairs),
                pair_choices[0],
            )

            def format_pair_choice(pair: str) -> str:
                return (
                    f"{format_ppml_allele_pair(pair)} "
                    f"· n={int(observations_by_pair[pair])}"
                )

            selected_pair = st.selectbox(
                "Observed allele pair",
                pair_choices,
                index=pair_choices.index(default_pair),
                key="severity_lookup_pair",
                format_func=format_pair_choice,
            )
            lookup_row = lookup[
                lookup["allele_pair"].astype(str).eq(selected_pair)
            ].iloc[0]
            selected_oof = (
                grouped_oof[grouped_oof["allele_pair"].astype(str).eq(selected_pair)]
                if not grouped_oof.empty
                else pd.DataFrame()
            )
            if not selected_oof.empty:
                severity_order = ["MHP", "MPKU", "CPKU"]
                observed_values = [
                    int(lookup_row[class_name]) for class_name in severity_order
                ]
                predicted_values = [
                    float(selected_oof[f"p_{class_name}"].mean())
                    for class_name in severity_order
                ]
                total_observed = int(lookup_row["n_total"])
                comparison = pd.DataFrame(
                    [
                        {
                            "Severity": class_name,
                            "Observed n (%)": (
                                (
                                    str(count)
                                    if total_observed < 5
                                    else f"{count} ({count / total_observed:.2%})"
                                )
                                if total_observed
                                else str(count)
                            ),
                            "Model probability": f"{probability:.2%}",
                        }
                        for class_name, count, probability in zip(
                            severity_order,
                            observed_values,
                            predicted_values,
                        )
                    ]
                )
                st.table(comparison)
                st.caption(
                    f"Predicted probabilities are averaged over {len(selected_oof)} "
                    "held-out feature patterns for this allele pair; GroupKFold held "
                    "the entire reconstructed genotype out of training. Observed "
                    "counts are genotype rows, not verified distinct patients. "
                    "For groups with fewer than 5 rows, counts are shown without "
                    "percentages; a single row is too sparse to assess model agreement."
                )
            elif grouped_oof_path.exists():
                st.info(
                    "No held-out model probabilities are available for this allele pair: "
                    "it was excluded from genotype-grouped evaluation because of "
                    "conflicting observed severity labels."
                )
            else:
                st.info(
                    "Run `python scripts/train_ppml_ablation.py` to generate the "
                    "genotype-held-out probabilities for this comparison."
                )

        blosum_path = ROOT / "processed" / "variant_evidence" / "pah_blosum62_missense.csv"
        if lookup_path.exists() and blosum_path.exists():
            genotype_lookup = pd.read_csv(lookup_path)
            blosum_variants = pd.read_csv(blosum_path)
            all_alleles = ppml_allele_severity_table(
                genotype_lookup,
                blosum_variants,
            )
            primary = all_alleles[all_alleles["n_records"] >= 5].copy()
            st.markdown("### PPML allele severity versus BLOSUM62")
            join_col1, join_col2 = st.columns(2)
            join_col1.metric("Exact c. matches", len(all_alleles))
            join_col2.metric("Primary alleles (n ≥ 5)", len(primary))

            def correlation_summary(data: pd.DataFrame) -> str:
                if len(data) < 3:
                    return f"Not estimable (n={len(data)} alleles; at least 3 required)."
                result = spearmanr(
                    data["blosum62_score"],
                    data["mean_observed_severity"],
                )
                interval = bootstrap_spearman_ci(
                    data["blosum62_score"].to_numpy(dtype=float),
                    data["mean_observed_severity"].to_numpy(dtype=float),
                )
                if interval is None:
                    ci_text = "95% bootstrap CI not estimable"
                else:
                    ci_text = f"95% bootstrap CI {interval[0]:.2f}–{interval[1]:.2f}"
                p_text = (
                    "<0.01"
                    if result.pvalue < 0.005
                    else f"{result.pvalue:.2f}"
                )
                return (
                    f"Spearman r={result.statistic:.2f} ({ci_text}); "
                    f"p={p_text}; n={len(data)} alleles."
                )

            primary_summary = correlation_summary(primary)
            if not primary.empty:
                scatter = px.scatter(
                    primary,
                    x="blosum62_score",
                    y="mean_observed_severity",
                    size="n_records",
                    size_max=24,
                    hover_data={
                        "c_change": True,
                        "n_records": True,
                        "mean_observed_severity": ":.2f",
                        "blosum62_score": True,
                    },
                    labels={
                        "blosum62_score": "BLOSUM62 score",
                        "mean_observed_severity": "Mean PPML severity (MHP=0, MPKU=1, CPKU=2)",
                        "n_records": "PPML genotype-row count",
                    },
                    title="Exact c. missense matches · points sized by PPML row count",
                    color_discrete_sequence=["#2563eb"],
                )
                if primary["blosum62_score"].nunique() > 1:
                    trend_x = np.linspace(
                        float(primary["blosum62_score"].min()),
                        float(primary["blosum62_score"].max()),
                        100,
                    )
                    trend_slope, trend_intercept = np.polyfit(
                        primary["blosum62_score"],
                        primary["mean_observed_severity"],
                        1,
                    )
                    scatter.add_trace(go.Scatter(
                        x=trend_x,
                        y=trend_slope * trend_x + trend_intercept,
                        mode="lines",
                        line=dict(color="#db2777", width=2),
                        name="Linear trend",
                    ))
                scatter.update_layout(height=430)
                largest_points = primary.nlargest(min(5, len(primary)), "n_records")
                scatter.add_trace(go.Scatter(
                    x=largest_points["blosum62_score"],
                    y=largest_points["mean_observed_severity"],
                    text=largest_points["c_change"],
                    mode="text",
                    textposition="top center",
                    textfont=dict(size=10, color="#1e3a8a"),
                    hoverinfo="skip",
                    showlegend=False,
                ))
                scatter_col, stats_col = st.columns([2, 1])
                with scatter_col:
                    st.plotly_chart(scatter, use_container_width=True)
                with stats_col:
                    st.markdown("**Primary analysis (n ≥ 5)**")
                    st.write(primary_summary)
                    st.caption("Labels identify the alleles with the largest PPML row counts.")
            st.caption(
                "Severity order: MHP (mildest)=0, MPKU=1, CPKU=2. PPML files "
                "provide these categories but no verified blood-Phe thresholds or "
                "patient IDs; n counts reconstructed genotype rows, not confirmed "
                "distinct patients. The primary analysis filters to n ≥ 5 and sizes "
                "points by n. Numeric Phe cutoffs are therefore not applied."
            )

        if classifier_results_path.exists():
            classifier_results = json.loads(
                classifier_results_path.read_text(encoding="utf-8")
            )
            combined_model = classifier_results.get("sequence_and_graph", {})
            if combined_model.get("confusion_matrix") and combined_model.get("classes"):
                class_order = ["MHP", "MPKU", "CPKU"]
                original_classes = combined_model["classes"]
                order_indices = [
                    original_classes.index(code)
                    for code in class_order
                    if code in original_classes
                ]
                classes = [original_classes[index] for index in order_indices]
                matrix = np.asarray(
                    combined_model["confusion_matrix"],
                    dtype=int,
                )[np.ix_(order_indices, order_indices)]
                st.markdown("### Classifier confusion matrix")
                html = "<table style='border-collapse:collapse;width:100%;background:white;'>"
                html += "<tr><th style='border:1px solid #cbd5e1;padding:8px;'>Actual \\ Predicted</th>"
                for predicted in classes:
                    html += f"<th style='border:1px solid #cbd5e1;padding:8px;'>{predicted}</th>"
                html += "</tr>"
                for actual_index, actual in enumerate(classes):
                    html += f"<tr><th style='border:1px solid #cbd5e1;padding:8px;'>{actual}</th>"
                    row_total = int(matrix[actual_index].sum())
                    for predicted_index in range(len(classes)):
                        count = int(matrix[actual_index, predicted_index])
                        row_share = count / row_total if row_total else 0.0
                        shade = 0.12 + 0.68 * row_share
                        html += (
                            "<td style='border:1px solid #cbd5e1;padding:8px;"
                            f"text-align:center;background:rgba(37,99,235,{shade:.3f});'>"
                            f"{count}<br><small>{row_share:.1%}</small></td>"
                        )
                    html += "</tr>"
                html += "</table>"
                st.markdown(html, unsafe_allow_html=True)
                recalls = [
                    float(matrix[index, index] / matrix[index].sum())
                    if matrix[index].sum()
                    else 0.0
                    for index in range(len(classes))
                ]
                recall_columns = st.columns(len(classes))
                for column, class_name, recall in zip(
                    recall_columns, classes, recalls
                ):
                    column.metric(f"{class_name} recall", f"{recall:.2f}")
                st.caption(
                    "Rows = actual severity; columns = predicted severity. "
                    "Cells show count and row percentage; darker cells have higher "
                    "row percentages. Severity order: MHP, MPKU, CPKU."
                )

        st.caption(
            "Each evaluation sample was held out from its fold. Exact duplicate feature "
            "patterns were reduced to one row; patterns carrying conflicting labels were "
            "removed before splitting."
        )

with tabs[6]:
    st.subheader("PAH variant analysis")
    evidence_card(
        "ClinVar PAH variants, UniProt P00439, RCSB PDB 1J8U, BLOSUM62 and GTEx",
        "Variant annotation, interactive residue track, Fe-distance/relative-SASA features, PPML association tests and healthy expression summaries",
    )
    st.caption(
        "This tab combines bundled PAH variant, expression and graph evidence. "
        "Structural measures are descriptive; no structural-stability or "
        "patient-phenotype predictor is trained."
    )

    analysis_tabs = st.tabs([
        "Variant analysis",
        "BLOSUM62 baseline",
        "Expression and regulation",
    ])

    with analysis_tabs[1]:
        variant_dir = ROOT / "processed" / "variant_evidence"
        variant_path = variant_dir / "pah_blosum62_missense.csv"
        manifest_path = variant_dir / "blosum62_manifest.json"
        if all(path.exists() for path in (variant_path, manifest_path)):
            variants = pd.read_csv(variant_path)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            c1, c2, c3 = st.columns(3)
            c1.metric("Parseable missense", int(manifest["parseable_missense_variants"]))
            c2.metric("Score range", f"{variants['blosum62_score'].min():.2f} to {variants['blosum62_score'].max():.2f}")
            c3.metric("Phe263 matches", int((variants["position"] == 263).sum()))
            pathogenic_classes = {
                "Pathogenic",
                "Likely pathogenic",
                "Pathogenic/Likely pathogenic",
            }
            pathogenic_like = variants[
                variants["clinical_significance"].isin(pathogenic_classes)
                & variants["blosum62_score"].notna()
            ].copy()
            pathogenic_like = pathogenic_like.drop_duplicates(
                subset="clinvar_allele_id"
            )
            pathogenic_n = len(pathogenic_like)
            nonnegative_count = int(
                pathogenic_like["blosum62_score"].ge(0).sum()
            )
            nonnegative_share = (
                nonnegative_count / pathogenic_n if pathogenic_n else 0.0
            )
            summary_col1, summary_col2 = st.columns(2)
            summary_col1.metric(
                "Pathogenic-like missense",
                f"n={pathogenic_n}",
            )
            summary_col2.metric(
                "BLOSUM62 ≥ 0",
                f"{nonnegative_share:.2%}",
            )
            if not pathogenic_like.empty:
                score_counts = (
                    pathogenic_like.groupby("blosum62_score")
                    .size()
                    .rename("count")
                    .reset_index()
                )
                fig = px.bar(
                    score_counts,
                    x="blosum62_score",
                    y="count",
                    title=f"ClinVar pathogenic-like missense BLOSUM62 distribution (n={pathogenic_n})",
                    labels={
                        "blosum62_score": "BLOSUM62 score",
                        "count": "Distinct ClinVar variant records",
                    },
                    color_discrete_sequence=["#9f1239"],
                )
                likely_benign = variants[
                    variants["clinical_significance"].eq("Likely benign")
                    & variants["blosum62_score"].notna()
                ]
                if not likely_benign.empty:
                    benign_record = likely_benign.iloc[0]
                    annotation_score = float(benign_record["blosum62_score"])
                    matching_count = score_counts.loc[
                        score_counts["blosum62_score"].eq(annotation_score),
                        "count",
                    ]
                    annotation_y = (
                        int(matching_count.iloc[0]) if not matching_count.empty else 0
                    )
                    fig.add_annotation(
                        x=annotation_score,
                        y=annotation_y,
                        text=(
                            "Likely benign ×1: "
                            f"{benign_record['protein_change']} "
                            "(annotation only)"
                        ),
                        showarrow=True,
                        arrowhead=2,
                        ax=0,
                        ay=-70,
                    )
                fig.update_layout(height=380)
                st.plotly_chart(fig, use_container_width=True)
                st.markdown(
                    f"{nonnegative_share:.0%} of pathogenic-like missense variants "
                    f"score 0 or higher (n = {pathogenic_n})."
                )
                st.caption(
                    "Bars show counts for pathogenic, likely pathogenic and "
                    "pathogenic/likely pathogenic missense variants. The single "
                    "likely-benign variant is annotated separately, not plotted as a bar."
                )
            else:
                st.info("No ClinVar missense substitutions have parseable BLOSUM62 scores.")

            blosum_choice = st.selectbox(
                "BLOSUM62 variant",
                variants["protein_change"].astype(str).tolist(),
                key="integrative_blosum_variant",
            )
            detail = variants[
                variants["protein_change"].astype(str).eq(blosum_choice)
            ].iloc[0]
            st.markdown(
                f"""
                <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                  <h4>{detail['protein_change']}</h4>
                  <p><b>Wild type → mutant:</b> {detail['wild_type_aa']} → {detail['mutant_aa']}</p>
                  <p><b>Position:</b> {int(detail['position'])}</p>
                  <p><b>BLOSUM62:</b> {float(detail['blosum62_score']):.2f}</p>
                  <p><b>ClinVar:</b> {detail['clinical_significance']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Run python scripts/score_pah_blosum.py.")

    with analysis_tabs[0]:
        st.markdown("### PAH gene variant analysis")
        st.markdown(
            """
            The ClinVar-derived table provides allele ID, genomic position,
            nucleotide change, protein notation, amino-acid substitution,
            ClinVar clinical significance and phenotype text. Variant-effect
            type is inferred conservatively from protein notation:
            missense, nonsense/stop-gained, frameshift and splice-site.
            """
        )
        variant_table_path = ROOT / "processed" / "model_ready" / "pah_clinvar_variants.parquet"
        blosum_path = ROOT / "processed" / "variant_evidence" / "pah_blosum62_missense.parquet"
        if variant_table_path.exists() and blosum_path.exists():
            variants = pd.read_parquet(variant_table_path)
            scored = pd.read_parquet(blosum_path)
            scored_lookup = scored[
                [
                    "clinvar_allele_id",
                    "protein_change",
                    "position",
                    "wild_type_aa",
                    "mutant_aa",
                    "blosum62_score",
                ]
            ]
            integrated = variants.merge(
                scored_lookup,
                left_on="clinvar_allele_id",
                right_on="clinvar_allele_id",
                how="left",
            )
            variant_name = integrated["variant_name"].fillna("").astype(str)
            integrated["effect_class"] = np.where(
                variant_name.str.contains("Ter", regex=False),
                "nonsense/stop-gained",
                np.where(
                    variant_name.str.contains("fs", case=False, regex=False),
                    "frameshift",
                    np.where(
                        variant_name.str.contains(r"[+-]\d", regex=True),
                        "splice-site",
                        np.where(
                            integrated["protein_change"].notna(),
                            "missense",
                            "other/unclassified",
                        ),
                    ),
                ),
            )
            c1, c2, c3 = st.columns(3)
            c1.metric("ClinVar PAH variants", len(integrated))
            c2.metric("BLOSUM-scored missense", int(integrated["blosum62_score"].notna().sum()))
            c3.metric("Nonsense/stop-gained", int(integrated["effect_class"].eq("nonsense/stop-gained").sum()))
            missense_variants = integrated[
                integrated["effect_class"].eq("missense")
            ]
            pathogenic_benign = missense_variants[
                missense_variants["clinical_significance"].isin(["Pathogenic", "Benign"])
                & missense_variants["blosum62_score"].notna()
            ].copy()
            if len(pathogenic_benign) >= 2 and pathogenic_benign["clinical_significance"].nunique() == 2:
                labels = pathogenic_benign["clinical_significance"].eq("Pathogenic").astype(int)
                scores = pathogenic_benign["blosum62_score"].astype(float)
                auc = roc_auc_score(labels, -scores)
                st.markdown(
                    f"""
                    <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                      <h4>BLOSUM62 pathogenicity baseline</h4>
                      <p><b>Pathogenic vs benign AUROC:</b> {auc:.2f}</p>
                      <p>AUROC uses negative BLOSUM62 score as pathogenic-like risk.
                      It is a baseline, not a variant predictor.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.caption(
                    "Pathogenic-versus-benign AUROC is unavailable because the "
                    "bundled ClinVar subset does not contain both classes."
                )

            pathogenic_classes = {
                "Pathogenic",
                "Likely pathogenic",
                "Pathogenic/Likely pathogenic",
            }
            position_variants = scored.loc[
                scored["clinical_significance"].isin(pathogenic_classes)
            ].copy()
            position_variants["position"] = pd.to_numeric(
                position_variants["position"],
                errors="coerce",
            )
            position_variants = position_variants[
                position_variants["position"].between(1, 452)
            ].drop_duplicates(subset="clinvar_allele_id")
            position_variants["position"] = position_variants["position"].astype(int)
            position_variants["selector_label"] = [
                f"{row.protein_change} · {int(row.position)} · "
                f"{row.clinical_significance} · ClinVar {row.clinvar_allele_id}"
                for row in position_variants.itertuples(index=False)
            ]
            selector_labels = position_variants["selector_label"].tolist()
            labels_by_variant = dict(zip(
                position_variants["variant_name"].astype(str),
                position_variants["selector_label"],
            ))
            variant_by_label = position_variants.set_index("selector_label")
            default_variant = next(
                (
                    label for label, row in variant_by_label.iterrows()
                    if row["protein_change"] == "p.Arg408Trp"
                ),
                selector_labels[0],
            )
            if (
                "pah_position_variant" not in st.session_state
                or st.session_state["pah_position_variant"] not in selector_labels
            ):
                st.session_state["pah_position_variant"] = default_variant

            track_state = st.session_state.get("pah_position_track")
            track_selection = (
                track_state.get("selection")
                if hasattr(track_state, "get")
                else getattr(track_state, "selection", None)
            )
            track_points = (
                track_selection.get("points", [])
                if hasattr(track_selection, "get")
                else getattr(track_selection, "points", [])
            )
            if track_points:
                selected_point = track_points[-1]
                clicked_label = selected_point.get("customdata")
                signature = (
                    selected_point.get("point_index"),
                    clicked_label,
                )
                if (
                    clicked_label in selector_labels
                    and signature
                    != st.session_state.get("_pah_processed_track_selection")
                ):
                    st.session_state["pah_position_variant"] = clicked_label
                    st.session_state["_pah_processed_track_selection"] = signature

            selected_variant_label = st.session_state["pah_position_variant"]
            selected_variant = variant_by_label.loc[selected_variant_label]
            selected_position = int(selected_variant["position"])
            track_bins = build_position_bins(position_variants)
            track_bins["representative_label"] = track_bins[
                "representative_variant_name"
            ].map(labels_by_variant)

            domain_regions = [
                {
                    "name": "ACT domain · UniProt P00439",
                    "ranges": [(36, 114)],
                    "color": "#dbeafe",
                },
                {
                    "name": "Catalytic domain · PDB 1J8U",
                    "ranges": [(118, 424)],
                    "color": "#dcfce7",
                },
                {
                    "name": "Other / unresolved residues",
                    "ranges": [(1, 35), (115, 117), (425, 452)],
                    "color": "#e2e8f0",
                },
            ]
            domain_rate_labels = []
            track_column, structure_column = st.columns([1.2, 1])
            with track_column:
                st.selectbox(
                    "PAH pathogenic/likely pathogenic variant",
                    selector_labels,
                    key="pah_position_variant",
                )
                fig = go.Figure()
                for domain in domain_regions:
                    region_mask = pd.Series(
                        False,
                        index=position_variants.index,
                    )
                    for start, end in domain["ranges"]:
                        region_mask |= position_variants["position"].between(
                            start,
                            end,
                        )
                        fig.add_vrect(
                            x0=start - 0.5,
                            x1=end + 0.5,
                            fillcolor=domain["color"],
                            opacity=0.32,
                            line_width=0,
                            layer="below",
                        )
                    region_count = int(region_mask.sum())
                    region_length = sum(
                        end - start + 1 for start, end in domain["ranges"]
                    )
                    region_rate = region_count / region_length
                    domain_rate_labels.append(
                        f"{domain['name']}: {region_count}/{region_length} "
                        f"= {region_rate:.2f} variants/residue"
                    )
                selected_bin = (
                    (selected_position - 1) // 10
                ) * 10 + 1
                bar_colors = [
                    "#db2777" if row.bin_start == selected_bin else "#9f1239"
                    for row in track_bins.itertuples(index=False)
                ]
                fig.add_trace(go.Bar(
                    x=track_bins["bin_center"],
                    y=track_bins["variant_count"],
                    width=9,
                    customdata=track_bins["representative_label"],
                    marker_color=bar_colors,
                    marker_line_color="#881337",
                    marker_line_width=0.5,
                    hovertemplate=(
                        "Residues %{customdata}<br>"
                        "Variants in this 10-residue bin: %{y}"
                        "<extra></extra>"
                    ),
                    name="Pathogenic-like ClinVar variants",
                ))
                fig.add_vline(
                    x=selected_position,
                    line_dash="dash",
                    line_color="#db2777",
                    line_width=2,
                    annotation_text=f"Selected {selected_variant['protein_change']}",
                    annotation_position="top",
                )
                for variant_label, variant_position in (
                    ("p.Arg243Gln", 243),
                    ("p.Arg408Trp", 408),
                ):
                    variant_bin = ((variant_position - 1) // 10) * 10 + 1
                    variant_count = int(
                        track_bins.loc[
                            track_bins["bin_start"].eq(variant_bin),
                            "variant_count",
                        ].iloc[0]
                    )
                    fig.add_vline(
                        x=variant_position,
                        line_dash="dot",
                        line_color="#0f766e",
                        line_width=1,
                    )
                    fig.add_annotation(
                        x=variant_position,
                        y=variant_count,
                        text=variant_label,
                        showarrow=True,
                        arrowhead=2,
                        ax=32 if variant_position < 300 else -32,
                        ay=-34,
                        bgcolor="rgba(255,255,255,0.88)",
                        font=dict(size=10, color="#134e4a"),
                    )
                fig.update_layout(
                    title=(
                        "ClinVar pathogenic-like PAH variant records by residue "
                        f"(n={len(position_variants)})"
                    ),
                    xaxis=dict(
                        title="PAH residue position",
                        range=[1, 452],
                        dtick=50,
                    ),
                    yaxis=dict(
                        title="Distinct ClinVar variants per 10 residues",
                        rangemode="tozero",
                    ),
                    height=480,
                    margin=dict(l=20, r=20, t=80, b=55),
                    showlegend=False,
                    plot_bgcolor="white",
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="pah_position_track",
                    on_select="rerun",
                    selection_mode="points",
                )
                st.caption(
                    "Distinct ClinVar variant records per residue: "
                    + " · ".join(domain_rate_labels)
                    + ". Bars count ClinVar variants, not patients. Counts per 10 "
                    "residues describe catalogue density, not mutation rates or "
                    "hotspots. The labeled p.Arg243Gln and p.Arg408Trp variants are "
                    "frequently reported examples, not evidence of local hotspots."
                )
                st.caption(
                    "Domain spans: ACT 36–114; catalytic 118–424; remaining "
                    "residues are grouped as other/unresolved. The 1J8U structure "
                    "covers only residues 118–424, so variants outside that interval "
                    "cannot be shown in the 3D viewer."
                )

            with structure_column:
                residue_feature_path = (
                    ROOT / "processed" / "variant_evidence"
                    / "pah_1j8u_residue_features.csv"
                )
                ppml_structure_path = (
                    ROOT / "processed" / "variant_evidence"
                    / "pah_1j8u_ppml_structural_join.csv"
                )
                structure_manifest_path = (
                    ROOT / "processed" / "variant_evidence"
                    / "pah_1j8u_structure_manifest.json"
                )
                viewer_structure_path = (
                    ROOT / "processed" / "variant_evidence"
                    / "pah_1j8u_assembly1.pdb"
                )
                if all(
                    path.exists()
                    for path in (
                        residue_feature_path,
                        ppml_structure_path,
                        structure_manifest_path,
                        viewer_structure_path,
                    )
                ):
                    residue_features = pd.read_csv(residue_feature_path)
                    residue_feature = residue_features[
                        residue_features["position"].eq(selected_position)
                    ]
                    st.markdown(
                        f"#### 3D structure · {selected_variant['protein_change']}"
                    )
                    metric_columns = st.columns(3)
                    metric_columns[0].metric(
                        "Residue",
                        (
                            f"{residue_feature.iloc[0]['residue_name3'].title()}"
                            f"{selected_position}"
                            if not residue_feature.empty
                            else f"{selected_position} (unresolved)"
                        ),
                    )
                    if not residue_feature.empty:
                        structural_row = residue_feature.iloc[0]
                        metric_columns[1].metric(
                            "Minimum distance to Fe",
                            f"{float(structural_row['iron_distance_angstrom']):.2f} Å",
                        )
                        metric_columns[2].metric(
                            "Relative SASA · burial",
                            f"{float(structural_row['relative_sasa_percent']):.2f}% · "
                            f"{structural_row['burial_class']}",
                        )
                        st.caption(
                            f"ClinVar: {selected_variant['clinical_significance']} · "
                            f"BLOSUM62: {float(selected_variant['blosum62_score']):.2f}. "
                            "Distance is the minimum heavy-atom separation from the "
                            "residue to its chain's active-site iron; relative SASA is "
                            "normalized by residue-specific maximum accessibility."
                        )
                    else:
                        st.warning(
                            "This residue is outside the 1J8U resolved range "
                            "(118–424); its iron distance and burial are unavailable."
                        )
                    import py3Dmol

                    viewer = py3Dmol.view(width=640, height=480)
                    viewer.addModel(
                        viewer_structure_path.read_text(encoding="utf-8"),
                        "pdb",
                    )
                    viewer.setStyle(
                        {},
                        {"cartoon": {"color": "#cbd5e1"}},
                    )
                    viewer.addStyle(
                        {"resn": "H4B"},
                        {"stick": {"colorscheme": "greenCarbon"}},
                    )
                    viewer.addStyle(
                        {"resn": "FE2"},
                        {"sphere": {"color": "orange", "radius": 0.8}},
                    )
                    if not residue_feature.empty:
                        structural_row = residue_feature.iloc[0]
                        residue_selection = {
                            "chain": "A",
                            "resi": selected_position,
                        }
                        viewer.addStyle(
                            residue_selection,
                            {
                                "stick": {"color": "#db2777"},
                                "sphere": {"color": "#db2777", "radius": 0.35},
                            },
                        )
                        viewer.addLabel(
                            f"{structural_row['residue_name3'].title()}"
                            f"{selected_position}",
                            {
                                "position": {
                                    "x": float(structural_row["ca_x"]),
                                    "y": float(structural_row["ca_y"]),
                                    "z": float(structural_row["ca_z"]),
                                },
                                "backgroundColor": "#9f1239",
                                "fontColor": "white",
                                "fontSize": 14,
                            },
                        )
                        viewer.zoomTo(
                            {
                                "or": [
                                    residue_selection,
                                    {"chain": "A", "resn": "FE2"},
                                    {"chain": "A", "resn": "H4B"},
                                ]
                            }
                        )
                    else:
                        viewer.zoomTo({"chain": "A"})
                    viewer.setBackgroundColor("white")
                    st.components.v1.html(
                        viewer._make_html(),
                        height=500,
                    )

                    structure_manifest = json.loads(
                        structure_manifest_path.read_text(encoding="utf-8")
                    )
                    st.markdown("**Structural features versus PPML allele severity**")
                    for label, key in (
                        ("Distance to Fe", "distance_vs_severity"),
                        ("Relative solvent accessibility", "relative_sasa_vs_severity"),
                    ):
                        association = structure_manifest[key]
                        interval = association.get("ci95")
                        if association.get("rho") is None or interval is None:
                            st.caption(f"{label}: not estimable.")
                        else:
                            st.caption(
                                f"{label}: Spearman ρ={association['rho']:.2f} "
                                f"(95% bootstrap CI {interval[0]:.2f}–"
                                f"{interval[1]:.2f}), p={association['p_value']:.2f}, "
                                f"n={association['n']}/"
                                f"{structure_manifest['ppml_alleles_minimum_n5']} alleles."
                            )
                    st.caption(
                        "Structural associations use mean observed severity per "
                        "missense allele (MHP=0, MPKU=1, CPKU=2); five of 45 alleles "
                        "are outside the 1J8U structure and are excluded. This is an "
                        "exploratory association, not a trained clinical predictor."
                    )
                    st.caption(
                        "Structure: [RCSB PDB 1J8U](https://www.rcsb.org/structure/1J8U), "
                        "1.5 Å catalytic-domain structure with Fe and BH4; domain "
                        "annotation: [UniProtKB P00439](https://www.uniprot.org/uniprotkb/P00439/entry)."
                    )
                else:
                    st.info(
                        "Run `python scripts/pah_structure_features.py` to prepare "
                        "the PAH 1J8U residue features and linked viewer structure."
                    )
        else:
            st.info("Run the ClinVar preprocessing and BLOSUM scoring pipelines.")

    with analysis_tabs[2]:
        st.markdown("### PAH expression and regulation")
        st.markdown(
            """
            The bundled GTEx v11 data can show healthy tissue context for PAH
            and pathway genes. It is not patient PKU expression or regulation.
            """
        )
        gtex_expression_path = ROOT / "processed" / "cleaned" / "gtex_target_organs_all_available_expression.parquet"
        gtex_metadata_path = ROOT / "processed" / "cleaned" / "gtex_target_sample_metadata.parquet"
        if gtex_expression_path.exists() and gtex_metadata_path.exists():
            expression = pd.read_parquet(gtex_expression_path)
            metadata = pd.read_parquet(gtex_metadata_path)
            mapping = pd.read_csv(ROOT / "gtex_gene_mapping.csv")
            paH_rows = mapping[mapping["gene_symbol"].eq("PAH") & mapping["present_in_gct"].eq(True)]
            if not paH_rows.empty:
                ensembl_id = paH_rows.iloc[0]["ensembl_gene_id"]
                expression_column = f"expr__{ensembl_id}"
                if expression_column not in expression.columns:
                    expression_column = next(
                        (column for column in expression.columns if column.startswith("expr__") and column.split("__", 1)[1].split(".", 1)[0] == ensembl_id),
                        None,
                    )
                if expression_column:
                    selected = expression[["SAMPID", expression_column]].merge(
                        metadata[["SAMPID", "organ", "SUBJID", "SMTSPAX", "AGE", "SEX"]],
                        on="SAMPID",
                        how="inner",
                    )
                    selected["PAH_expression"] = pd.to_numeric(
                        selected[expression_column], errors="coerce"
                    )
                    fig = px.box(
                        selected,
                        x="organ",
                        y="PAH_expression",
                        color="organ",
                        points="all",
                        title="Healthy GTEx PAH expression across liver, brain, gut and kidney",
                    )
                    fig.update_layout(height=430)
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption(
                        "GTEx is healthy tissue context. It does not establish "
                        "patient-specific PAH regulation or PKU severity."
                    )
                    st.markdown(
                        """
                        <div style="border:1px solid #cbd5e1;border-radius:14px;padding:14px;background:white;">
                          <h4>Healthy-tissue PAH expression interpretation</h4>
                          <p>Liver shows the highest PAH expression, consistent with its
                          primary role in phenylalanine hydroxylation. Kidney expression
                          is moderate, while brain and gut expression are predominantly
                          low in healthy GTEx tissue.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("PAH expression was not retained in the prepared GTEx table.")
            else:
                st.info("PAH was not found in the GTEx gene mapping.")
        else:
            st.info("Run the GTEx preprocessing pipeline to create expression context.")
