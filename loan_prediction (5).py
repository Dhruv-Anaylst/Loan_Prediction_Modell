"""Interactive audit of aggregate, out-of-fold predictions."""

from pathlib import Path
import pandas as pd
import streamlit as st


def table(frame, hide_index=False):
    markup = frame.to_html(
        escape=True,
        index=not hide_index,
        border=0,
        na_rep="—",
        float_format=lambda x: f"{x:,.4f}",
    )
    st.html(
        '<div style="overflow:auto;max-height:380px;font-size:.9rem">'
        + markup
        + "</div>"
    )


OUT = Path(__file__).resolve().parent / "reports"
st.set_page_config(page_title="Historical labels | Feature audit", layout="wide")
st.caption("LOAN STATUS   /   FEATURE ABLATION")
st.title("What did the model learn from past decisions?")
st.write(
    "The label records a past decision. These comparisons cannot establish repayment, eligibility or fairness. No applicant data is collected."
)
metric = st.sidebar.selectbox("Metric", ["brier", "balanced_accuracy", "auc"])
st.sidebar.write(
    {
        "brier": "Mean squared probability error. Lower is better.",
        "balanced_accuracy": "Mean class recall at the fixed 0.5 cutoff. Higher is better.",
        "auc": "Pairwise ranking accuracy. Higher is better.",
    }[metric]
)
summary = pd.read_csv(OUT / "summary.csv")
for panel, (_, row) in zip(st.columns(3), summary.iterrows()):
    panel.metric(row.model, f"{row[metric]:.3f}")
st.image(str(OUT / "study.png"), use_container_width=True)
st.caption(
    "The figure always shows Brier score. Select another metric to compare the tables."
)
st.subheader("Compare by fold or history availability")
by = st.radio("Breakdown", ["folds", "slices"], horizontal=True)
frame = pd.read_csv(OUT / f"{by}.csv")
key = "fold" if by == "folds" else "history"
table(frame.pivot(index=[key, "rows"], columns="model", values=metric).round(4))
st.subheader("Input quality")
st.caption("The unlabeled file contributes to this comparison only.")
table(pd.read_csv(OUT / "quality.csv").round(4), hide_index=True)
