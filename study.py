"""Measure dependence on a single field when reproducing historical labels."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from reporting import main, page, TEAL, BLUE, INK

BASE = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
HISTORY = "Credit_History"
ALL = BASE + [HISTORY]
ROOT = Path(__file__).parent


def validate(frame, labeled):
    if frame.Loan_ID.isna().any() or frame.Loan_ID.duplicated().any():
        raise ValueError("Expected unique non-null record IDs")
    if labeled and (
        frame.Loan_Status.isna().any() or set(frame.Loan_Status) != {"Y", "N"}
    ):
        raise ValueError("Expected complete Y/N labels")
    if not labeled and "Loan_Status" in frame:
        raise ValueError("Unexpected labels in comparison file")
    if not frame[HISTORY].dropna().isin([0, 1]).all():
        raise ValueError("Expected history codes 0, 1 or missing")
    data = frame[ALL].astype(float)
    if (data < 0).any().any() or np.isinf(data).any().any() or data.isna().all().any():
        raise ValueError("Invalid numeric inputs")
    return data


def load(root=ROOT):
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    x, comparison = validate(train, True), validate(test, False)
    if set(train.Loan_ID) & set(test.Loan_ID):
        raise ValueError("Overlapping IDs")
    return x, train.Loan_Status.eq("Y").astype(int).to_numpy(), comparison


def logistic():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(C=1, max_iter=500),
    )


def metrics(y, p):
    return dict(
        rows=len(y),
        observed=y.mean(),
        mean_score=p.mean(),
        brier=brier_score_loss(y, p),
        auc=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        balanced_accuracy=balanced_accuracy_score(y, p >= 0.5)
        if len(np.unique(y)) == 2
        else np.nan,
    )


def evaluate(x, y):
    """Ablate both history and its missingness flag on identical folds."""
    out = {
        label: np.full(len(y), np.nan)
        for label in ["Prevalence", "Four fields", "With history"]
    }
    folds = []
    for fold, (train, test) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=17).split(x, y), 1
    ):
        out["Prevalence"][test] = y[train].mean()
        for label, columns in [("Four fields", BASE), ("With history", ALL)]:
            model = logistic().fit(x[columns].iloc[train], y[train])
            out[label][test] = model.predict_proba(x[columns].iloc[test])[:, 1]
        for label, p in out.items():
            folds.append(dict(model=label, fold=fold, **metrics(y[test], p[test])))
    return out, pd.DataFrame(folds)


def compute():
    x, y, comparison = load()
    out, folds = evaluate(x, y)
    summary, slices = [], []
    missing = x[HISTORY].isna().to_numpy()
    for name, p in out.items():
        summary.append(dict(model=name, **metrics(y, p)))
        for segment, mask in [("Recorded", ~missing), ("Missing", missing)]:
            slices.append(
                dict(model=name, history=segment, **metrics(y[mask], p[mask]))
            )
    quality = []
    for col in ALL:
        for file, frame in [("Labeled", x), ("Unlabeled", comparison)]:
            quality.append(
                dict(
                    field=col,
                    file=file,
                    rows=len(frame),
                    missing=frame[col].isna().sum(),
                    missing_rate=frame[col].isna().mean(),
                    median_observed=frame[col].median(),
                )
            )
    return {
        "summary": pd.DataFrame(summary),
        "folds": folds,
        "slices": pd.DataFrame(slices),
        "quality": pd.DataFrame(quality),
    }


def plot(tables):
    fig, left, right = page(
        "Historical loan labels    /    Feature ablation",
        "What changes when the history field is removed?",
        "Five shared test folds. Smaller Brier scores mean lower squared probability error. Only the labeled file enters model fitting.",
    )
    s = tables["summary"]
    bars = left.barh(np.arange(3), s.brier, height=0.52, color=[INK, BLUE, TEAL])
    left.bar_label(bars, fmt="%.3f", padding=6)
    left.set(
        yticks=np.arange(3),
        yticklabels=["Prior", "Four fields", "+ History"],
        xlabel="Brier score",
        xlim=(0, 0.28),
    )
    left.invert_yaxis()
    left.set_title("All labeled rows", loc="left")
    left.grid(axis="y", visible=False)
    by = tables["slices"]
    labels = ["Recorded", "Missing"]
    for i, (name, color) in enumerate([("Four fields", BLUE), ("With history", TEAL)]):
        frame = by[by.model == name].set_index("history").loc[labels]
        bars = right.bar(
            np.arange(2) + 0.36 * i, frame.brier, width=0.30, color=color, label=name
        )
        right.bar_label(bars, fmt="%.3f", padding=4)
    right.set(
        xticks=np.arange(2) + 0.18,
        xticklabels=[f"{k}  ·  n = {frame.loc[k, 'rows']}" for k in labels],
        ylim=(0, 0.32),
        xlabel="History field availability",
        ylabel="Brier score",
    )
    right.grid(axis="x", visible=False)
    right.legend(ncol=2, loc="upper left")
    right.set_title("Error by field availability", loc="left")
    return fig


if __name__ == "__main__":
    main(compute, plot)
