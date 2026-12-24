import numpy as np
import pandas as pd
import pytest
from study import ALL, BASE, ROOT, HISTORY, load, validate, logistic, evaluate, metrics
from reporting import OUT


def test_feature_allowlist_and_no_leakage():
    x, y, comp = load()
    assert list(x) == list(comp) == ALL
    assert ALL == [
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
    ]
    assert len(y) == 614 and y.sum() == 422
    assert x[HISTORY].isna().sum() == 50


@pytest.mark.parametrize(
    "field,bad",
    [
        ("Loan_ID", None),
        ("Loan_Status", "M"),
        ("Credit_History", 3),
        ("LoanAmount", -2),
        ("ApplicantIncome", -1),
    ],
)
def test_invalid_record(field, bad):
    data = pd.read_csv(ROOT / "train.csv")
    data.loc[0, field] = bad
    with pytest.raises(ValueError):
        validate(data, True)


def test_overlapping_ids(tmp_path):
    train = pd.read_csv(ROOT / "train.csv")
    test = pd.read_csv(ROOT / "test.csv")
    test.loc[0, "Loan_ID"] = train.Loan_ID.iloc[0]
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError, match="Overlapping"):
        load(tmp_path)


def test_imputer_trained_on_fit_subset_only():
    x, y, _ = load()
    estimator = logistic().fit(x.iloc[:200], y[:200])
    estimator.predict_proba(x.iloc[200:])
    np.testing.assert_allclose(estimator[0].statistics_, x.iloc[:200].median())


def test_ablation_is_independent_of_history():
    x, y, _ = load()
    original, folds = evaluate(x, y)
    x[HISTORY] = 0
    modified, _ = evaluate(x, y)
    assert HISTORY not in BASE
    np.testing.assert_allclose(original["Four fields"], modified["Four fields"])
    assert not np.allclose(original["With history"], modified["With history"])
    assert (folds.groupby("model").rows.sum() == len(y)).all()


def test_single_class_slice():
    report = metrics(np.array([1, 1]), np.array([1, 0.5]))
    assert report["brier"] == pytest.approx(0.125)
    assert np.isnan(report["auc"])


def test_aggregate_exports_only():
    for path in OUT.glob("*.csv"):
        assert "Loan_ID" not in pd.read_csv(path).columns


def test_interactive_controls():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("loan_prediction (5).py", default_timeout=15).run()
    assert not app.exception
    app.selectbox[0].select("auc")
    app.radio[0].set_value("slices").run()
    assert not app.exception
    assert app.metric[2].value == "0.702"
