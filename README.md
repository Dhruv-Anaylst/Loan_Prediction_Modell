# Loan status • How much does one field matter?

[**Interactive case**](https://dhruvagnihotri.cv/projects/#missing-data-analysis) · [Check fold stability](insights/) · [One-page PDF](PROJECT-BRIEF.pdf)

The data record historical Y/N labels. A model with four numeric inputs barely distinguishes them. Adding `Credit_History` and its missing-value indicator reduces held-out Brier error from **0.2177 to 0.1537**. Almost all of that improvement occurs where the field is populated.

![Brier errors across all records and the recorded and missing history groups](reports/study.png)

| Five-fold comparison | Brier ↓ | ROC AUC ↑ | Balanced accuracy ↑ |
|---|---:|---:|---:|
| Training prevalence | 0.2149 | 0.4955 | 0.5000 |
| Four fields | 0.2177 | 0.4701 | 0.4983 |
| With history | 0.1537 | 0.7023 | 0.7029 |

**Why the average can mislead**

On 564 rows with a recorded history flag, Brier error falls by 0.0696. On the 50 rows missing it, the drop is just 0.0015. The smaller group offers limited evidence. This study cannot establish repayment risk, eligibility, fairness or the cause of a decision.

[Method and assumptions](docs/METHOD.md) · [Summary](reports/summary.csv) · [Missingness analysis](reports/slices.csv) · [Input quality](reports/quality.csv) · [Checks](.github/workflows/verify.yml)

## Run locally

Use Python 3.11 in an activated virtual environment at the repository root.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python study.py --check
python -m streamlit run "loan_prediction (5).py"
```

`--check` refits the models and compares all report tables within numerical tolerance. It also checks the published PNG's dimensions and readability. Run `python study.py` to regenerate [the report files](reports/).

Switch the dashboard from folds to history availability and compare Brier error with ranking performance. All controls use aggregate reports. The app accepts no applicant data.

## Scope and history

The current entrypoint replaces individual approval predictions with model diagnostics. The previous Streamlit code is archived in [legacy](legacy/). Original notebooks, submission files, the notebook export and historical model artifact remain for provenance. The modern [study](study.py) neither unpickles artifacts nor uses historical submission predictions as ground truth. Its supported dependencies are in `requirements.txt`.
