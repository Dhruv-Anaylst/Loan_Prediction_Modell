# Design of the historical label study

## What can be measured?

[train.csv](../train.csv) contains 614 decisions, with 422 labeled Y and 192 labeled N. The original source and sampling design are unverified. No repayment outcome or reliable decision timestamp is supplied. The 367 rows in [test.csv](../test.csv) have no labels, so only their input quality is compared. [Quality results](../reports/quality.csv) include 50 missing history flags in the labeled file and 29 in the unlabeled file.

## Comparisons

| Variant | Inputs |
|---|---|
| Prevalence | Training-fold proportion of Y labels |
| Four fields | ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term |
| With history | Same four plus Credit_History |

Unique, disjoint IDs are checked and then discarded. No demographic columns enter the model. Other variables can still act as proxies. The analysis tests feature dependence and cannot determine whether past decisions were equitable.

Each variant uses identical stratified five-fold splits with seed 17. For each logistic fit, median imputation, missingness indicators and standardization are learned inside the training fold. Coefficients use L2 regularization with C = 1. The four-field ablation drops both the history value and its missingness flag. A test perturbs the entire history column and verifies that the ablated model's scores stay unchanged.

## Reading the tables

- **Brier** averages squared differences between the predicted probability and the Y indicator.
- **ROC AUC** measures ranking across both labels. The pooled prior can differ slightly from 0.5 because each fold has a slightly different training proportion.
- **Balanced accuracy** averages recall for both labels at a fixed cutoff of 0.5. No operating threshold is recommended.

[Fold results](../reports/folds.csv) and [history slices](../reports/slices.csv) use one held-out score per labeled row. AUC and balanced accuracy are left blank for single-label slices. These descriptive comparisons share a sample and do not estimate future performance. Before interpreting history as a usable signal, its definition and availability at decision time would need verification.
