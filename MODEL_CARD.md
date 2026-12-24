# Model Card — Customer Churn ANN

## Model

A feed-forward artificial neural network (64-32-16-8-4-2-1) that predicts
whether a telecom customer will churn, trained in `Main.ipynb`.

## Data

- Telco Customer Churn dataset, 7,043 rows, included in this repository as
  `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
- Categorical columns are label/one-hot encoded before training; numeric
  columns are scaled.

## Reported results

- Test Loss 0.3937, Test Accuracy 81.73% as recorded in the notebook.
- Important caveat: `model.evaluate` in the notebook runs on the full
  encoded dataset rather than a separate held-out test split, and
  validation accuracy during training was roughly 79.7–80.6%. Treat the
  headline figures as indicative, not as a clean generalisation estimate.
  A proper held-out split (or cross-validation) is the obvious next step
  before comparing this model against alternatives.

## Intended use

- Learning and demonstration: showing how an ANN can be applied to a
  tabular classification problem end to end.
- Not intended for production churn decisions. The evaluation caveat
  above, the age of the dataset, and the absence of fairness checks
  across customer groups all need addressing first.

## Limitations

- No held-out test evaluation yet (see above).
- No calibration check: predicted probabilities have not been verified
  against observed churn rates.
- Class imbalance (churners are the minority) is not handled explicitly,
  so accuracy alone can flatter the model; precision/recall for the
  churn class would be more informative.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

Run the cells top to bottom; the notebook loads the CSV from this
repository.
