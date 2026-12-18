# Customer Churn Prediction with ANN

Predict whether a telecom customer will churn (leave the service) using a
feedforward artificial neural network built with TensorFlow/Keras.

## Problem

Customer churn is expensive: keeping an existing customer costs far less
than winning a new one. Given a customer's contract, services and billing
history, the model predicts churn so the business can act before the
customer leaves.

## Dataset

The [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(`WA_Fn-UseC_-Telco-Customer-Churn.csv`, included in this repo):

- 7,043 customers, 21 columns
- Features: tenure, contract type, internet service, online security/backup,
  device protection, tech support, streaming TV/movies, payment method,
  monthly and total charges, and demographics
- Target: `Churn` (Yes/No)

## Approach

1. **Cleaning** — `TotalCharges` converted to numeric; missing values handled.
2. **Encoding** — categorical features label/one-hot encoded, target binary encoded.
3. **Scaling** — features standardised with `StandardScaler`.
4. **Split** — training uses a 20% validation split during fitting.

## Model

A Keras `Sequential` network (4,329 trainable parameters):

| Layer | Units | Activation |
| ----- | ----- | ---------- |
| Dense | 64 | ReLU |
| Dense | 32 | ReLU |
| Dense | 16 | ReLU |
| Dense | 8 | ReLU |
| Dense | 4 | ReLU |
| Dense | 2 | ReLU |
| Dense | 1 | Sigmoid |

- Loss: binary cross-entropy
- Optimiser: Adam
- Training: 100 epochs, batch size 32

## Results

As reported by `model.evaluate` in `Main.ipynb`:

| Metric | Value |
| ------ | ----- |
| Test loss | 0.3937 |
| Test accuracy | 81.73% |

Validation accuracy during training held around 79.7–80.6%, so the model
generalises about as well as it fits. Note that `model.evaluate` in the
notebook runs on the full encoded dataset rather than a separate held-out
test split, so the figures above are indicative; a proper held-out split
would give a cleaner estimate of performance on unseen customers.
The network is small and the classes
are imbalanced (about 27% churn), so precision/recall per class and class
weighting are the natural next improvements.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook Main.ipynb
```

Run the cells top to bottom. The notebook loads
`WA_Fn-UseC_-Telco-Customer-Churn.csv` from this repo, so no path changes
are needed.

## Files

- `Main.ipynb` — full pipeline: exploration, preprocessing, model, training, evaluation
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — Telco Customer Churn dataset
- `requirements.txt` — Python dependencies
