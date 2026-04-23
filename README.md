# Fraud Detection System

A machine learning pipeline for detecting fraudulent transactions using engineered behavioural features and dual-model classification.

## Overview

This project builds an end-to-end fraud detection system trained on e-commerce transaction data. It combines feature engineering grounded in fraud domain knowledge with two independent classifiers — a Multilayer Perceptron and an XGBoost model — both tuned to handle class imbalance. The models converge to consistent results, providing cross-validation of predictions across architectures.

## Results

| Model | Precision (fraud) | Recall (fraud) | F1 (fraud) | Accuracy |
|-------|------------------|----------------|------------|----------|
| MLP   | 0.58             | 0.71           | 0.64       | 92%      |
| XGB   | 0.57             | 0.71           | 0.63       | 92%      |

Both models independently achieve 71% recall on fraudulent transactions against a heavily imbalanced dataset (~10:1 class ratio).

## Project Structure

```
├── data/
│   └── Fraud_Data.csv
├── models/
│   ├── mlp_model.pkl
│   ├── xgb_model.pkl
│   ├── scaler.pkl
│   ├── x_test_scaled.pkl
│   └── y_test.pkl
├── preprocess.py
├── train.py
├── evaluate.py
└── README.md
```

## Features Engineered

**Temporal**
- `transfer_time_interval` — time in hours between account signup and first purchase
- `is_great_risk` — binary flag for purchases made within 10 seconds of signup

**Demographic**
- `sex` — binary encoded (M=1, F=0)
- `is_young` — binary flag for users below the 90th age percentile

**Behavioural (aggregation)**
- `accounts_per_devices` — number of distinct accounts sharing the same device
- `accounts_per_location` — number of distinct accounts sharing the same IP address
- `multiple_accounts_per_device_and_location` — binary flag for accounts sharing both device and IP

**Categorical**
- One-hot encoded `source` and `browser` columns

Since each user maps to exactly one transaction, device and IP repetitions exclusively indicate shared infrastructure across different users — a strong fraud signal.

## Installation

```bash
pip install pandas scikit-learn xgboost joblib numpy
```

## Usage

**1. Preprocess and train**
```bash
python train.py
```

Trains both models and saves them along with the scaler and test data to `./models/`.

**2. Evaluate**
```bash
python evaluate.py
```

Prints classification report, confusion matrix, and F1 score for each model.

## Methodology

### Class imbalance handling
The dataset has a ~10:1 negative-to-positive class ratio. Two complementary strategies are used:

- **MLP** — custom sample weights (`y == 1` weighted 3x) passed at fit time via `sample_weight`
- **XGB** — `scale_pos_weight` set to the negative/positive class ratio (~9.6)

### Models

**MLPClassifier**
```
Architecture : 160 → 80 → 40
Regularisation : L2 alpha = 0.001
Learning rate : 0.0001
Early stopping : enabled
```

**XGBClassifier**
```
Estimators    : 500
Max depth     : 6
Learning rate : 0.05
Pos weight    : ~9.6 (fraud ratio)
```

### Threshold
Both models use `predict_proba()` with a 0.35 decision threshold rather than the default 0.5, shifting the precision-recall tradeoff toward higher fraud recall.

## Author

**Oyewole Enititayo**

## License

MIT
