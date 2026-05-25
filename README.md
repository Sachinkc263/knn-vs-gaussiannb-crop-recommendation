# Crop Recommendation System using KNN and Gaussian Naive Bayes

## Project Overview

This project compares K-Nearest Neighbors (KNN) and Gaussian Naive Bayes for crop recommendation using soil and environmental data.

The project demonstrates:
- Exploratory Data Analysis (EDA)
- Feature Scaling
- Label Encoding
- Hyperparameter Tuning
- Cross Validation
- Model Evaluation
- Confusion Matrix Analysis

---

## Dataset

data/raw/Crop_recommendation.csv

---

## Project Structure

```text
crop_recommendation_project/
│
├── data/
│   └── raw/
│       └── Crop_recommendation.csv
│
├── notebooks/
│   └── exploration.ipynb
│
├── reports/
│   └── figures/
│
├── models/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── run.py
├── requirements.txt
└── README.md
```
---

## Create Virtual Environment (Recommended)

It is recommended to use a virtual environment to keep project dependencies isolated.

### Create Virtual Environment

#### Windows

```bash
python -m venv venv
```

#### Linux / Mac

```bash
python3 -m venv venv
```

---

### Activate Virtual Environment

#### Windows (PowerShell)

```bash
.\venv\Scripts\activate
```

#### Windows (CMD)

```bash
venv\Scripts\activate
```

#### Linux / Mac

```bash
source venv/bin/activate
```

After activation, you should see:

```bash
(venv)
```

at the beginning of your terminal.

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Project

```bash
python run.py
```

---

## Generated Outputs

- Feature Distribution Plot
- Correlation Heatmap
- Scaling Visualizations
- Confusion Matrix
- Accuracy Comparison Chart
- Saved ML Models

---

