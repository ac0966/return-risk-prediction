# 🛍️ Return Risk Prediction — Online Retail II

Predict which online purchases are most likely to be returned using real e-commerce transaction data and a calibrated machine learning model.

---

## 📘 Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Key Features](#key-features)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Example Visualizations](#example-visualizations)
- [Tech Stack](#tech-stack)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 🧠 Project Overview

This repository contains a **lightweight, end-to-end data science project** that models the risk of a product being returned after purchase.  
It’s based on the [UCI Online Retail II Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II) and is designed for recent ML learners who want to showcase clean, explainable, and reproducible work.

The goal is to:
- Predict the **probability of return** for each transaction.
- Demonstrate **good feature engineering** and **model calibration**.
- Provide **narrative explanations** of every analytical step.

---

## 📦 Dataset

**Source:** UCI Machine Learning Repository — Online Retail II  
**File:** `online_retail_II.xlsx`

The dataset contains all transactions from a UK-based non-store retailer between **December 2009 and December 2011**.

| Column | Description |
|---------|-------------|
| Invoice | Invoice number (prefix `C` = credit note / return) |
| StockCode | Product code |
| Description | Product description |
| Quantity | Number of units purchased |
| InvoiceDate | Date and time of purchase |
| Price | Unit price |
| Customer ID | Unique customer identifier |
| Country | Country of customer |

You can download it directly from the [UCI dataset page](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II) and place the Excel file in a local `data/` directory.

---

## ✨ Key Features

- **Data cleaning and labeling:** merges both yearly sheets and builds a binary `Returned` flag by detecting later credit notes.  
- **Feature engineering:** creates customer RFM metrics, product-level aggregates, and temporal patterns.  
- **Modeling:** uses a calibrated gradient boosted tree to predict return probabilities.  
- **Evaluation:** reports average precision and Brier score, and visualizes precision–recall and calibration curves.  
- **Explainable workflow:** every notebook includes human-readable explanations of what and why each step is done.

---

## 📁 Repository Structure

```
return_risk_scoring_project/
│
├── data/
│   └── online_retail_II.xlsx          # Raw dataset (download separately)
│
├── notebooks/
│   ├── 01_prepare_and_label.ipynb     # Cleans data and creates return labels
│   └── 02_model_and_explain.ipynb     # Trains model and interprets results
│
├── src/
│   ├── data_io.py                     # Reading Excel and data handling
│   ├── utils.py                       # Cleaning and SKU-level statistics
│   ├── labeling.py                    # Label creation logic
│   ├── features.py                    # Feature engineering
│   ├── modeling.py                    # Model pipeline and calibration
│   ├── evaluation.py                  # Metrics and plots
│   └── config.py                      # Project parameters
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/yourusername/return-risk-prediction.git
cd return-risk-prediction
pip install -r requirements.txt
```

Then download the dataset and place it under the `data/` folder.

---

## 🚀 Usage

Run the notebooks in order:

1. **Data preparation**
   ```bash
   jupyter notebook notebooks/01_prepare_and_label.ipynb
   ```
   - Loads both Excel sheets  
   - Cleans and merges data  
   - Builds the `Returned` label  
   - Saves `labeled_purchases.parquet`

2. **Modeling and explanation**
   ```bash
   jupyter notebook notebooks/02_model_and_explain.ipynb
   ```
   - Builds features  
   - Trains and calibrates the model  
   - Evaluates metrics and visualizations  

---

## 📊 Results

Example results on the test set:

| Metric | Value | Interpretation |
|---------|--------|----------------|
| **Average Precision** | 0.175 | The model is about seventeen times better than random at ranking likely returns. |
| **Brier Score** | 0.022 | Predicted probabilities match real-world frequencies closely. |

These values indicate a well-calibrated and discriminative model.

---

## 🖼️ Example Visualizations

- **Precision–Recall Curve:** shows how effectively the model identifies returns among all predictions.  
- **Calibration Curve:** confirms that predicted probabilities correspond to observed outcomes.  

Both visualizations are automatically generated in the modeling notebook.

---

## 🧰 Tech Stack

- **Python 3.9+**
- **pandas**, **NumPy**
- **scikit-learn**
- **matplotlib**
- **XGBoost**
- **Jupyter Notebooks**

---

## 🔮 Future Improvements

- Add SHAP-based feature importance analysis  
- Try temporal validation to simulate deployment  
- Create a lightweight Streamlit dashboard for scoring 

---

## 👤 Author

Akshay Choudhary  
[LinkedIn](https://www.linkedin.com/in/akshay-choudhary-44b09880/) | [GitHub](https://github.com/ac0966)

---

## ⭐ Acknowledgments

- Dataset courtesy of the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail+II)  
- Inspiration from real-world e-commerce analytics problems  
- Designed as a learning project for analysts entering machine learning
