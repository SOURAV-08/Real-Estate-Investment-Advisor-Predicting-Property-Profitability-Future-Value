# Real-Estate-Investment-Advisor-Predicting-Property-Profitability-Future-Value
End-to-end Machine Learning pipeline for Indian Housing Price prediction using Random Forest and Gradient Boosting. Includes a comprehensive data integrity audit identifying stochastic variance in synthetic datasets.




# Indian Housing Price Prediction & Data Integrity Audit

## 📌 Project Overview
This project focuses on building a robust Machine Learning pipeline to predict real estate prices across 40+ Indian cities. Beyond model building, this repository demonstrates a professional **Data Quality Audit**, where statistical analysis was used to identify randomization in the source dataset.

## 🛠️ Tech Stack
- **Language:** Python 3.14 (macOS Environment)
- **Libraries:** Pandas, Scikit-Learn, Joblib, NumPy
- **Algorithms:** Linear Regression, Random Forest, Gradient Boosting
- **Preprocessing:** One-Hot Encoding, Robust Scaling, Feature Engineering

## 🚀 Key Features
- **Automated Pipeline:** Modular scripts for preprocessing (`preprocessing.py`) and training (`train_model_v2.py`).
- **Robust Preprocessing:** Implementation of `RobustScaler` to handle high-variance real estate data.
- **Diagnostic Analysis:** Included scripts to calculate feature correlation and city-wise price distribution.
- **Model Persistence:** Saved model artifacts (`.pkl`) for instant deployment and inference.

## 📊 The "Zero Correlation" Discovery
During the evaluation phase, the models yielded an $R^2$ score near zero. A deep-dive audit revealed:
- **Correlation:** A near-zero correlation (0.0035) between house size and price.
- **Data Stochasticity:** Average prices across Tier-1 and Tier-3 cities were found to be nearly identical (~255 Lakhs), indicating a randomized synthetic distribution in the provided dataset.

## 📂 Repository Structure
- `india_housing_prices.csv`: Raw dataset.
- `preprocessing.py`: Data cleaning and feature scaling.
- `train_model_v2.py`: Model training and hyperparameter tuning.
- `housing_model.pkl`: Final trained model.
- `Housing_Analysis_Report_Sourav.pdf`: Comprehensive professional report.
