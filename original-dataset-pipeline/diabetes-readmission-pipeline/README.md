# 🏥 Diabetes Readmission Prediction Pipeline

## Predicting 30-Day Hospital Readmissions Using Machine Learning

This project develops and evaluates multiple machine learning models to predict **30-day hospital readmissions among diabetic patients** using the UCI Diabetes 130-US Hospitals Dataset. The objective is to identify patients at high risk of readmission before discharge, enabling healthcare providers to implement targeted interventions and reduce avoidable hospital returns.

---

## 🎯 Business Problem

Hospital readmissions represent a significant challenge for healthcare systems due to increased costs, resource utilization, and adverse patient outcomes.

For diabetic patients, early identification of individuals at risk of readmission can support:

* Improved discharge planning
* Enhanced care coordination
* Reduced healthcare costs
* Better patient outcomes
* More efficient allocation of clinical resources

This project explores whether machine learning can effectively predict readmissions using demographic, clinical, medication, and hospitalization information.

---

## 📊 Dataset

**Source:** UCI Machine Learning Repository

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008

### Dataset Statistics

| Metric                        |     Value |
| ----------------------------- | --------: |
| Patient Encounters            |   101,766 |
| Hospitals                     |       130 |
| Original Features             |        50 |
| Encoded Features              |     2,363 |
| PCA Components (95% Variance) |       162 |
| Study Period                  | 1999–2008 |

### Target Variable

| Value | Meaning                                   |
| ----- | ----------------------------------------- |
| 1     | Readmitted within 30 days (<30)           |
| 0     | Not readmitted within 30 days (>30 or NO) |

---

## ⚙️ Machine Learning Pipeline

```text
Raw Data
    ↓
Data Cleaning
    ↓
Feature Engineering
    ↓
One-Hot Encoding
    ↓
Scaling
    ↓
SMOTE Balancing
    ↓
Model Training
    ↓
Threshold Optimization
    ↓
Performance Evaluation
```

### Key Preprocessing Steps

* Removed identifier variables
* Missing value handling
* One-hot encoding of categorical variables
* Standardization of numerical features
* SMOTE oversampling for class imbalance
* PCA dimensionality reduction experiment
* Threshold tuning for healthcare-focused recall optimization

---

## 🤖 Models Evaluated

### 1. Artificial Neural Network (ANN)

* Hidden Layers: (10, 7)

### 2. Enhanced ANN

* Hidden Layers: (64, 32)

### 3. Logistic Regression

### 4. PCA + Logistic Regression

### 5. Random Forest

### 6. Reduced Feature ANN (Feature-Engineered Dataset)

---

## 📈 Model Performance Comparison

| Model                            |   ROC-AUC |    Recall |  F1 Score |
| -------------------------------- | --------: | --------: | --------: |
| ANN (10,7)                       |     0.566 |     0.262 |     0.191 |
| ANN (64,32)                      |     0.571 |     0.129 |     0.143 |
| Logistic Regression              |     0.634 |     0.547 |     0.251 |
| PCA + Logistic Regression        |     0.633 |     0.535 |     0.248 |
| Random Forest (Threshold = 0.15) | **0.653** | **0.624** | **0.255** |
| Reduced Feature ANN              |     0.632 |     0.505 |     0.253 |

---

## 📊 ROC-AUC Comparison

![ROC-AUC Comparison](outputs/model_comparison_auc.png)

---

## 📊 Recall Comparison

![Recall Comparison](outputs/model_comparison_recall.png)

---

## 🌳 Random Forest Feature Importance

![Feature Importance](outputs/rf_feature_importance.png)

---

## 🔍 Key Findings

### Best Overall Model

🏆 **Random Forest**

Performance after threshold optimization:

* ROC-AUC: **0.653**
* Recall: **0.624**
* F1 Score: **0.255**

### Feature Engineering Impact

Feature engineering improved ANN performance:

* Original ANN ROC-AUC: **0.566**
* Reduced Feature ANN ROC-AUC: **0.632**

Improvement:

**+11.7% increase in ROC-AUC**

### PCA Findings

PCA reduced dimensionality from:

* 2,363 encoded features
* to 162 principal components

while maintaining nearly identical predictive performance.

### Model Selection Insights

Tree-based methods outperformed neural networks on this structured healthcare dataset, highlighting the importance of selecting algorithms that align with the underlying data characteristics.

---

## 🔑 Top Predictors of Readmission

Random Forest identified the following variables as the strongest predictors:

1. Previous inpatient visits
2. Discharge disposition
3. Length of hospital stay
4. Number of procedures
5. Number of medications
6. Number of diagnoses
7. Admission type
8. Patient age

These findings are consistent with established healthcare readmission research.

---

## 🛠 Technologies Used

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* Random Forest
* Logistic Regression
* Neural Networks
* PCA

### Visualization

* Matplotlib

### Development

* VS Code
* Git
* GitHub

---

## 📂 Repository Structure

```text
diabetes-readmission-pipeline/
│
├── data/
├── models/
├── outputs/
├── scripts/
│
├── main.py
├── rf_main.py
├── lr_main.py
├── pca_lr_main.py
│
├── README.md
└── requirements.txt
```

---

## 🚀 Business Impact

This solution demonstrates how machine learning can be used to identify high-risk diabetic patients before discharge. By proactively targeting patients likely to return within 30 days, healthcare organizations can improve patient outcomes while reducing avoidable costs associated with readmissions.

---

## 👨‍💻 Author

**Olalekan Michael Ogunsola**

M.S. Business Analytics (AI Concentration)
University of Louisville

Interests:

* Machine Learning
* Healthcare Analytics
* Predictive Modeling
* Operations Research
* Generative & Agentic AI
