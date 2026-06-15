# Diabetes Readmission Comparative Study

## Overview

This repository presents a comparative study of machine learning and deep learning approaches for predicting 30-day hospital readmissions among diabetic patients.

The study evaluates two complementary approaches:

1. A feature-engineered Artificial Neural Network (ANN) built on a reduced feature set.
2. A production-style machine learning pipeline using the original UCI Diabetes 130-US Hospitals dataset.

The objective is to identify high-risk patients before discharge and compare the effectiveness of different predictive modeling techniques.

---

## Dataset

Source: UCI Machine Learning Repository

Dataset: Diabetes 130-US Hospitals for Years 1999–2008

| Metric             |     Value |
| ------------------ | --------: |
| Patient Encounters |   101,766 |
| Hospitals          |       130 |
| Original Features  |        50 |
| Study Period       | 1999–2008 |

### Target Variable

| Value | Description                               |
| ----- | ----------------------------------------- |
| 1     | Readmitted within 30 days (<30)           |
| 0     | Not readmitted within 30 days (>30 or NO) |

---

## Repository Structure

```text
diabetes-readmission-comparative-study/

├── reduced-feature-ann/
│
├── original-dataset-pipeline/
│
└── README.md
```

---

## Study 1: Reduced Feature Deep Learning Approach

Location:

```text
reduced-feature-ann/
```

This study focuses on feature engineering and neural network performance using a reduced feature dataset.

### Best Result

| Model               | ROC-AUC |
| ------------------- | ------: |
| Reduced Feature ANN |   0.632 |

---

## Study 2: Original Dataset Machine Learning Pipeline

Location:

```text
original-dataset-pipeline/
```

Models evaluated:

* ANN (10,7)
* ANN (64,32)
* Logistic Regression
* PCA + Logistic Regression
* Random Forest

Pipeline components:

* Data Cleaning
* Feature Engineering
* One-Hot Encoding
* Scaling
* SMOTE Balancing
* PCA
* Threshold Optimization
* Feature Importance Analysis

---

## Model Performance Comparison

| Model                            | ROC-AUC | Recall | F1 Score |
| -------------------------------- | ------: | -----: | -------: |
| ANN (10,7)                       |   0.566 |  0.262 |    0.191 |
| ANN (64,32)                      |   0.571 |  0.129 |    0.143 |
| Logistic Regression              |   0.634 |  0.547 |    0.251 |
| PCA + Logistic Regression        |   0.633 |  0.535 |    0.248 |
| Random Forest (Threshold = 0.15) |   0.653 |  0.624 |    0.255 |
| Reduced Feature ANN              |   0.632 |  0.505 |    0.253 |

---

## ROC-AUC Comparison

![ROC-AUC Comparison](original-dataset-pipeline/diabetes-readmission-pipeline/outputs/model_comparison_auc.png)

---

## Recall Comparison

![Recall Comparison](original-dataset-pipeline/diabetes-readmission-pipeline/outputs/model_comparison_recall.png)

---

## Random Forest Feature Importance

![Feature Importance](original-dataset-pipeline/diabetes-readmission-pipeline/outputs/rf_feature_importance.png)

---

## Key Findings

* Random Forest achieved the highest ROC-AUC (0.653) and Recall (0.624).
* Feature engineering improved ANN performance from 0.566 to 0.632 ROC-AUC.
* PCA reduced dimensionality from 2,363 encoded features to 162 principal components while maintaining nearly identical predictive performance.
* Tree-based ensemble methods outperformed neural networks on this structured healthcare dataset.
* Previous inpatient visits, discharge disposition, hospital stay duration, medication burden, and age emerged as the strongest predictors of readmission.

---

## Technologies

### Programming

* Python

### Data Processing

* Pandas
* NumPy

### Machine Learning

* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* Logistic Regression
* Random Forest
* PCA

### Deep Learning

* TensorFlow
* Keras

### Visualization

* Matplotlib

### Development Tools

* Git
* GitHub
* Visual Studio Code

---

## Business Impact

The final model demonstrates how machine learning can be used to identify diabetic patients at high risk of readmission before discharge. Such predictions can support targeted interventions, improve patient outcomes, and reduce avoidable healthcare costs.

---



