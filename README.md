# Hospital Readmission Prediction & Risk Analysis

## Project Overview

Hospital readmissions are a major challenge for healthcare systems because they increase costs and often indicate gaps in patient care. The goal of this project was to analyze historical patient encounter data and develop machine learning models capable of identifying patients at high risk of being readmitted within 30 days of discharge.

This project demonstrates the complete data science workflow, including data cleaning, exploratory data analysis (EDA), SQL integration, predictive modeling, model explainability, and business impact analysis.

---

## Dataset

* 101,766 patient encounters
* 50 original variables
* 95,673 cleaned observations after validation
* Target variable:

  * Readmitted within 30 days (Yes/No)

---

## Technologies Used

* Python
* Pandas
* NumPy
* SQLite
* Matplotlib
* Scikit-learn
* XGBoost
* SHAP

---

## Project Workflow

### 1. Data Ingestion & Storage

* Loaded raw healthcare data
* Performed validation checks
* Stored cleaned data in SQLite for analysis

### 2. Data Quality Assessment

* Missing value analysis
* Duplicate record detection
* Outlier identification
* Class distribution assessment

### 3. Exploratory Data Analysis

Key questions explored:

* Which age groups have the highest readmission rates?
* How do prior inpatient visits affect readmission risk?
* What is the relationship between insulin treatment and readmissions?
* Which patient segments represent the highest risk?

### 4. Predictive Modeling

Three machine learning models were evaluated:

| Model               | AUC-ROC |
| ------------------- | ------- |
| Logistic Regression | 0.648   |
| Random Forest       | 0.655   |
| XGBoost             | 0.664   |

XGBoost achieved the strongest predictive performance.

### 5. Model Explainability

SHAP values were used to identify the most influential predictors contributing to readmission risk.

Key drivers included:

* Prior inpatient visits
* Number of medications
* Time spent in hospital
* Number of diagnoses
* Age

### 6. Business Impact Analysis

The project estimates potential healthcare savings through targeted interventions for high-risk patients.

Benefits include:

* Reduced avoidable readmissions
* Improved patient outcomes
* Better allocation of hospital resources
* Potential cost savings exceeding $1 million annually

---

## Results

* Built an end-to-end healthcare analytics solution.
* Developed machine learning models capable of identifying high-risk patients.
* Achieved an AUC-ROC score of 0.664 using XGBoost.
* Applied SHAP explainability techniques to improve model transparency.
* Generated actionable insights for healthcare decision-makers.

---

## Author

Joao Henrique Fraga Benvenutti

Data Science Major | Computer Science Minor

Luther College
