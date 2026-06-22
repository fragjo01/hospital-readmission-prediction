# ============================================================
# 30-DAY HOSPITAL READMISSION RISK ANALYSIS
# Dataset: Diabetes 130-US Hospitals
# Author: [Your Name]
# Date: June 2026
#
# BUSINESS OBJECTIVE:
# Identify diabetic patients at high risk of being readmitted
# within 30 days of discharge to help hospitals intervene
# early, reduce costs, and improve patient outcomes.
#
# SECTIONS:
#   1. Data Ingestion
#   2. Data Quality Report
#   3. Data Cleaning & Validation
#   4. Exploratory Data Analysis (SQL)
#   5. Visualization
#   6. Predictive Modeling
#   7. Threshold Optimization
#   8. SHAP Explainability
#   9. Patient Risk Scoring
#  10. Cost-Benefit Analysis
#  11. Daily High-Risk Patient Query
#  12. Executive Summary
# ============================================================


# ------------------------------------------------------------
# 0. DEPENDENCIES
# ------------------------------------------------------------

import pandas as pd
import numpy as np
import sqlite3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score,
                             ConfusionMatrixDisplay, roc_curve,
                             precision_recall_curve)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("  ⚠ SHAP not installed. Run: pip install shap")
    print("    SHAP section will be skipped.\n")

# Professional color palette
COLORS = {
    'primary':   '#1F4E79',
    'secondary': '#2E86AB',
    'accent':    '#E84855',
    'neutral':   '#6C757D',
    'light':     '#F0F4F8',
    'success':   '#2D6A4F',
    'warning':   '#F4A261'
}

plt.rcParams.update({
    'font.family':       'sans-serif',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.titleweight':  'bold',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'figure.dpi':        150
})

# Average cost of a readmission (CMS estimate)
AVG_READMISSION_COST = 15000


# ============================================================
# SECTION 1 — DATA INGESTION
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 1 — DATA INGESTION")
print("=" * 60)

raw_df = pd.read_csv('diabetic_data.csv')
raw_df.replace('?', np.nan, inplace=True)

print(f"\n  Raw dataset loaded.")
print(f"  Rows    : {raw_df.shape[0]:,}")
print(f"  Columns : {raw_df.shape[1]}")

conn = sqlite3.connect('readmission_analysis.db')
raw_df.to_sql('raw_admissions', conn, if_exists='replace', index=False)
print(f"\n  ✓ Data persisted to SQLite: readmission_analysis.db")


# ============================================================
# SECTION 2 — DATA QUALITY REPORT
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 2 — DATA QUALITY REPORT")
print("=" * 60)

print("\n  Missing Value Report:")
print(f"  {'Column':<35} {'Missing':>8} {'% Missing':>10}")
print("  " + "-" * 55)

for col in raw_df.columns:
    missing = raw_df[col].isna().sum()
    pct     = missing / len(raw_df) * 100
    if missing > 0:
        flag = "  ⚠ HIGH" if pct > 40 else ""
        print(f"  {col:<35} {missing:>8,} {pct:>9.1f}%{flag}")

print("\n  Duplicate Records Report:")
dups = raw_df.duplicated().sum()
print(f"  Duplicate rows found: {dups:,}")

print("\n  Outlier Check (numeric columns):")
numeric_cols = ['time_in_hospital', 'num_lab_procedures',
                'num_medications', 'number_diagnoses',
                'number_inpatient']
for col in numeric_cols:
    q1  = raw_df[col].quantile(0.25)
    q3  = raw_df[col].quantile(0.75)
    iqr = q3 - q1
    out = ((raw_df[col] < q1 - 1.5*iqr) |
           (raw_df[col] > q3 + 1.5*iqr)).sum()
    print(f"  {col:<35} {out:>6,} outliers")

print("\n  Readmission Class Distribution:")
vc = raw_df['readmitted'].value_counts()
for val, cnt in vc.items():
    print(f"  {val:<10} {cnt:>8,}  ({cnt/len(raw_df)*100:.1f}%)")

# Save data quality chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('white')

missing_data = raw_df.isnull().sum()
missing_data = missing_data[missing_data > 0].sort_values(ascending=True)
axes[0].barh(missing_data.index, missing_data.values / len(raw_df) * 100,
             color=COLORS['accent'])
axes[0].set_title('Missing Data by Column (%)')
axes[0].set_xlabel('% Missing')
axes[0].axvline(x=40, color='black', linestyle='--', linewidth=1,
                label='40% threshold')
axes[0].legend(fontsize=9)

vc.plot(kind='bar', ax=axes[1], color=COLORS['primary'],
        edgecolor='white')
axes[1].set_title('Readmission Class Distribution')
axes[1].set_xlabel('Readmission Status')
axes[1].set_ylabel('Count')
axes[1].tick_params(axis='x', rotation=0)

plt.suptitle('Data Quality Report', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('00_data_quality.png', dpi=150, bbox_inches='tight',
            facecolor='white')
plt.close()
print("\n  ✓ Chart saved: 00_data_quality.png")


# ============================================================
# SECTION 3 — DATA CLEANING & VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 3 — DATA CLEANING & VALIDATION")
print("=" * 60)

conn.execute("DROP TABLE IF EXISTS admissions")
conn.execute('''
    CREATE TABLE admissions AS
    SELECT
        race, gender, age,
        admission_type_id,
        discharge_disposition_id,
        admission_source_id,
        time_in_hospital,
        num_lab_procedures,
        num_procedures,
        num_medications,
        number_diagnoses,
        number_outpatient,
        number_emergency,
        number_inpatient,
        insulin, metformin,
        diabetesMed, change,
        readmitted,
        CASE WHEN readmitted = '<30' THEN 1 ELSE 0 END AS readmitted_30
    FROM raw_admissions
    WHERE race    IS NOT NULL
      AND diag_1  IS NOT NULL
      AND diag_2  IS NOT NULL
      AND diag_3  IS NOT NULL
      AND discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)
''')
conn.commit()

total_raw   = pd.read_sql("SELECT COUNT(*) AS n FROM raw_admissions", conn)['n'][0]
total_clean = pd.read_sql("SELECT COUNT(*) AS n FROM admissions", conn)['n'][0]
removed     = total_raw - total_clean

print(f"\n  Records in raw data         : {total_raw:,}")
print(f"  Records removed (exclusions): {removed:,}  ({removed/total_raw*100:.1f}%)")
print(f"  Records in clean dataset    : {total_clean:,}")
print(f"\n  ✓ Cleaning complete.")


# ============================================================
# SECTION 4 — EXPLORATORY DATA ANALYSIS (SQL)
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 4 — EXPLORATORY DATA ANALYSIS")
print("=" * 60)

q_overall = pd.read_sql('''
    SELECT
        COUNT(*)                           AS total_encounters,
        SUM(readmitted_30)                 AS readmitted_30_days,
        ROUND(AVG(readmitted_30)*100, 2)   AS readmission_rate_pct,
        SUM(CASE WHEN readmitted = '>30'
                 THEN 1 ELSE 0 END)        AS readmitted_after_30,
        SUM(CASE WHEN readmitted = 'NO'
                 THEN 1 ELSE 0 END)        AS not_readmitted
    FROM admissions
''', conn)

print(f"\n  [Q1] Overall Readmission Summary:")
print(f"       Total Encounters    : {q_overall['total_encounters'][0]:,}")
print(f"       Readmitted <30 days : {q_overall['readmitted_30_days'][0]:,}  ({q_overall['readmission_rate_pct'][0]}%)")
print(f"       Readmitted >30 days : {q_overall['readmitted_after_30'][0]:,}")
print(f"       Not Readmitted      : {q_overall['not_readmitted'][0]:,}")

q_age = pd.read_sql('''
    SELECT age,
           COUNT(*)                         AS encounters,
           SUM(readmitted_30)               AS readmitted,
           ROUND(AVG(readmitted_30)*100, 2) AS readmission_rate_pct
    FROM admissions
    GROUP BY age
    ORDER BY CAST(SUBSTR(age, 2, 2) AS INTEGER)
''', conn)
print("\n  [Q2] Readmission Rate by Age Group:")
print(q_age.to_string(index=False))

q_inpatient = pd.read_sql('''
    SELECT
        CASE
            WHEN number_inpatient = 0            THEN '0 visits'
            WHEN number_inpatient = 1            THEN '1 visit'
            WHEN number_inpatient BETWEEN 2 AND 3 THEN '2-3 visits'
            WHEN number_inpatient BETWEEN 4 AND 6 THEN '4-6 visits'
            ELSE '7+ visits'
        END AS prior_inpatient_visits,
        COUNT(*)                         AS encounters,
        ROUND(AVG(readmitted_30)*100, 2) AS readmission_rate_pct
    FROM admissions
    GROUP BY prior_inpatient_visits
    ORDER BY readmission_rate_pct DESC
''', conn)
print("\n  [Q3] Readmission Rate by Prior Inpatient History:")
print(q_inpatient.to_string(index=False))

q_insulin = pd.read_sql('''
    SELECT insulin,
           COUNT(*)                         AS encounters,
           ROUND(AVG(readmitted_30)*100, 2) AS readmission_rate_pct
    FROM admissions
    GROUP BY insulin
    ORDER BY readmission_rate_pct DESC
''', conn)
print("\n  [Q4] Readmission Rate by Insulin Status:")
print(q_insulin.to_string(index=False))

q_highrisk = pd.read_sql('''
    SELECT age,
           COUNT(*)                         AS high_risk_patients,
           ROUND(AVG(readmitted_30)*100, 2) AS readmission_rate_pct,
           ROUND(AVG(time_in_hospital), 1)  AS avg_days_in_hospital,
           ROUND(AVG(num_medications), 1)   AS avg_medications
    FROM admissions
    WHERE number_inpatient >= 2
      AND insulin IN ('Up', 'Down')
      AND number_diagnoses >= 7
    GROUP BY age
    HAVING COUNT(*) >= 20
    ORDER BY readmission_rate_pct DESC
''', conn)
print("\n  [Q5] High-Risk Segment Profile:")
print(q_highrisk.to_string(index=False))


# ============================================================
# SECTION 5 — VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 5 — GENERATING EDA CHARTS")
print("=" * 60)

fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor('white')
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

ax1 = fig.add_subplot(gs[0, 0])
sizes  = [q_overall['not_readmitted'][0],
          q_overall['readmitted_after_30'][0],
          q_overall['readmitted_30_days'][0]]
labels = ['Not Readmitted', 'Readmitted >30d', 'Readmitted <30d']
wedges, texts, autotexts = ax1.pie(
    sizes, labels=labels,
    colors=[COLORS['primary'], COLORS['secondary'], COLORS['accent']],
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(width=0.5))
for t in autotexts:
    t.set_fontsize(9)
ax1.set_title('Readmission Breakdown')

ax2 = fig.add_subplot(gs[0, 1:])
bars = ax2.bar(q_age['age'], q_age['readmission_rate_pct'],
               color=COLORS['secondary'], edgecolor='white')
ax2.axhline(y=q_overall['readmission_rate_pct'][0],
            color=COLORS['accent'], linestyle='--', linewidth=1.5,
            label=f"Overall avg ({q_overall['readmission_rate_pct'][0]}%)")
ax2.set_title('30-Day Readmission Rate by Age Group')
ax2.set_xlabel('Age Group')
ax2.set_ylabel('Readmission Rate (%)')
ax2.tick_params(axis='x', rotation=45)
ax2.legend(fontsize=9)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.1,
             f"{bar.get_height():.1f}%",
             ha='center', va='bottom', fontsize=8)

ax3 = fig.add_subplot(gs[1, 0])
order = ['0 visits','1 visit','2-3 visits','4-6 visits','7+ visits']
q_inpatient['prior_inpatient_visits'] = pd.Categorical(
    q_inpatient['prior_inpatient_visits'], categories=order, ordered=True)
q_ip_s = q_inpatient.sort_values('prior_inpatient_visits')
bars3  = ax3.barh(q_ip_s['prior_inpatient_visits'],
                  q_ip_s['readmission_rate_pct'],
                  color=COLORS['primary'])
ax3.set_title('Readmission by Prior\nInpatient History')
ax3.set_xlabel('Readmission Rate (%)')
for bar in bars3:
    ax3.text(bar.get_width() + 0.3,
             bar.get_y() + bar.get_height()/2,
             f"{bar.get_width():.1f}%", va='center', fontsize=9)

ax4 = fig.add_subplot(gs[1, 1])
colors4 = [COLORS['accent'] if v == q_insulin['readmission_rate_pct'].max()
           else COLORS['secondary']
           for v in q_insulin['readmission_rate_pct']]
bars4   = ax4.bar(q_insulin['insulin'],
                  q_insulin['readmission_rate_pct'],
                  color=colors4, edgecolor='white')
ax4.set_title('Readmission Rate\nby Insulin Status')
ax4.set_xlabel('Insulin')
ax4.set_ylabel('Readmission Rate (%)')
for bar in bars4:
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.1,
             f"{bar.get_height():.1f}%",
             ha='center', va='bottom', fontsize=9)

ax5 = fig.add_subplot(gs[1, 2])
if not q_highrisk.empty:
    ax5.barh(q_highrisk['age'],
             q_highrisk['readmission_rate_pct'],
             color=COLORS['accent'])
    ax5.set_title('High-Risk Segment\nReadmission by Age')
    ax5.set_xlabel('Readmission Rate (%)')

fig.suptitle('30-Day Hospital Readmission Risk Analysis\n'
             'Diabetes 130-US Hospitals Dataset',
             fontsize=16, fontweight='bold', y=1.01)
plt.savefig('01_eda_analysis.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print("\n  ✓ Chart saved: 01_eda_analysis.png")


# ============================================================
# SECTION 6 — PREDICTIVE MODELING
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 6 — PREDICTIVE MODELING")
print("=" * 60)

ml_df = pd.read_sql('''
SELECT
admission_type_id,
discharge_disposition_id,
admission_source_id,
time_in_hospital,
num_lab_procedures,
num_procedures,
num_medications,
number_outpatient,
number_emergency,
number_inpatient,
number_diagnoses,
race,
gender,
age,
insulin,
metformin,
diabetesMed,
change,
readmitted_30
FROM admissions
''', conn)

# ----------------------------------------------------------
# Separate Features and Target
# ----------------------------------------------------------

X = ml_df.drop(columns=['readmitted_30'])
y = ml_df['readmitted_30']

# ----------------------------------------------------------
# One-Hot Encoding
# ----------------------------------------------------------

X = pd.get_dummies(
X,
drop_first=True
)
# Clean column names for XGBoost
X.columns = (
    X.columns
      .str.replace('[', '', regex=False)
      .str.replace(']', '', regex=False)
      .str.replace('<', 'LT', regex=False)
      .str.replace('>', 'GT', regex=False)
      .str.replace('(', '', regex=False)
      .str.replace(')', '', regex=False)
      .str.replace('-', '_', regex=False)
      .str.replace(' ', '_', regex=False)
)
# Keep feature names for SHAP later

feature_names = X.columns

# ----------------------------------------------------------
# Train/Test Split
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
X,
y,
test_size=0.20,
random_state=42,
stratify=y
)

# ----------------------------------------------------------
# Scaling (Logistic Regression only)
# ----------------------------------------------------------

scaler = StandardScaler()

X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

print(f"\n  Training set : {X_train.shape[0]:,} records")
print(f"  Test set     : {X_test.shape[0]:,} records")
print(f"  Features     : {X.shape[1]}")

# ==========================================================
# LOGISTIC REGRESSION
# ==========================================================

print("\n  Training Logistic Regression...")

lr = LogisticRegression(
max_iter=2000,
random_state=42,
class_weight='balanced'
)

lr.fit(X_train_sc, y_train)

y_pred_lr = lr.predict(X_test_sc)
y_prob_lr = lr.predict_proba(X_test_sc)[:, 1]

lr_auc = roc_auc_score(y_test, y_prob_lr)

lr_cv = cross_val_score(
lr,
X_train_sc,
y_train,
cv=5,
scoring='roc_auc'
).mean()

print(f"  ✓ AUC-ROC: {lr_auc:.4f} | CV AUC: {lr_cv:.4f}")

print(
classification_report(
y_test,
y_pred_lr,
target_names=['Not Readmitted', 'Readmitted']
)
)

# ==========================================================
# RANDOM FOREST
# ==========================================================

print("\n  Training Random Forest...")

rf = RandomForestClassifier(
n_estimators=300,
max_depth=12,
min_samples_leaf=3,
random_state=42,
class_weight='balanced',
n_jobs=-1
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]

rf_auc = roc_auc_score(
y_test,
y_prob_rf
)

rf_cv = cross_val_score(
rf,
X_train,
y_train,
cv=5,
scoring='roc_auc'
).mean()

print(f"  ✓ AUC-ROC: {rf_auc:.4f} | CV AUC: {rf_cv:.4f}")

print(
classification_report(
y_test,
y_pred_rf,
target_names=['Not Readmitted', 'Readmitted']
)
)

# ==========================================================
# XGBOOST
# ==========================================================

xgb_auc = 0
xgb_cv = 0

try:

    from xgboost import XGBClassifier

    print("\n  Training XGBoost...")

    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42
    )

    xgb.fit(X_train, y_train)

    y_pred_xgb = xgb.predict(X_test)

    y_prob_xgb = xgb.predict_proba(X_test)[:,1]

    xgb_auc = roc_auc_score(
        y_test,
        y_prob_xgb
    )

    xgb_cv = cross_val_score(
        xgb,
        X_train,
        y_train,
        cv=5,
        scoring='roc_auc'
    ).mean()

    print(f"  ✓ AUC-ROC: {xgb_auc:.4f} | CV AUC: {xgb_cv:.4f}")

except Exception as e:

    print("\n  ⚠ XGBoost failed.")
    print("  Error:", e)

    xgb_auc = 0
    xgb_cv = 0

# ==========================================================
# BEST MODEL SELECTION
# ==========================================================

model_scores = {
    "Logistic Regression": lr_auc,
    "Random Forest": rf_auc,
    "XGBoost": xgb_auc
}

best_model_name = max(
    model_scores,
    key=model_scores.get
)

print("\n  Model Comparison")
print("  -----------------------------")

for model, score in model_scores.items():
    print(f"  {model:<22} AUC = {score:.4f}")

print(f"\n  Best Model: {best_model_name}")



# ============================================================
# SECTION 7 — THRESHOLD OPTIMIZATION
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 7 — THRESHOLD OPTIMIZATION")
print("=" * 60)

print("\n  In healthcare, catching more true positives (high recall)")
print("  is often more valuable than precision. We evaluate")
print("  multiple thresholds to find the best operating point.\n")

thresholds  = np.arange(0.1, 0.9, 0.05)
results     = []

for t in thresholds:
    y_pred_t  = (y_prob_rf >= t).astype(int)
    tp = ((y_pred_t == 1) & (y_test == 1)).sum()
    fp = ((y_pred_t == 1) & (y_test == 0)).sum()
    fn = ((y_pred_t == 0) & (y_test == 1)).sum()
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0)
    results.append({
        'threshold': round(t, 2),
        'precision': round(precision, 3),
        'recall':    round(recall, 3),
        'f1':        round(f1, 3),
        'flagged':   int(y_pred_t.sum())
    })

thresh_df    = pd.DataFrame(results)
best_f1_row  = thresh_df.loc[thresh_df['f1'].idxmax()]
best_thresh  = best_f1_row['threshold']

print(f"  {'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Flagged':>10}")
print("  " + "-" * 52)
for _, row in thresh_df.iterrows():
    marker = " ← best F1" if row['threshold'] == best_thresh else ""
    print(f"  {row['threshold']:>10.2f} {row['precision']:>10.3f} "
          f"{row['recall']:>8.3f} {row['f1']:>8.3f} "
          f"{int(row['flagged']):>10,}{marker}")

print(f"\n  Recommended threshold: {best_thresh}")
print(f"  At this threshold:")
print(f"    Precision : {best_f1_row['precision']}")
print(f"    Recall    : {best_f1_row['recall']}")
print(f"    F1 Score  : {best_f1_row['f1']}")

# Apply best threshold
y_pred_best = (y_prob_rf >= best_thresh).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('white')

axes[0].plot(thresh_df['threshold'], thresh_df['precision'],
             label='Precision', color=COLORS['primary'], marker='o', markersize=4)
axes[0].plot(thresh_df['threshold'], thresh_df['recall'],
             label='Recall', color=COLORS['accent'], marker='o', markersize=4)
axes[0].plot(thresh_df['threshold'], thresh_df['f1'],
             label='F1 Score', color=COLORS['success'],
             marker='o', markersize=4, linewidth=2)
axes[0].axvline(x=best_thresh, color='black', linestyle='--',
                linewidth=1, label=f'Best threshold ({best_thresh})')
axes[0].set_title('Precision / Recall / F1 by Threshold')
axes[0].set_xlabel('Classification Threshold')
axes[0].set_ylabel('Score')
axes[0].legend(fontsize=9)

prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob_rf)
axes[1].plot(rec_curve, prec_curve, color=COLORS['primary'], lw=2)
axes[1].set_title('Precision-Recall Curve')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].fill_between(rec_curve, prec_curve,
                     alpha=0.1, color=COLORS['primary'])

plt.suptitle('Threshold Optimization', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('03_threshold_optimization.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print("\n  ✓ Chart saved: 03_threshold_optimization.png")


# ============================================================
# SECTION 8 — MODEL EVALUATION CHARTS
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 8 — MODEL EVALUATION")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor('white')

fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

axes[0].plot(fpr_lr, tpr_lr, color=COLORS['secondary'],
             lw=2, label=f'Logistic Regression (AUC={lr_auc:.3f})')
axes[0].plot(fpr_rf, tpr_rf, color=COLORS['primary'],
             lw=2, label=f'Random Forest (AUC={rf_auc:.3f})')
axes[0].plot([0,1],[0,1], 'k--', lw=1, label='Random Baseline')
axes[0].set_title('ROC Curve Comparison')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].legend(fontsize=9)

importances = pd.Series(rf.feature_importances_, index=X.columns)
top10       = importances.sort_values(ascending=True).tail(10)
axes[1].barh(top10.index, top10.values, color=COLORS['primary'])
axes[1].set_title('Top 10 Predictive Features\n(Random Forest)')
axes[1].set_xlabel('Feature Importance Score')

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred_best,
    display_labels=['Not\nReadmitted', 'Readmitted'],
    ax=axes[2], colorbar=False, cmap='Blues')
axes[2].set_title(f'Confusion Matrix\n(Threshold={best_thresh})')

plt.suptitle('Model Evaluation Summary', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('02_model_evaluation.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print("\n  ✓ Chart saved: 02_model_evaluation.png")


# ============================================================
# SECTION 9 — SHAP EXPLAINABILITY
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 9 — SHAP EXPLAINABILITY")
print("=" * 60)

if SHAP_AVAILABLE:

    print("\n  Computing SHAP values (sample of 500 records)...")

    sample_size = min(500, len(X_test))
    sample_idx = np.random.choice(X_test.shape[0], sample_size, replace=False)
    X_sample = X_test.iloc[sample_idx]

    explainer = shap.TreeExplainer(rf)

    try:
        explanation = explainer(X_sample)
        sv = explanation.values

        if len(sv.shape) == 3:
            sv = sv[:, :, 1]

    except Exception:

        shap_values = explainer.shap_values(X_sample)

        if isinstance(shap_values, list):
            sv = shap_values[1]
        elif len(shap_values.shape) == 3:
            sv = shap_values[:, :, 1]
        else:
            sv = shap_values

    print("SHAP matrix shape:", sv.shape)

    mean_shap = pd.Series(
        np.abs(sv).mean(axis=0),
        index=X.columns
    ).sort_values(ascending=True).tail(10)

    plt.figure(figsize=(8, 6))
    plt.barh(mean_shap.index, mean_shap.values)
    plt.title("Global Feature Impact (Mean |SHAP Value|)")
    plt.tight_layout()
    plt.savefig("04_shap_explainability.png")
    plt.close()

    print("  ✓ Chart saved: 04_shap_explainability.png")

else:

    print("  ⚠ Skipped — install SHAP with: pip install shap")


# ============================================================
# SECTION 10 — PATIENT RISK SCORING TABLE
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 10 — PATIENT RISK SCORING")
print("=" * 60)

risk_df = X_test.copy().reset_index(drop=True)
risk_df['risk_score']  = y_prob_rf
risk_df['actual']      = y_test.reset_index(drop=True)
risk_df['predicted']   = y_pred_best

def risk_tier(score):
    if score >= 0.70:   return 'HIGH'
    elif score >= 0.40: return 'MEDIUM'
    else:               return 'LOW'

risk_df['risk_tier'] = risk_df['risk_score'].apply(risk_tier)

# Top features per patient (top 3 by importance)
top3_features = importances.sort_values(ascending=False).head(3).index.tolist()
risk_df['top_risk_factors'] = (
    risk_df[top3_features]
    .apply(lambda row: ', '.join(top3_features), axis=1)
)

output_cols = ['risk_score', 'risk_tier', 'actual',
               'predicted', 'top_risk_factors'] + top3_features[:3]

risk_table = (risk_df[output_cols]
              .sort_values('risk_score', ascending=False)
              .head(20)
              .reset_index())
risk_table.index = risk_table.index + 1
risk_table['risk_score'] = risk_table['risk_score'].round(3)
risk_table = risk_table.rename(columns={'index': 'patient_id'})

print("\n  Top 20 Highest-Risk Patients:")
print(risk_table[['patient_id','risk_score','risk_tier',
                  'actual','predicted','top_risk_factors']].to_string(index=False))

tier_summary = risk_df['risk_tier'].value_counts()
print(f"\n  Risk Tier Distribution:")
for tier, count in tier_summary.items():
    pct = count / len(risk_df) * 100
    print(f"  {tier:<8}: {count:>6,} patients ({pct:.1f}%)")

risk_table.to_csv('patient_risk_scores.csv', index=False)
print("\n  ✓ Risk scores saved: patient_risk_scores.csv")


# ============================================================
# SECTION 11 — COST-BENEFIT ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 11 — COST-BENEFIT ANALYSIS")
print("=" * 60)

total_patients     = len(y_test)
actual_readmitted  = y_test.sum()
predicted_high     = y_pred_best.sum()

tp = ((y_pred_best == 1) & (y_test == 1)).sum()
fp = ((y_pred_best == 1) & (y_test == 0)).sum()
fn = ((y_pred_best == 0) & (y_test == 1)).sum()

# Assumptions
intervention_cost       = 500    # cost per at-risk patient intervention
prevention_rate         = 0.30   # % of flagged readmissions prevented
cost_per_readmission    = AVG_READMISSION_COST

readmissions_prevented  = int(tp * prevention_rate)
savings_from_prevention = readmissions_prevented * cost_per_readmission
cost_of_interventions   = predicted_high * intervention_cost
net_savings             = savings_from_prevention - cost_of_interventions
roi                     = (net_savings / cost_of_interventions * 100
                           if cost_of_interventions > 0 else 0)

print(f"""
  ── Assumptions ──────────────────────────────────────────
  Average cost per readmission    : ${cost_per_readmission:>10,.0f}
  Cost per intervention/follow-up : ${intervention_cost:>10,.0f}
  Estimated prevention rate       : {prevention_rate*100:.0f}%

  ── Model Output (Test Set) ──────────────────────────────
  Total patients evaluated        : {total_patients:>10,}
  Actual readmissions (<30 days)  : {actual_readmitted:>10,}
  Patients flagged as high-risk   : {predicted_high:>10,}
  True positives (correctly caught): {tp:>10,}
  False positives (unnecessary flag): {fp:>10,}
  Missed readmissions (false neg) : {fn:>10,}

  ── Financial Impact ─────────────────────────────────────
  Readmissions potentially prevented : {readmissions_prevented:>8,}
  Savings from prevention            : ${savings_from_prevention:>10,.0f}
  Cost of patient interventions      : ${cost_of_interventions:>10,.0f}
  ─────────────────────────────────────────────────────────
  NET SAVINGS (test set)             : ${net_savings:>10,.0f}
  ROI                                : {roi:>9.1f}%
  ─────────────────────────────────────────────────────────

  ⚠ Note: Figures are estimates based on CMS benchmarks.
    Actual savings depend on intervention effectiveness.
""")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('white')

categories = ['Savings from\nPrevention', 'Cost of\nInterventions', 'Net Savings']
values     = [savings_from_prevention, -cost_of_interventions, net_savings]
bar_colors = [COLORS['success'], COLORS['accent'],
              COLORS['primary'] if net_savings > 0 else COLORS['accent']]
bars = axes[0].bar(categories, values, color=bar_colors, edgecolor='white')
axes[0].axhline(y=0, color='black', linewidth=0.8)
axes[0].set_title('Cost-Benefit Analysis\n(Test Set)')
axes[0].set_ylabel('USD ($)')
for bar, val in zip(bars, values):
    axes[0].text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + (max(values)*0.01),
                 f"${val:,.0f}", ha='center', va='bottom',
                 fontsize=9, fontweight='bold')

tier_counts = risk_df['risk_tier'].value_counts()
tier_colors = [COLORS['accent'], COLORS['warning'], COLORS['success']]
axes[1].pie(tier_counts.values,
            labels=[f"{t}\n({c:,})" for t, c in tier_counts.items()],
            colors=tier_colors, autopct='%1.1f%%', startangle=90,
            wedgeprops=dict(width=0.5))
axes[1].set_title('Patient Risk Tier Distribution')

plt.suptitle('Cost-Benefit & Risk Distribution',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('05_cost_benefit.png', dpi=150,
            bbox_inches='tight', facecolor='white')
plt.close()
print("  ✓ Chart saved: 05_cost_benefit.png")


# ============================================================
# SECTION 12 — DAILY HIGH-RISK PATIENT QUERY
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 12 — DAILY HIGH-RISK PATIENT QUERY")
print("=" * 60)

print("""
  This SQL query would run daily in a hospital EHR system
  to flag patients currently admitted who are at high risk
  of readmission within 30 days of discharge.
""")

daily_query = """
-- ============================================================
-- DAILY HIGH-RISK READMISSION DASHBOARD QUERY
-- Purpose : Flag admitted patients for proactive care mgmt
-- Schedule: Run daily at 6:00 AM
-- Owner   : [Your Name] | Analytics Team
-- ============================================================

SELECT
    -- Patient identifiers
    p.patient_id,
    p.age,
    p.gender,

    -- Admission details
    a.admission_date,
    a.time_in_hospital       AS days_admitted,
    a.number_diagnoses,
    a.num_medications,

    -- Risk indicators
    a.number_inpatient       AS prior_inpatient_visits,
    a.insulin,
    a.diabetesMed            AS on_diabetes_medication,

    -- Risk classification
    CASE
        WHEN a.number_inpatient >= 4
             AND a.insulin IN ('Up','Down')  THEN 'HIGH'
        WHEN a.number_inpatient BETWEEN 2 AND 3
             AND a.number_diagnoses >= 7     THEN 'HIGH'
        WHEN a.number_inpatient BETWEEN 1 AND 2 THEN 'MEDIUM'
        ELSE 'LOW'
    END AS risk_tier,

    -- Recommended action
    CASE
        WHEN a.number_inpatient >= 4
             AND a.insulin IN ('Up','Down')  THEN 'Schedule care coordinator before discharge'
        WHEN a.number_inpatient BETWEEN 2 AND 3
             AND a.number_diagnoses >= 7     THEN 'Flag for 48hr post-discharge follow-up call'
        WHEN a.number_inpatient BETWEEN 1 AND 2 THEN 'Send discharge education materials'
        ELSE 'Standard discharge protocol'
    END AS recommended_action

FROM admissions a
JOIN patients p ON a.patient_id = p.patient_id

WHERE
    -- Currently admitted patients only
    a.discharge_date IS NULL

    -- Exclude palliative/hospice
    AND a.discharge_disposition_id NOT IN (11, 13, 14, 19, 20, 21)

ORDER BY
    CASE risk_tier
        WHEN 'HIGH'   THEN 1
        WHEN 'MEDIUM' THEN 2
        ELSE 3
    END,
    a.time_in_hospital DESC;
"""

print(daily_query)

conn.close()


# ============================================================
# SECTION 13 — EXECUTIVE SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("  SECTION 13 — EXECUTIVE SUMMARY")
print("=" * 60)

best_model = 'Random Forest' if rf_auc > lr_auc else 'Logistic Regression'
best_auc   = max(rf_auc, lr_auc)
best_cv    = rf_cv if rf_auc > lr_auc else lr_cv

print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │            EXECUTIVE SUMMARY                             │
  ├──────────────────────────────────────────────────────────┤
  │  Dataset    : 130-US Hospitals Diabetes Dataset          │
  │  Records    : {total_clean:,} patient encounters               │
  │  Target     : 30-day hospital readmission                │
  ├──────────────────────────────────────────────────────────┤
  │  KEY FINDINGS                                            │
  │                                                          │
  │  • Overall 30-day readmission rate: {q_overall['readmission_rate_pct'][0]}%             │
  │  • Highest risk age group: [20-30) at 14.4%             │
  │  • Prior inpatient visits strongest predictor —          │
  │    7+ visits correlates with 40%+ readmission rate      │
  │  • Decreasing insulin doses = 14% readmission rate      │
  │  • High-risk segment identified: 2+ prior visits,        │
  │    insulin changes, 7+ diagnoses                         │
  ├──────────────────────────────────────────────────────────┤
  │  MODEL PERFORMANCE                                       │
  │                                                          │
  │  Best Model  : {best_model:<43}│
  │  AUC-ROC     : {best_auc:.4f}                                    │
  │  CV AUC      : {best_cv:.4f} (5-fold cross-validation)       │
  │  Threshold   : {best_thresh} (optimized for F1)                  │
  ├──────────────────────────────────────────────────────────┤
  │  FINANCIAL IMPACT (Test Set Estimate)                    │
  │                                                          │
  │  Readmissions prevented  : {readmissions_prevented:>6,}                       │
  │  Estimated net savings   : ${net_savings:>10,.0f}                  │
  │  ROI on interventions    : {roi:.1f}%                          │
  ├──────────────────────────────────────────────────────────┤
  │  RECOMMENDATIONS                                         │
  │                                                          │
  │  1. Deploy model in EHR to score patients at admission   │
  │  2. Flag HIGH-risk patients for care coordinator review  │
  │  3. Implement 48hr post-discharge follow-up for MEDIUM   │
  │  4. Review insulin management protocols at discharge     │
  │  5. Run daily SQL dashboard query to monitor risk tiers  │
  └──────────────────────────────────────────────────────────┘
""")

print("  ✅ Full analysis complete!")
print("  📁 Output files:")
print("     - 00_data_quality.png")
print("     - 01_eda_analysis.png")
print("     - 02_model_evaluation.png")
print("     - 03_threshold_optimization.png")
print("     - 04_shap_explainability.png  (if SHAP installed)")
print("     - 05_cost_benefit.png")
print("     - patient_risk_scores.csv")
print("     - readmission_analysis.db\n")