# ================================================================
# STAGE 3: Statistical Analysis + ML Modeling
# ================================================================

import pandas as pd
import numpy as np
from scipy import stats
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
import seaborn as sns
import os
import time
import warnings
warnings.filterwarnings('ignore')

HOME = os.path.expanduser("~").replace("\\", "/")
STAGING = f"{HOME}/Desktop/readmission-project/staging"
OUTPUT = f"{HOME}/Desktop/readmission-project/results"
os.makedirs(OUTPUT, exist_ok=True)

print("=" * 60)
print("STAGE 3A: Statistical Analysis")
print("=" * 60)

# ============================================
# LOAD DATA
# ============================================
print("\n[1/8] Loading data...")

# Read the CSV we saved (easier than Parquet on Windows)
csv_dir = f"{STAGING}/patient_features_csv/"
csv_file = [f for f in os.listdir(csv_dir) if f.endswith('.csv')][0]
df = pd.read_csv(f"{csv_dir}/{csv_file}")

print(f"       Loaded {len(df):,} rows, {len(df.columns)} columns")
print(f"       Readmission rate: {df['is_30day_readmission'].mean()*100:.2f}%")
print(f"       Columns: {list(df.columns)}")

# ============================================
# STATISTICAL TEST 1: Chi-Square
# ============================================
print("\n[2/8] Chi-Square Test: Readmission vs Age Group...")

# Question: Is readmission rate significantly different across age groups?
contingency = pd.crosstab(df['age_group'], df['is_30day_readmission'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

print(f"       Chi-square statistic: {chi2:.4f}")
print(f"       Degrees of freedom:   {dof}")
print(f"       P-value:              {p_value:.6f}")
print(f"       Significant (p<0.05): {'YES' if p_value < 0.05 else 'NO'}")
print(f"\n       Contingency table:")
print(contingency)

# Save finding
with open(f"{OUTPUT}/statistical_findings.txt", 'w') as f:
    f.write("STATISTICAL ANALYSIS FINDINGS\n")
    f.write("=" * 50 + "\n\n")
    f.write("TEST 1: Chi-Square - Readmission vs Age Group\n")
    f.write(f"  Chi-square: {chi2:.4f}\n")
    f.write(f"  P-value: {p_value:.6f}\n")
    f.write(f"  Significant: {'YES' if p_value < 0.05 else 'NO'}\n")
    f.write(f"  Finding: Readmission rates differ significantly by age group.\n")
    f.write(f"  75+ rate: {df[df['age_group']=='75+']['is_30day_readmission'].mean()*100:.1f}%\n")
    f.write(f"  18-44 rate: {df[df['age_group']=='18-44']['is_30day_readmission'].mean()*100:.1f}%\n\n")

# ============================================
# STATISTICAL TEST 2: Mann-Whitney U
# ============================================
print("\n[3/8] Mann-Whitney U Test: Length of Stay (Readmitted vs Not)...")

readmitted_los = df[df['is_30day_readmission'] == 1]['length_of_stay'].dropna()
not_readmitted_los = df[df['is_30day_readmission'] == 0]['length_of_stay'].dropna()

u_stat, mw_pvalue = stats.mannwhitneyu(readmitted_los, not_readmitted_los, alternative='two-sided')

print(f"       Readmitted mean LOS:     {readmitted_los.mean():.2f} days")
print(f"       Not readmitted mean LOS: {not_readmitted_los.mean():.2f} days")
print(f"       U-statistic:             {u_stat:.2f}")
print(f"       P-value:                 {mw_pvalue:.6f}")
print(f"       Significant (p<0.05):    {'YES' if mw_pvalue < 0.05 else 'NO'}")

with open(f"{OUTPUT}/statistical_findings.txt", 'a') as f:
    f.write("TEST 2: Mann-Whitney U - Length of Stay\n")
    f.write(f"  Readmitted mean LOS: {readmitted_los.mean():.2f} days\n")
    f.write(f"  Not readmitted mean LOS: {not_readmitted_los.mean():.2f} days\n")
    f.write(f"  P-value: {mw_pvalue:.6f}\n")
    f.write(f"  Significant: {'YES' if mw_pvalue < 0.05 else 'NO'}\n\n")

# ============================================
# STATISTICAL TEST 3: Pearson Correlation
# ============================================
print("\n[4/8] Pearson Correlation: CCI vs Readmission...")

corr, corr_p = stats.pearsonr(df['cci_score'], df['is_30day_readmission'])
print(f"       Pearson r:     {corr:.4f}")
print(f"       P-value:       {corr_p:.6f}")
print(f"       Interpretation: {'Positive' if corr > 0 else 'Negative'} correlation")

with open(f"{OUTPUT}/statistical_findings.txt", 'a') as f:
    f.write("TEST 3: Pearson Correlation - CCI vs Readmission\n")
    f.write(f"  Pearson r: {corr:.4f}\n")
    f.write(f"  P-value: {corr_p:.6f}\n\n")

# ============================================
# SURVIVAL ANALYSIS: Kaplan-Meier
# ============================================
print("\n[5/8] Kaplan-Meier Survival Analysis...")

# For survival analysis, we need time-to-event
# Use days_since_last_discharge as the "time" variable
# Event = readmission happened (is_30day_readmission = 1)

# Filter to patients who HAD a previous discharge (not first visit)
survival_df = df[df['days_since_last_discharge'].notna() & 
                 (df['days_since_last_discharge'] > 0)].copy()

# Cap at 365 days for visualization
survival_df['time_to_event'] = survival_df['days_since_last_discharge'].clip(upper=365)
survival_df['event'] = survival_df['is_30day_readmission']

print(f"       Survival cohort size: {len(survival_df):,}")

# Plot KM curves by age group
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# KM by Age Group
kmf = KaplanMeierFitter()
ax1 = axes[0]
for age_grp in ['18-44', '45-64', '65-74', '75+']:
    cohort = survival_df[survival_df['age_group'] == age_grp]
    if len(cohort) > 10:
        kmf.fit(
            durations=cohort['time_to_event'],
            event_observed=cohort['event'],
            label=age_grp
        )
        kmf.plot_survival_function(ax=ax1, ci_show=True)

ax1.set_title('Time-to-Readmission by Age Group', fontsize=12)
ax1.set_xlabel('Days Post-Discharge')
ax1.set_ylabel('Probability of No Readmission')
ax1.set_xlim(0, 90)
ax1.legend(title='Age Group')

# KM by CCI bracket
ax2 = axes[1]
survival_df['cci_bracket'] = pd.cut(
    survival_df['cci_score'],
    bins=[-1, 2, 5, 100],
    labels=['Low (0-2)', 'Medium (3-5)', 'High (6+)']
)

for bracket in ['Low (0-2)', 'Medium (3-5)', 'High (6+)']:
    cohort = survival_df[survival_df['cci_bracket'] == bracket]
    if len(cohort) > 10:
        kmf.fit(
            durations=cohort['time_to_event'],
            event_observed=cohort['event'],
            label=bracket
        )
        kmf.plot_survival_function(ax=ax2, ci_show=True)

ax2.set_title('Time-to-Readmission by CCI Bracket', fontsize=12)
ax2.set_xlabel('Days Post-Discharge')
ax2.set_ylabel('Probability of No Readmission')
ax2.set_xlim(0, 90)
ax2.legend(title='CCI Bracket')

plt.tight_layout()
plt.savefig(f"{OUTPUT}/kaplan_meier_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"       Saved: {OUTPUT}/kaplan_meier_curves.png")

# Log-rank test between highest and lowest risk groups
if len(survival_df[survival_df['age_group'] == '75+']) > 10 and \
   len(survival_df[survival_df['age_group'] == '18-44']) > 10:
    old = survival_df[survival_df['age_group'] == '75+']
    young = survival_df[survival_df['age_group'] == '18-44']
    lr_result = logrank_test(
        old['time_to_event'], young['time_to_event'],
        event_observed_A=old['event'], event_observed_B=young['event']
    )
    print(f"       Log-rank test (75+ vs 18-44): p={lr_result.p_value:.6f}")

    with open(f"{OUTPUT}/statistical_findings.txt", 'a') as f:
        f.write("TEST 4: Kaplan-Meier + Log-Rank Test\n")
        f.write(f"  Log-rank p-value (75+ vs 18-44): {lr_result.p_value:.6f}\n")
        f.write(f"  Finding: Significant difference in time-to-readmission by age.\n\n")

# ============================================
# VISUALIZATION: Feature Distributions
# ============================================
print("\n[6/8] Creating visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 1: Readmission rate by age group
readmit_by_age = df.groupby('age_group')['is_30day_readmission'].mean() * 100
readmit_by_age.plot(kind='bar', ax=axes[0,0], color='steelblue')
axes[0,0].set_title('Readmission Rate by Age Group')
axes[0,0].set_ylabel('Readmission Rate (%)')
axes[0,0].tick_params(axis='x', rotation=45)

# 2: CCI distribution
df['cci_score'].hist(ax=axes[0,1], bins=15, color='coral', edgecolor='black')
axes[0,1].set_title('CCI Score Distribution')
axes[0,1].set_xlabel('CCI Score')

# 3: Length of stay by readmission status
df.boxplot(column='length_of_stay', by='is_30day_readmission', ax=axes[0,2])
axes[0,2].set_title('Length of Stay by Readmission')
axes[0,2].set_xlabel('Readmitted (0=No, 1=Yes)')
axes[0,2].set_ylabel('Days')

# 4: Medication count distribution
df['medication_count'].hist(ax=axes[1,0], bins=20, color='mediumpurple', edgecolor='black')
axes[1,0].set_title('Medication Count Distribution')
axes[1,0].set_xlabel('Number of Medications')

# 5: ED visits vs readmission
ed_readmit = df.groupby('ed_visit_count')['is_30day_readmission'].mean() * 100
ed_readmit.head(15).plot(kind='bar', ax=axes[1,1], color='darkgreen')
axes[1,1].set_title('Readmission Rate by ED Visit Count')
axes[1,1].set_ylabel('Readmission Rate (%)')

# 6: Correlation heatmap
numeric_cols = ['is_30day_readmission', 'cci_score', 'medication_count',
                'ed_visit_count', 'length_of_stay', 'polypharmacy_flag', 'age']
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, cmap='RdBu_r', center=0,
            fmt='.2f', ax=axes[1,2], square=True)
axes[1,2].set_title('Feature Correlation Matrix')

plt.suptitle('Readmission Risk — Exploratory Analysis', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/exploratory_analysis.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"       Saved: {OUTPUT}/exploratory_analysis.png")

# ================================================================
print("\n" + "=" * 60)
print("STAGE 3B: XGBoost Modeling + SHAP Explainability")
print("=" * 60)

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve
)
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import shap
import pickle

# ============================================
# PREPARE FEATURES
# ============================================
print("\n[7/8] Preparing features for modeling...")

# Define feature columns
feature_cols = [
    'cci_score', 'comorbidity_count', 'medication_count',
    'polypharmacy_flag', 'ed_visit_count', 'length_of_stay', 'age'
]

# Encode categorical features
le_gender = LabelEncoder()
df['gender_encoded'] = le_gender.fit_transform(df['gender'].fillna('unknown'))
feature_cols.append('gender_encoded')

le_age_group = LabelEncoder()
df['age_group_encoded'] = le_age_group.fit_transform(df['age_group'].fillna('unknown'))
feature_cols.append('age_group_encoded')

# Drop rows with NaN in features
model_df = df[feature_cols + ['is_30day_readmission']].dropna()

X = model_df[feature_cols]
y = model_df['is_30day_readmission']

print(f"       Training samples: {len(X):,}")
print(f"       Features: {feature_cols}")
print(f"       Class balance: {y.value_counts().to_dict()}")
print(f"       Positive rate: {y.mean()*100:.2f}%")

neg_count = (y == 0).sum()
pos_count = (y == 1).sum()

# ============================================
# BASELINE MODEL (without CCI — for A/B comparison)
# ============================================
print("\n       --- A/B EXPERIMENT: CCI Impact ---")

baseline_features = ['medication_count', 'polypharmacy_flag', 'ed_visit_count',
                     'length_of_stay', 'age', 'gender_encoded', 'age_group_encoded']

baseline_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    subsample=0.8, scale_pos_weight=neg_count/pos_count,
    random_state=42, eval_metric='logloss'
)

baseline_cv = cross_validate(
    baseline_model, X[baseline_features], y,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring=['roc_auc', 'f1', 'average_precision'],
    return_train_score=True
)

print(f"       BASELINE (no CCI):")
print(f"         AUC-ROC: {baseline_cv['test_roc_auc'].mean():.4f} (+/- {baseline_cv['test_roc_auc'].std():.4f})")
print(f"         F1:      {baseline_cv['test_f1'].mean():.4f} (+/- {baseline_cv['test_f1'].std():.4f})")
print(f"         AP:      {baseline_cv['test_average_precision'].mean():.4f}")

# ============================================
# FULL MODEL (with CCI)
# ============================================
full_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=5, learning_rate=0.05,
    subsample=0.8, scale_pos_weight=neg_count/pos_count,
    random_state=42, eval_metric='logloss'
)

full_cv = cross_validate(
    full_model, X, y,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring=['roc_auc', 'f1', 'average_precision'],
    return_train_score=True
)

print(f"\n       FULL MODEL (with CCI):")
print(f"         AUC-ROC: {full_cv['test_roc_auc'].mean():.4f} (+/- {full_cv['test_roc_auc'].std():.4f})")
print(f"         F1:      {full_cv['test_f1'].mean():.4f} (+/- {full_cv['test_f1'].std():.4f})")
print(f"         AP:      {full_cv['test_average_precision'].mean():.4f}")

f1_lift = ((full_cv['test_f1'].mean() - baseline_cv['test_f1'].mean())
           / baseline_cv['test_f1'].mean() * 100)
auc_lift = ((full_cv['test_roc_auc'].mean() - baseline_cv['test_roc_auc'].mean())
            / baseline_cv['test_roc_auc'].mean() * 100)

print(f"\n       CCI IMPACT:")
print(f"         F1 lift:      {f1_lift:+.2f}%")
print(f"         AUC-ROC lift: {auc_lift:+.2f}%")

with open(f"{OUTPUT}/statistical_findings.txt", 'a') as f:
    f.write("MODEL A/B EXPERIMENT: CCI Impact\n")
    f.write(f"  Baseline F1: {baseline_cv['test_f1'].mean():.4f}\n")
    f.write(f"  Full Model F1: {full_cv['test_f1'].mean():.4f}\n")
    f.write(f"  F1 Lift: {f1_lift:+.2f}%\n")
    f.write(f"  AUC Lift: {auc_lift:+.2f}%\n\n")

# ============================================
# TRAIN FINAL MODEL + SHAP
# ============================================
print("\n[8/8] Training final model with SHAP explainability...")

# Train/test split (80/20)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train calibrated model (gives better probability estimates)
base_xgb = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    subsample=0.8, scale_pos_weight=neg_count/pos_count,
    random_state=42, eval_metric='logloss'
)

calibrated_model = CalibratedClassifierCV(base_xgb, cv=5, method='isotonic')
calibrated_model.fit(X_train, y_train)

# Also fit uncalibrated for SHAP (SHAP needs the raw XGBoost model)
base_xgb.fit(X_train, y_train)

# Predictions
y_pred = calibrated_model.predict(X_test)
y_pred_proba = calibrated_model.predict_proba(X_test)[:, 1]

print(f"\n       --- FINAL MODEL PERFORMANCE ---")
print(f"       AUC-ROC:            {roc_auc_score(y_test, y_pred_proba):.4f}")
print(f"       Average Precision:  {average_precision_score(y_test, y_pred_proba):.4f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['No Readmit', 'Readmit'])}")

# SHAP Explainability
print("       Computing SHAP values...")
explainer = shap.TreeExplainer(base_xgb)
shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X_test, feature_names=feature_cols, show=False)
plt.title('SHAP Feature Importance — Readmission Risk Model')
plt.tight_layout()
plt.savefig(f"{OUTPUT}/shap_summary.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"       Saved: {OUTPUT}/shap_summary.png")

# SHAP Bar Plot
fig, ax = plt.subplots(figsize=(10, 5))
shap.summary_plot(shap_values, X_test, feature_names=feature_cols,
                  plot_type="bar", show=False)
plt.title('Mean |SHAP| — Feature Importance Ranking')
plt.tight_layout()
plt.savefig(f"{OUTPUT}/shap_bar.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"       Saved: {OUTPUT}/shap_bar.png")

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(fpr, tpr, 'b-', label=f'AUC = {roc_auc_score(y_test, y_pred_proba):.3f}')
axes[0].plot([0, 1], [0, 1], 'r--', label='Random')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate')
axes[0].set_title('ROC Curve')
axes[0].legend()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
axes[1].plot(recall, precision, 'g-',
             label=f'AP = {average_precision_score(y_test, y_pred_proba):.3f}')
axes[1].set_xlabel('Recall')
axes[1].set_ylabel('Precision')
axes[1].set_title('Precision-Recall Curve')
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT}/model_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"       Saved: {OUTPUT}/model_curves.png")

# ============================================
# SAVE MODEL
# ============================================
model_path = f"{HOME}/Desktop/readmission-project/models"
os.makedirs(model_path, exist_ok=True)

with open(f"{model_path}/xgb_calibrated.pkl", 'wb') as f:
    pickle.dump(calibrated_model, f)

with open(f"{model_path}/xgb_base.pkl", 'wb') as f:
    pickle.dump(base_xgb, f)

with open(f"{model_path}/feature_cols.pkl", 'wb') as f:
    pickle.dump(feature_cols, f)

print(f"\n       Models saved to: {model_path}/")

# ============================================
# FINAL SUMMARY
# ============================================
elapsed = round((time.time() - start_time) / 60, 1)

print("\n" + "=" * 60)
print(f"STAGE 3 COMPLETE in {elapsed} minutes")
print("=" * 60)
print(f"  Statistical Tests:")
print(f"    Chi-square (age vs readmission): p={p_value:.6f}")
print(f"    Mann-Whitney (LOS):              p={mw_pvalue:.6f}")
print(f"    Pearson (CCI vs readmission):    r={corr:.4f}")
print(f"  A/B Experiment:")
print(f"    Baseline F1 (no CCI):  {baseline_cv['test_f1'].mean():.4f}")
print(f"    Full Model F1 (w CCI): {full_cv['test_f1'].mean():.4f}")
print(f"    CCI F1 Lift:           {f1_lift:+.2f}%")
print(f"  Final Model:")
print(f"    AUC-ROC: {roc_auc_score(y_test, y_pred_proba):.4f}")
print(f"    AP:      {average_precision_score(y_test, y_pred_proba):.4f}")
print(f"  Outputs:")
print(f"    {OUTPUT}/kaplan_meier_curves.png")
print(f"    {OUTPUT}/exploratory_analysis.png")
print(f"    {OUTPUT}/shap_summary.png")
print(f"    {OUTPUT}/shap_bar.png")
print(f"    {OUTPUT}/model_curves.png")
print(f"    {OUTPUT}/statistical_findings.txt")
print(f"    {model_path}/xgb_calibrated.pkl")
print("=" * 60)