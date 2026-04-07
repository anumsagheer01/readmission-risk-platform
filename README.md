# 30-Day Hospital Readmission Risk Platform

An end-to-end clinical analytics platform that processes synthetic patient records, predicts 30-day hospital readmission risk, and evaluates AI-generated clinical summaries for safety. Built to demonstrate production-grade data engineering, machine learning, and LLM evaluation skills across the full ML lifecycle.

## Why This Matters

30-day hospital readmission is the most financially consequential metric in US healthcare. Under the Hospital Readmissions Reduction Program (HRRP), CMS penalizes hospitals for excess readmissions. Every major health system, payer, and healthcare analytics company builds readmission models. This project tackles that exact problem with modern tools.

## Live Demo

**Dashboard:** [HuggingFace Spaces](https://huggingface.co/spaces/anumsagheer/readmission-risk-platform)

## What This Project Does

**Generates** 2,303 synthetic patients (134K encounters, 85K diagnoses, 123K medications) using MITRE's Synthea in standard clinical coding formats (ICD-10, RxNorm, SNOMED CT).

**Processes** the data through a PySpark pipeline that flattens clinical records, detects 30-day readmission events using window functions, computes the Charlson Comorbidity Index from diagnosis codes, and engineers polypharmacy and ED utilization features.

**Stores** everything in a 3-layer AWS data lake (raw CSV/JSON, staging Parquet, curated features) registered in Glue and queryable via Athena SQL.

**Analyzes** readmission patterns with statistical tests (chi-square, Mann-Whitney U, Kaplan-Meier survival curves with log-rank tests) validating that age, length of stay, and comorbidity burden significantly predict readmission.

**Predicts** readmission risk using a calibrated XGBoost classifier (AUC-ROC 0.865) with SHAP explainability showing per-patient risk factor breakdowns.

**Deploys** the model as a serverless AWS Lambda endpoint with prediction logging for monitoring.

**Generates** clinical discharge planning summaries using LLaMA 3.1 (via Groq) and evaluates them through a multi-layer safety framework: rule-based hallucination detection, LLM-as-judge scoring, and demographic bias auditing.

**Constructs** 100 DPO preference pairs (safe vs. hallucinated summaries) for clinical safety alignment fine-tuning.

## Key Results

| Metric | Value |
|--------|-------|
| Readmission rate detected | 16.98% (consistent with CMS national benchmark of ~15%) |
| XGBoost AUC-ROC | 0.865 |
| XGBoost Average Precision | 0.558 |
| Readmit class recall | 0.86 (catches 86% of actual readmissions) |
| Chi-square (age vs readmission) | p < 0.000001 |
| Mann-Whitney U (LOS difference) | p < 0.000001 |
| Log-rank test (75+ vs 18-44) | p = 0.000075 |
| Readmission rate, age 75+ | 23.3% |
| Readmission rate, age 18-44 | 0.6% |
| LLM clinical summaries generated | 100 across risk tiers |
| DPO preference pairs constructed | 100 |

## Architecture

```
Synthea Generator ---- S3 Raw Layer ---- PySpark Pipeline ---- S3 Staging (Parquet)
  2,303 patients         CSV / JSON        Window functions       Partitioned by age
  134K encounters                          CCI computation
  85K conditions                           Readmission labels
  123K medications
                                                |
                                                v
                    Athena SQL ---- Statistical Tests ---- XGBoost + SHAP
                    6-CTE joins     Chi-square              AUC-ROC: 0.865
                    Cohort analysis Mann-Whitney U          Calibrated probs
                                    Kaplan-Meier            Feature importance
                                                |
                                                v
                    Lambda Endpoint ---- LLM Summaries ---- Safety Evaluation
                    Serverless API       Groq / LLaMA 3.1   Hallucination detection
                    Prediction logging   100 summaries       LLM-as-judge scoring
                    Risk tier + CI                           Bias audit
                                                             |
                                                             v
                                                        DPO Pairs (100)
                                                        Chosen vs rejected
                                                        For safety alignment
```

## Tech Stack

**Data Generation:** Synthea (MITRE), FHIR R4, ICD-10, RxNorm, SNOMED CT

**Data Engineering:** PySpark, AWS S3, AWS Glue, AWS Athena

**Statistical Analysis:** SciPy (chi-square, Mann-Whitney U, Pearson), lifelines (Kaplan-Meier, log-rank)

**Machine Learning:** XGBoost, scikit-learn (calibration, cross-validation), SHAP (TreeExplainer)

**Deployment:** AWS Lambda (serverless inference), prediction logging to S3

**LLM:** Groq API (LLaMA 3.1 8B), prompt engineering with clinical grounding rules

**LLM Evaluation:** Rule-based hallucination detection, LLM-as-judge (4-dimension scoring), demographic bias audit

**Alignment:** DPO preference pair construction (TRL/HuggingFace compatible)

**Dashboard:** Streamlit, Plotly, deployed on HuggingFace Spaces

## Project Structure

```
readmission-risk-platform/
|
|-- flatten_csv.py              # PySpark feature engineering pipeline
|-- analysis_and_model.py       # Statistical tests + XGBoost + SHAP
|-- generate_summaries.py       # LLM clinical summary generation (Groq)
|-- safety_evaluation.py        # Hallucination detection + LLM-as-judge + bias audit
|-- dpo_preparation.py          # DPO preference pair construction
|-- app.py                      # Streamlit dashboard (5 tabs)
|-- lambda_package/
|   |-- lambda_function.py      # AWS Lambda inference endpoint
|-- results/
|   |-- shap_summary.png        # SHAP feature importance plot
|   |-- shap_bar.png            # Mean SHAP values
|   |-- model_curves.png        # ROC + Precision-Recall curves
|   |-- kaplan_meier_curves.png # Survival analysis curves
|   |-- exploratory_analysis.png# EDA visualizations
|   |-- statistical_findings.txt# All test results
|   |-- clinical_summaries.csv  # 100 generated summaries
|   |-- evaluated_summaries.csv # Summaries with safety scores
|   |-- dpo_pairs.json          # 100 DPO preference pairs
|   |-- evaluation_report.txt   # Safety evaluation report
|-- staging/
|   |-- patient_features_csv/   # Feature table (CSV for inspection)
|-- README.md
```

## Pipeline Stages in Detail

### Stage 1-2: Data Generation and Feature Engineering
Generated 2,303 synthetic patients using Synthea targeting Massachusetts demographics. Built a PySpark pipeline that reads clinical CSVs, detects 30-day readmission events using LAG window functions over patient-ordered encounter sequences, computes the Charlson Comorbidity Index by mapping diagnosis codes to 17 weighted disease categories, and engineers polypharmacy (5+ medications) and ED utilization features. Output is partitioned Parquet uploaded to a 3-layer S3 data lake with Glue catalog registration.

### Stage 3: SQL Analytics and Statistical Validation
Ran a 6-CTE Athena query joining patient features, conditions, encounters, and medications to produce readmission risk profiles by diagnosis, age, and gender. Validated findings with chi-square test (readmission varies significantly by age, p < 0.000001), Mann-Whitney U (readmitted patients have significantly longer stays, 6.4 vs 4.6 days, p < 0.000001), and Kaplan-Meier survival analysis showing divergent time-to-readmission curves by age group (log-rank p = 0.000075).

### Stage 4: Machine Learning
Trained a calibrated XGBoost classifier with 5-fold stratified cross-validation. The model achieves AUC-ROC of 0.865 and catches 86% of actual readmissions (recall = 0.86). SHAP TreeExplainer identifies the top risk drivers: age, length of stay, ED visit count, and medication burden. Model deployed as AWS Lambda function with public endpoint and S3 prediction logging.

### Stage 5: LLM Summaries and Safety Evaluation
Generated 100 clinical discharge planning summaries using LLaMA 3.1 (Groq) with strict grounding prompts. Evaluated through: (1) rule-based hallucination detection checking for fabricated medications, lab values, and diagnoses not in source data, (2) LLM-as-judge scoring on faithfulness, clinical safety, demographic neutrality, and actionability, (3) demographic bias audit testing whether summary quality varies by gender, age, and clinical complexity.

### Stage 6: DPO Alignment
Constructed 100 preference pairs pairing safe (grounded) summaries against hallucinated versions containing fabricated medication recommendations and lab values. Dataset formatted in standard JSONL for TRL DPO training. Training configuration documented for Flan-T5-Small on Google Colab T4 GPU.

## How to Run

**Prerequisites:** Python 3.11+, Java 11 (for PySpark), Java 17+ (for Synthea), AWS account

```bash
# 1. Generate data (needs Java 17+)
java -jar synthea-with-dependencies.jar -p 2000 Massachusetts --exporter.csv.export=true --exporter.fhir.export=false

# 2. Run PySpark pipeline (needs Java 11)
export PYSPARK_PYTHON=python
export PYSPARK_DRIVER_PYTHON=python
python flatten_csv.py

# 3. Statistical analysis + ML modeling
python analysis_and_model.py

# 4. Generate LLM summaries (needs Groq API key)
python generate_summaries.py

# 5. Safety evaluation
python safety_evaluation.py

# 6. DPO pairs
python dpo_preparation.py

# 7. Launch dashboard
streamlit run app.py
```

## What I Learned Building This

Nested FHIR JSON is genuinely difficult to process at scale. PySpark's S3A connector requires separate credential configuration from the AWS CLI. Downloading 100K small files over a network is orders of magnitude slower than generating data locally (data locality principle). Synthea uses SNOMED codes internally rather than ICD-10, which affects CCI mapping. LLMs follow grounding rules better with explicit prohibitions in the prompt. The hardest patients to summarize safely are the most complex ones.

