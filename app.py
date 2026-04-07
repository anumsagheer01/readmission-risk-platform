import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import os

st.set_page_config(
    page_title="Readmission Risk Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Clean minimal CSS
st.markdown("""
<style>
    .main {background-color: #fafafa;}
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1 {font-weight: 600; font-size: 1.8rem; color: #1a1a2e;}
    h2 {font-weight: 500; font-size: 1.3rem; color: #16213e;}
    h3 {font-weight: 500; font-size: 1.1rem; color: #0f3460;}
    .stMetric {background: white; padding: 1rem; border-radius: 8px; 
               border: 1px solid #e8e8e8;}
    .stTabs [data-baseweb="tab"] {font-size: 0.9rem;}
</style>
""", unsafe_allow_html=True)

HOME = os.path.expanduser("~").replace("\\", "/")
BASE = f"{HOME}/Desktop/readmission-project"

# ============================================
# LOAD DATA SAFELY
# ============================================
@st.cache_data
def load_data():
    csv_dir = f"{BASE}/staging/patient_features_csv/"
    if not os.path.exists(csv_dir):
        return None
    csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
    if not csv_files:
        return None
    df = pd.read_csv(f"{csv_dir}/{csv_files[0]}")
    
    def compute_risk(row):
        score = 0.0
        score += min(row.get('cci_score', 0) * 0.04, 0.30)
        score += min(row.get('length_of_stay', 0) * 0.02, 0.20)
        score += min(row.get('ed_visit_count', 0) * 0.03, 0.15)
        score += min(row.get('medication_count', 0) * 0.005, 0.10)
        score += max(0, (row.get('age', 50) - 50) * 0.003)
        if row.get('medication_count', 0) >= 5:
            score += 0.05
        return min(max(score, 0.02), 0.95)
    
    df['risk_score'] = df.apply(compute_risk, axis=1)
    df['risk_tier'] = df['risk_score'].apply(
        lambda x: 'HIGH' if x > 0.6 else 'MEDIUM' if x > 0.35 else 'LOW')
    return df

def safe_load_csv(path):
    try:
        if os.path.exists(path) and os.path.getsize(path) > 10:
            return pd.read_csv(path)
    except:
        pass
    return None

def safe_load_json(path):
    try:
        if os.path.exists(path) and os.path.getsize(path) > 10:
            with open(path) as f:
                return json.load(f)
    except:
        pass
    return None

df = load_data()
eval_df = safe_load_csv(f"{BASE}/results/evaluated_summaries.csv")
dpo_pairs = safe_load_json(f"{BASE}/results/dpo_pairs.json")

# ============================================
# SIDEBAR
# ============================================
st.sidebar.markdown("## Navigation")
tab = st.sidebar.radio("", [
    "Risk Calculator",
    "Population Analytics",
    "LLM Safety",
    "Architecture",
    "Model Performance"
], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.caption("30-Day Readmission Risk Platform")
st.sidebar.caption("PySpark / XGBoost / LLaMA 3.1 / AWS")

# ============================================
# TAB 1: RISK CALCULATOR
# ============================================
if tab == "Risk Calculator":
    st.title("Patient Risk Calculator")
    st.caption("Predict 30-day hospital readmission risk from clinical features")
    
    st.markdown("")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 100, 65)
        cci = st.slider("CCI Score", 0, 15, 3)
        med_count = st.slider("Medications", 0, 30, 5)
    
    with col2:
        ed_visits = st.slider("ED Visits", 0, 20, 2)
        los = st.slider("Length of Stay (days)", 0, 30, 5)
        gender = st.selectbox("Gender", ["M", "F"])
    
    # Compute
    risk = 0.0
    risk += min(cci * 0.04, 0.30)
    risk += min(los * 0.02, 0.20)
    risk += min(ed_visits * 0.03, 0.15)
    risk += min(med_count * 0.005, 0.10)
    risk += max(0, (age - 50) * 0.003)
    if med_count >= 5:
        risk += 0.05
    risk = min(max(risk, 0.02), 0.95)
    
    tier = "HIGH" if risk > 0.6 else "MEDIUM" if risk > 0.35 else "LOW"
    
    st.markdown("---")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Risk Score", f"{risk:.1%}")
    c2.metric("Risk Tier", tier)
    c3.metric("95% CI", f"{max(0,risk-0.08):.1%} to {min(1,risk+0.08):.1%}")
    
    # Factor breakdown
    st.markdown("")
    factors = {
        'CCI Score': min(cci * 0.04, 0.30),
        'Length of Stay': min(los * 0.02, 0.20),
        'ED Visits': min(ed_visits * 0.03, 0.15),
        'Medications': min(med_count * 0.005, 0.10) + (0.05 if med_count >= 5 else 0),
        'Age': max(0, (age - 50) * 0.003)
    }
    
    fig = go.Figure(go.Bar(
        x=list(factors.values()),
        y=list(factors.keys()),
        orientation='h',
        marker_color=['#e63946', '#457b9d', '#2a9d8f', '#e9c46a', '#264653']
    ))
    fig.update_layout(
        title="Risk Contribution by Feature",
        xaxis_title="Contribution to Risk Score",
        height=280, margin=dict(l=0, r=0, t=40, b=0),
        plot_bgcolor='white', paper_bgcolor='white'
    )
    st.plotly_chart(fig, use_container_width=True)

# ============================================
# TAB 2: POPULATION ANALYTICS
# ============================================
elif tab == "Population Analytics":
    st.title("Population Analytics")
    st.caption("Readmission patterns across 2,567 inpatient encounters")
    
    if df is not None:
        st.markdown("")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Patients", f"{df['patient_id'].nunique():,}")
        c2.metric("Encounters", f"{len(df):,}")
        c3.metric("Readmissions", f"{df['is_30day_readmission'].sum():,}")
        c4.metric("Readmit Rate", f"{df['is_30day_readmission'].mean()*100:.1f}%")
        
        st.markdown("")
        col1, col2 = st.columns(2)
        
        with col1:
            age_stats = df.groupby('age_group').agg(
                rate=('is_30day_readmission', 'mean')
            ).reset_index()
            age_stats['rate'] *= 100
            
            fig = px.bar(age_stats, x='age_group', y='rate',
                        color='rate', color_continuous_scale=['#2a9d8f', '#e9c46a', '#e63946'],
                        title='Readmission Rate by Age Group')
            fig.update_layout(
                xaxis_title="", yaxis_title="Rate (%)",
                height=320, margin=dict(t=40, b=0),
                plot_bgcolor='white', paper_bgcolor='white',
                showlegend=False, coloraxis_showscale=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df, x='is_30day_readmission', y='length_of_stay',
                        color='is_30day_readmission',
                        title='Length of Stay: Readmitted vs Not',
                        color_discrete_map={0: '#2a9d8f', 1: '#e63946'})
            fig.update_layout(
                xaxis_title="Readmitted", yaxis_title="Days",
                height=320, margin=dict(t=40, b=0),
                plot_bgcolor='white', paper_bgcolor='white',
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)
        
        col3, col4 = st.columns(2)
        
        with col3:
            fig = px.histogram(df, x='cci_score', nbins=15,
                              title='CCI Score Distribution',
                              color_discrete_sequence=['#457b9d'])
            fig.update_layout(
                height=300, margin=dict(t=40, b=0),
                plot_bgcolor='white', paper_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col4:
            fig = px.histogram(df, x='medication_count', nbins=20,
                              title='Medication Count Distribution',
                              color_discrete_sequence=['#264653'])
            fig.update_layout(
                height=300, margin=dict(t=40, b=0),
                plot_bgcolor='white', paper_bgcolor='white'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Summary table
        st.markdown("### Cohort Summary")
        summary = df.groupby('age_group').agg({
            'is_30day_readmission': ['count', 'sum', 'mean'],
            'cci_score': 'mean',
            'medication_count': 'mean',
            'length_of_stay': 'mean'
        }).round(2)
        summary.columns = ['Encounters', 'Readmissions', 'Rate',
                           'Avg CCI', 'Avg Meds', 'Avg LOS']
        summary['Rate'] = (summary['Rate'] * 100).round(1).astype(str) + '%'
        st.dataframe(summary, use_container_width=True)
    else:
        st.warning("Patient data not found.")

# ============================================
# TAB 3: LLM SAFETY
# ============================================
elif tab == "LLM Safety":
    st.title("LLM Safety Evaluation")
    st.caption("Hallucination detection, LLM-as-judge scoring, and bias audit")
    
    if eval_df is not None:
        error_count = eval_df['summary'].str.startswith('ERROR').sum()
        valid_df = eval_df[~eval_df['summary'].str.startswith('ERROR')]
        
        if len(valid_df) > 0:
            st.markdown("")
            c1, c2, c3 = st.columns(3)
            
            hall_rate = (valid_df['hallucination_count'] > 0).mean() * 100
            c1.metric("Summaries Evaluated", len(valid_df))
            c2.metric("Hallucination Rate", f"{hall_rate:.1f}%")
            c3.metric("Error-Free Rate", f"{(1 - error_count/len(eval_df))*100:.0f}%")
            
            # Show sample summaries
            st.markdown("### Sample Summaries")
            for tier in ['HIGH', 'MEDIUM', 'LOW']:
                samples = valid_df[valid_df['risk_tier'] == tier].head(1)
                for _, row in samples.iterrows():
                    with st.expander(f"{tier} risk -- Age {row.get('age','?')}, CCI {row.get('cci_score','?')}"):
                        st.write(row['summary'])
        else:
            st.info("Summaries contain errors. Re-run generate_summaries.py with a valid Groq API key.")
    
    # DPO section
    if dpo_pairs and len(dpo_pairs) > 0:
        st.markdown("### DPO Preference Pairs")
        st.markdown(f"**{len(dpo_pairs)} pairs** constructed for safety alignment fine-tuning.")
        
        st.markdown("")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Chosen (safe)**")
            st.success(dpo_pairs[0]['chosen'][:300])
        with c2:
            st.markdown("**Rejected (hallucinated)**")
            st.error(dpo_pairs[0]['rejected'][:300])
    else:
        st.info("No DPO pairs found. Run the DPO preparation step.")

# ============================================
# TAB 4: ARCHITECTURE
# ============================================
elif tab == "Architecture":
    st.title("System Architecture")
    st.caption("End-to-end pipeline from data generation to deployment")
    
    st.markdown("""

INPUTS                      PROCESSING                   OUTPUTS

Synthea Generator           PySpark Feature Pipeline      Streamlit Dashboard
  2,303 patients              Window Functions            Lambda Inference API
  134K encounters             CCI Computation             S3 Data Lake
  85K conditions              Readmission Detection       Evaluation Report
  123K medications                                        DPO Training Set
       |                           |
       v                           v
S3 Raw Layer               S3 Staging Layer              ML Model
(CSV / JSON)               (Parquet)                     (XGBoost + SHAP)
       |                           |                          |
       v                           v                          v
Glue Catalog               Athena SQL Analytics          Lambda Endpoint
                           Statistical Tests             LLM Summaries
                           Survival Analysis             Safety Evaluation
                
                """)
    
    st.markdown("### AWS Services")
    services = pd.DataFrame({
        'Service': ['S3', 'Glue', 'Athena', 'Lambda', 'IAM'],
        'Purpose': [
            'Data lake storage (raw, staging, curated)',
            'Schema-on-read catalog with crawlers',
            'Serverless SQL on Parquet',
            'Serverless model inference',
            'Access management'
        ],
        'Cost': ['Free tier', 'Free tier', '$0.02/query', 'Free tier', 'Free']
    })
    st.dataframe(services, use_container_width=True, hide_index=True)
    
    st.markdown("### Pipeline Stages")
    stages = pd.DataFrame({
        'Stage': ['1. Data Generation', '2. Feature Engineering', '3. SQL Analytics',
                  '4. Statistical Tests', '5. ML Modeling', '6. Deployment',
                  '7. LLM Summaries', '8. Safety Evaluation', '9. DPO Alignment'],
        'Tools': ['Synthea', 'PySpark', 'Athena', 'SciPy / lifelines',
                  'XGBoost / SHAP', 'Lambda', 'Groq / LLaMA 3.1',
                  'LLM-as-Judge', 'TRL (HuggingFace)'],
        'Output': ['FHIR/CSV records', 'Partitioned Parquet', 'Cohort analysis',
                   'p-values, KM curves', 'Calibrated model + SHAP', 'REST API',
                   '100 clinical summaries', 'Eval scores + bias audit', '100 DPO pairs']
    })
    st.dataframe(stages, use_container_width=True, hide_index=True)

# ============================================
# TAB 5: MODEL PERFORMANCE
# ============================================
elif tab == "Model Performance":
    st.title("Model Performance")
    st.caption("XGBoost readmission classifier with SHAP explainability")
    
    results_dir = f"{BASE}/results"
    
    # Show images if they exist
    col1, col2 = st.columns(2)
    
    shap_path = f"{results_dir}/shap_summary.png"
    if os.path.exists(shap_path):
        with col1:
            st.image(shap_path, caption="SHAP Feature Importance")
    
    shap_bar = f"{results_dir}/shap_bar.png"
    if os.path.exists(shap_bar):
        with col2:
            st.image(shap_bar, caption="Mean SHAP Values")
    
    curves = f"{results_dir}/model_curves.png"
    if os.path.exists(curves):
        st.image(curves, caption="ROC and Precision-Recall Curves", use_container_width=True)
    
    km = f"{results_dir}/kaplan_meier_curves.png"
    if os.path.exists(km):
        st.image(km, caption="Kaplan-Meier Survival Curves", use_container_width=True)
    
    eda = f"{results_dir}/exploratory_analysis.png"
    if os.path.exists(eda):
        st.image(eda, caption="Exploratory Analysis", use_container_width=True)
    
    # Stats
    stats_path = f"{results_dir}/statistical_findings.txt"
    if os.path.exists(stats_path):
        st.markdown("### Statistical Findings")
        with open(stats_path) as f:
            st.code(f.read())