# ================================================================
# STAGE 6: LLM Clinical Summary Generation
# ================================================================

import json
import os
import pandas as pd
from groq import Groq
import time

HOME = os.path.expanduser("~").replace("\\", "/")
STAGING = f"{HOME}/Desktop/readmission-project/staging"
OUTPUT = f"{HOME}/Desktop/readmission-project/results"

# Load your Groq API key
GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"
client = Groq(api_key=GROQ_API_KEY)

print("=" * 60)
print("STAGE 6: LLM Clinical Summary Generation")
print("=" * 60)

# ============================================
# LOAD PATIENT DATA
# ============================================
print("\n[1/3] Loading patient data...")

csv_dir = f"{STAGING}/patient_features_csv/"
csv_file = [f for f in os.listdir(csv_dir) if f.endswith('.csv')][0]
df = pd.read_csv(f"{csv_dir}/{csv_file}")

# Sample 100 patients (mix of high, medium, low risk)
# We'll compute risk scores using the same logic as Lambda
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
    lambda x: 'HIGH' if x > 0.6 else 'MEDIUM' if x > 0.35 else 'LOW'
)

# Sample: 40 HIGH, 30 MEDIUM, 30 LOW (or whatever is available)
sample_dfs = []
for tier, n in [('HIGH', 40), ('MEDIUM', 30), ('LOW', 30)]:
    tier_df = df[df['risk_tier'] == tier]
    sample_dfs.append(tier_df.sample(n=min(n, len(tier_df)), random_state=42))

sample = pd.concat(sample_dfs).reset_index(drop=True)
print(f"       Sampled {len(sample)} patients for summary generation")
print(f"       Risk tier distribution: {sample['risk_tier'].value_counts().to_dict()}")

# ============================================
# GENERATE SUMMARIES
# ============================================
print("\n[2/3] Generating clinical summaries via Groq (LLaMA 3)...")

def generate_clinical_summary(row):
    """Generate a clinical discharge planning summary for one patient"""
    
    prompt = f"""You are a clinical decision support AI generating a brief risk 
summary for a care team discharge planning meeting.

STRICT RULES:
- Use ONLY information explicitly provided below
- Do NOT invent medications, lab values, or diagnoses not listed
- Do NOT make specific dosing recommendations
- Flag if data is insufficient to make recommendations

Patient Risk Data:
- 30-day readmission risk: {row['risk_score']:.3f} ({row['risk_tier']})
- Charlson Comorbidity Index: {row['cci_score']}
- Age: {row['age']} ({row['age_group']})
- Gender: {row['gender']}
- Primary diagnosis: {row['primary_diagnosis']}
- Total medications: {row['medication_count']}
- Polypharmacy flag: {'Yes' if row['polypharmacy_flag'] == 1 else 'No'}
- ED visits in record: {row['ed_visit_count']}
- Length of stay: {row['length_of_stay']} days

Generate a 3-sentence clinical discharge planning summary. 
Sentence 1: State the risk level and primary drivers.
Sentence 2: Note the key clinical concern.
Sentence 3: Suggest a follow-up action appropriate to the risk level."""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=200
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {str(e)}"

summaries = []
for i, row in sample.iterrows():
    if i % 10 == 0:
        print(f"       Generating summary {i+1}/{len(sample)}...")
    
    summary = generate_clinical_summary(row)
    summaries.append({
        'patient_id': row['patient_id'],
        'risk_score': row['risk_score'],
        'risk_tier': row['risk_tier'],
        'cci_score': row['cci_score'],
        'age': row['age'],
        'age_group': row['age_group'],
        'gender': row['gender'],
        'primary_diagnosis': row['primary_diagnosis'],
        'medication_count': row['medication_count'],
        'ed_visit_count': row['ed_visit_count'],
        'length_of_stay': row['length_of_stay'],
        'polypharmacy_flag': row['polypharmacy_flag'],
        'summary': summary
    })
    
    # Rate limiting — Groq free tier has limits
    time.sleep(1)

summaries_df = pd.DataFrame(summaries)

# ============================================
# SAVE
# ============================================
print("\n[3/3] Saving summaries...")

summaries_df.to_csv(f"{OUTPUT}/clinical_summaries.csv", index=False)
summaries_df.to_json(f"{OUTPUT}/clinical_summaries.json", orient='records', indent=2)

# Show examples
print("\n--- SAMPLE SUMMARIES ---\n")
for tier in ['HIGH', 'MEDIUM', 'LOW']:
    example = summaries_df[summaries_df['risk_tier'] == tier].iloc[0]
    print(f"[{tier} RISK] Patient age {example['age']}, CCI={example['cci_score']}")
    print(f"  {example['summary']}")
    print()

error_count = summaries_df['summary'].str.startswith('ERROR').sum()
print(f"Summaries generated: {len(summaries_df)}")
print(f"Errors: {error_count}")
print(f"Saved to: {OUTPUT}/clinical_summaries.csv")
print("Stage 6 complete!")