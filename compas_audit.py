# compas_audit.py
# Run python compas_audit.py
# Requirements (manual path) pandas, numpy, scikit-learn, matplotlib, seaborn (seaborn optional)
# Optional pip install aif360 (if you want to run AIF360 parts)
#
# Notes The script downloads the COMPAS CSV from ProPublica if not present.

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# -----------------------
# 1) Download dataset (ProPublica release)
# -----------------------
DATA_URL = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
LOCAL = "compas-scores-two-years.csv"

if not os.path.exists(LOCAL):
    print("Downloading COMPAS dataset...")
    try:
        import urllib.request
        urllib.request.urlretrieve(DATA_URL, LOCAL)
        print("Downloaded to", LOCAL)
    except Exception as e:
        print("Failed to download automatically. Please download from ProPublica and place as", LOCAL)
        raise

# -----------------------
# 2) Load and filter dataset similarly to ProPublica
# -----------------------
df = pd.read_csv(LOCAL)
# Use standard filtering used in analyses
# Keep rows with days_b_screening_arrest = 30 and = -30, charge degree is 'M' or 'F', is_recid not null
df = df[(df['days_b_screening_arrest'] >= 30) & (df['days_b_screening_arrest'] <= -30)]
df = df[df['is_recid'].notna()]
df = df[df['c_charge_degree'].isin(['M', 'F'])]
df = df[df['score_text'].notna()]

# Create binary predicted label (high risk vs low/medium)
# In COMPAS score_text, values are 'Low', 'Medium', 'High'
df['predicted_high'] = df['score_text'].apply(lambda x: 1 if x == 'High' else 0)
df['actual_recid'] = df['is_recid'].astype(int)
df['race'] = df['race'].str.strip()

# Focus on Black and White groups for parity checks (as in prior studies)
df_bw = df[df['race'].isin(['African-American', 'Caucasian'])].copy()
df_bw['protected_black'] = (df_bw['race'] == 'African-American').astype(int)

# -----------------------
# 3) Compute group-wise confusion matrices & error rates
# -----------------------
def group_metrics(df, group_col, group_val):
    sub = df[df[group_col] == group_val]
    tn, fp, fn, tp = confusion_matrix(sub['actual_recid'], sub['predicted_high'], labels=[0,1]).ravel()
    n = len(sub)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    fnr = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    tpr = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    selection_rate = sub['predicted_high'].mean()
    return dict(n=n, tp=tp, fp=fp, tn=tn, fn=fn, fpr=fpr, fnr=fnr, tpr=tpr, ppv=ppv, selection_rate=selection_rate)

metrics = {}
for val in df_bw['race'].unique():
    metrics[val] = group_metrics(df_bw, 'race', val)

print("Group metrics (Black vs White)")
for k,v in metrics.items():
    print(k, v)

# -----------------------
# 4) Visualize FPR & FNR by race
# -----------------------
races = list(metrics.keys())
fprs = [metrics[r]['fpr'] for r in races]
fnrs = [metrics[r]['fnr'] for r in races]
selection_rates = [metrics[r]['selection_rate'] for r in races]

plt.figure(figsize=(8,5))
x = np.arange(len(races))
plt.bar(x - 0.25, fprs, width=0.25, label='FPR')
plt.bar(x + 0.00, fnrs, width=0.25, label='FNR')
plt.bar(x + 0.25, selection_rates, width=0.25, label='Selection Rate')
plt.xticks(x, races)
plt.ylabel('Rate')
plt.title('Error & Selection Rates by Race (COMPAS)')
plt.legend()
plt.tight_layout()
plt.savefig('compas_group_error_rates.png', dpi=150)
print("Saved compas_group_error_rates.png")

# -----------------------
# 5) Optional AIF360 snippet (uncomment to use if you installed aif360)
# -----------------------

# pip install aif360
from aif360.datasets import StandardDataset
from aif360.metrics import ClassificationMetric
from aif360.algorithms.postprocessing import EqOddsPostprocessing

# Convert dataframe to AIF360 StandardDataset
dataset = StandardDataset(df_bw, label_name='actual_recid',
                          favorable_classes=[0], # depends on definition here 0=no recidivism might be favorable
                          protected_attribute_names=['protected_black'],
                          privileged_classes=[[0]])  # privileged = white (we defined protected_black=1)
# compute classification metrics (predictions)
preds = df_bw['predicted_high'].values
dataset_pred = dataset.copy()
dataset_pred.labels = preds.reshape(-1,1)
cm = ClassificationMetric(dataset, dataset_pred,
                          unprivileged_groups=[{'protected_black': 1}],
                          privileged_groups=[{'protected_black': 0}])
print("AIF360 - FPR difference", cm.false_positive_rate_difference())
print("AIF360 - TPR difference", cm.true_positive_rate_difference())


# -----------------------
# 6) Save group confusion matrices to CSV
# -----------------------
out = []
for r,v in metrics.items():
    vrow = v.copy()
    vrow['race'] = r
    out.append(vrow)
pd.DataFrame(out).to_csv('compas_group_metrics.csv', index=False)
print("Saved compas_group_metrics.csv")

# End
print("Done. Review compas_group_error_rates.png and compas_group_metrics.csv")
