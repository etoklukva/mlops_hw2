import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,roc_auc_score
ROOT=Path(__file__).resolve().parents[1]; df=pd.read_csv(ROOT/"artifacts/candidate/test_predictions.csv"); y=df.actual_is_canceled; p=df.predicted_is_canceled; proba=df.p_cancel
metrics={"F1":float(f1_score(y,p)),"Precision":float(precision_score(y,p,zero_division=0)),"Recall":float(recall_score(y,p,zero_division=0)),"Accuracy":float(accuracy_score(y,p)),"ROC-AUC":float(roc_auc_score(y,proba))}; print(json.dumps(metrics,indent=2))
baseline=ROOT/"artifacts/final_metrics.json"
if baseline.exists():
 old=json.loads(baseline.read_text()); print("\nBaseline comparison")
 for k,v in metrics.items():
  if k in old: print(f"{k}: {v:.4f} vs {float(old[k]):.4f} (delta {v-float(old[k]):+.4f})")
