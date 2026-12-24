import argparse,numpy as np,pandas as pd
def psi(reference,current,bins=10):
 r=pd.to_numeric(reference,errors="coerce").dropna(); c=pd.to_numeric(current,errors="coerce").dropna()
 if r.empty or c.empty: raise ValueError("Both lead_time samples must be non-empty")
 edges=np.unique(np.quantile(r,np.linspace(0,1,bins+1)))
 if len(edges)<3:return 0.0
 edges[0],edges[-1]=-np.inf,np.inf; rp=np.clip(np.histogram(r,bins=edges)[0]/len(r),1e-6,None); cp=np.clip(np.histogram(c,bins=edges)[0]/len(c),1e-6,None)
 return float(np.sum((cp-rp)*np.log(cp/rp)))
def main():
 p=argparse.ArgumentParser(); p.add_argument("--reference",default="data/train_reference.csv"); p.add_argument("--current",default="data/current_batch.csv"); a=p.parse_args(); score=psi(pd.read_csv(a.reference).lead_time,pd.read_csv(a.current).lead_time); print(f"PSI(lead_time)={score:.4f}"); print("ALERT: assess retraining" if score>=.25 else "WARNING: monitor" if score>=.10 else "No material drift detected")
if __name__=="__main__":main()
