import argparse,json,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd,mlflow,mlflow.sklearn
from imblearn import FunctionSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score,precision_score,recall_score,accuracy_score,roc_auc_score
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,QuantileTransformer
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from app.features import clean_bookings,make_features
def augment(X,y,target_ratio=.70,random_state=42):
 X=X.copy().reset_index(drop=True); y=pd.Series(np.asarray(y).astype(int)); counts=y.value_counts()
 if len(counts)!=2:return X,y
 minority=int(counts.idxmin()); n=max(0,int(np.ceil(target_ratio*counts.max()))-int(counts.min()))
 if not n:return X,y
 rng=np.random.default_rng(random_state); pos=np.flatnonzero(y.to_numpy()==minority); extra=X.iloc[rng.choice(pos,n,replace=True)].copy().reset_index(drop=True)
 price=pd.to_numeric(extra.adr,errors="coerce").to_numpy(float); extra["adr"]=np.where(np.isfinite(price),np.maximum(0,price*rng.normal(1,.015,n)),np.nan); extra["adr_per_guest"]=extra.adr/extra.total_guests.replace(0,np.nan)
 return pd.concat([X,extra],ignore_index=True),pd.concat([y,pd.Series(np.full(n,minority))],ignore_index=True)
def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/hotel_bookings.csv"); p.add_argument("--artifacts",default="artifacts/candidate"); p.add_argument("--sample-size",type=int,default=45000); p.add_argument("--seed",type=int,default=42); p.add_argument("--mlflow-uri",default="file:./mlruns"); a=p.parse_args(); out=Path(a.artifacts); out.mkdir(parents=True,exist_ok=True)
 df=make_features(clean_bookings(pd.read_csv(a.data)))
 if len(df)>a.sample_size: df,_=train_test_split(df,train_size=a.sample_size,stratify=df.is_canceled,random_state=a.seed)
 df=df.sample(frac=1,random_state=a.seed).reset_index(drop=True); X=df.drop(columns="is_canceled"); y=df.is_canceled
 Xt,Xv,yt,yv=train_test_split(X,y,test_size=.2,stratify=y,random_state=a.seed); cat=Xt.select_dtypes(include=["object","category","string"]).columns.tolist(); num=[c for c in Xt if c not in cat]
 prep=ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("qt",QuantileTransformer(n_quantiles=min(300,len(Xt)),output_distribution="normal",random_state=a.seed))]),num),("cat",Pipeline([("imp",SimpleImputer(strategy="constant",fill_value="Unknown")),("ohe",OneHotEncoder(handle_unknown="infrequent_if_exist",min_frequency=30,sparse_output=True))]),cat)],remainder="drop",sparse_threshold=.3)
 params=json.loads((Path("params.json")).read_text()) if Path("params.json").exists() else {"n_estimators":150,"max_depth":15,"min_samples_leaf":2,"max_features":.7}
 pipe=ImbPipeline([("augment",FunctionSampler(func=augment,kw_args={"target_ratio":.70,"random_state":a.seed},validate=False)),("preprocess",prep),("model",RandomForestClassifier(random_state=a.seed,n_jobs=-1,**params))])
 cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=a.seed); cv_scores=cross_val_score(pipe,Xt,yt,scoring="f1",cv=cv,n_jobs=1); pipe.fit(Xt,yt); inference=Pipeline([("preprocess",pipe.named_steps["preprocess"]),("model",pipe.named_steps["model"])])
 pred=inference.predict(Xv); prob=inference.predict_proba(Xv)[:,1]; metrics={"F1":float(f1_score(yv,pred)),"Precision":float(precision_score(yv,pred,zero_division=0)),"Recall":float(recall_score(yv,pred,zero_division=0)),"Accuracy":float(accuracy_score(yv,pred)),"ROC-AUC":float(roc_auc_score(yv,prob)),"CV_F1_mean":float(cv_scores.mean()),"CV_F1_std":float(cv_scores.std())}
 joblib.dump(inference,out/"hotel_cancellation_model.joblib",compress=3); meta={"task":"Hotel booking cancellation classification","target":"is_canceled","model":"RandomForestClassifier with minority augmentation","hyperparameters":params,"sampling_seed":a.seed,"classification_threshold":.5,"test_metrics":metrics,"final_cv_f1_mean":float(cv_scores.mean()),"expected_engineered_columns":Xt.columns.tolist(),"numeric_features":num,"categorical_features":cat,"feature_creation":"app.features.make_features"}; (out/"hotel_cancellation_metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8"); pd.DataFrame({"actual_is_canceled":yv.reset_index(drop=True),"predicted_is_canceled":pred,"p_cancel":prob}).to_csv(out/"test_predictions.csv",index=False); (out/"train_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
 mlflow.set_tracking_uri(a.mlflow_uri); mlflow.set_experiment("hotel-cancellation")
 with mlflow.start_run(run_name="random-forest-candidate"):
  mlflow.log_params(params); mlflow.log_param("seed",a.seed); mlflow.log_metrics(metrics); mlflow.log_artifacts(str(out),artifact_path="artifacts"); mlflow.sklearn.log_model(inference,artifact_path="model")
 print(json.dumps(metrics,indent=2))
if __name__=="__main__":main()
