import json,logging,os,time
from pathlib import Path
from datetime import datetime,timezone
import joblib,pandas as pd
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,ConfigDict
from prometheus_client import Counter,Histogram,make_asgi_app
from app.features import prepare_inference_frame
ROOT=Path(__file__).resolve().parents[1]; ART=Path(os.getenv("ARTIFACT_DIR",ROOT/"artifacts")); LOG=Path(os.getenv("LOG_DIR",ROOT/"logs")); LOG.mkdir(parents=True,exist_ok=True)
logging.basicConfig(level=logging.INFO); logger=logging.getLogger("hotel-api")
MODEL=joblib.load(ART/"hotel_cancellation_model.joblib") if (ART/"hotel_cancellation_model.joblib").exists() else None
META=json.loads((ART/"hotel_cancellation_metadata.json").read_text(encoding="utf-8")) if (ART/"hotel_cancellation_metadata.json").exists() else {}
EXPECTED=META.get("expected_engineered_columns",[])
app=FastAPI(title="Hotel Booking Cancellation API",version="1.0.0")
REQ=Counter("prediction_requests_total","Prediction requests"); ERR=Counter("prediction_errors_total","Prediction errors"); LAT=Histogram("prediction_latency_seconds","Prediction latency",buckets=(.005,.01,.025,.05,.1,.25,.5,1,2,5)); PRED=Counter("predictions_total","Successful predictions"); CANCEL=Counter("predicted_cancellations_total","Predicted cancellations")
class Booking(BaseModel):
 model_config=ConfigDict(extra="allow")
 hotel:str; lead_time:float; arrival_date_year:int; arrival_date_month:str; arrival_date_week_number:int; arrival_date_day_of_month:int
 stays_in_weekend_nights:float; stays_in_week_nights:float; adults:float; children:float=0; babies:float=0; meal:str="BB"; country:str="Unknown"; market_segment:str="Online TA"; distribution_channel:str="TA/TO"; is_repeated_guest:int=0; previous_cancellations:int=0; previous_bookings_not_canceled:int=0; reserved_room_type:str="A"; deposit_type:str="No Deposit"; agent:str="-1"; customer_type:str="Transient"; adr:float; required_car_parking_spaces:int=0; total_of_special_requests:int=0
@app.get("/health")
def health():
 if MODEL is None: raise HTTPException(503,"Model artifact is missing")
 return {"status":"ok","model":META.get("model","hotel_cancellation_model")}
@app.post("/predict")
def predict(booking:Booking):
 REQ.inc(); started=time.perf_counter()
 try:
  if MODEL is None: raise RuntimeError("Model artifact is missing")
  x=prepare_inference_frame(pd.DataFrame([booking.model_dump()]),EXPECTED); prob=float(MODEL.predict_proba(x)[0,1]); pred=int(prob>=float(META.get("classification_threshold",.5)))
  PRED.inc(); CANCEL.inc() if pred else None
  row={"timestamp":datetime.now(timezone.utc).isoformat(),"input":booking.model_dump(),"prediction":pred,"p_cancel":prob}
  with (LOG/"predictions.jsonl").open("a",encoding="utf-8") as f: f.write(json.dumps(row,ensure_ascii=False)+"\n")
  return {"is_canceled":pred,"p_cancel":round(prob,6)}
 except Exception as e:
  ERR.inc(); logger.exception("Prediction failed"); raise HTTPException(400,str(e)) from e
 finally: LAT.observe(time.perf_counter()-started)
app.mount("/metrics",make_asgi_app())
