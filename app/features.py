import numpy as np
import pandas as pd
MONTH_TO_NUM={"January":1,"February":2,"March":3,"April":4,"May":5,"June":6,"July":7,"August":8,"September":9,"October":10,"November":11,"December":12}
LEAKAGE=["reservation_status","reservation_status_date","assigned_room_type","booking_changes","days_in_waiting_list","company"]
def clean_bookings(frame):
 df=frame.drop_duplicates().copy()
 for c in ["lead_time","stays_in_weekend_nights","stays_in_week_nights","adults","children","babies"]:
  if c in df: df.loc[df[c]<0,c]=np.nan
 guests=["adults","children","babies"]
 if not set(guests).issubset(df.columns): raise ValueError(f"Missing columns: {sorted(set(guests)-set(df.columns))}")
 df=df.loc[df[guests].fillna(0).sum(axis=1)>0].copy()
 if "adr" in df: df.loc[df.adr<0,"adr"]=np.nan
 df=df.drop(columns=LEAKAGE,errors="ignore")
 if "is_canceled" in df:
  df=df.dropna(subset=["is_canceled"]).copy(); df["is_canceled"]=df["is_canceled"].astype(int)
 return df
def make_features(frame):
 r=frame.copy()
 if "arrival_date_month" not in r: raise ValueError("arrival_date_month is required")
 months=r.arrival_date_month.map(MONTH_TO_NUM)
 if months.isna().any(): raise ValueError("Unknown or missing arrival_date_month")
 r["arrival_month_sin"]=np.sin(2*np.pi*months/12); r["arrival_month_cos"]=np.cos(2*np.pi*months/12)
 r["total_nights"]=r.stays_in_weekend_nights+r.stays_in_week_nights
 r["total_guests"]=r[["adults","children","babies"]].fillna(0).sum(axis=1)
 r["has_children"]=((r.children.fillna(0)+r.babies.fillna(0))>0).astype(int)
 r["adr_per_guest"]=r.adr/r.total_guests.replace(0,np.nan)
 r["lead_time_group"]=pd.cut(r.lead_time,bins=[-0.1,7,30,90,365,np.inf],labels=["0-7","8-30","31-90","91-365","365+"]).astype("object")
 r["agent"]=pd.to_numeric(r.agent,errors="coerce").fillna(-1).astype(int).astype(str)
 return r.drop(columns=["arrival_date_month"],errors="ignore")
def prepare_inference_frame(frame,expected=None):
 x=make_features(frame)
 if expected:
  missing=sorted(set(expected)-set(x.columns))
  if missing: raise ValueError(f"Missing model features: {missing}")
  x=x[list(expected)]
 return x
