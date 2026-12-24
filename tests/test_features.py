import pandas as pd
from app.features import make_features
def test_feature_engineering():
 x=pd.DataFrame([{"hotel":"Resort Hotel","lead_time":45,"arrival_date_year":2017,"arrival_date_month":"July","arrival_date_week_number":28,"arrival_date_day_of_month":15,"stays_in_weekend_nights":1,"stays_in_week_nights":3,"adults":2,"children":0,"babies":0,"adr":120.0,"agent":"9"}]); y=make_features(x); assert "arrival_date_month" not in y; assert y.loc[0,"total_nights"]==4; assert y.loc[0,"total_guests"]==2; assert y.loc[0,"lead_time_group"]=="31-90"
