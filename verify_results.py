# verigy_result
# -------------
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
B=Path(__file__).resolve().parent
raw=pd.read_csv(B/'apartments_for_rent_classified_10K.csv',sep=';',encoding='cp1252')
clean=pd.read_csv(B/'apartments_cleaned_10K.csv'); data=pd.read_csv(B/'apartments_analysis_10K.csv')
assert raw.shape==(10000,22) and clean.shape==(9879,18) and data.shape==(9878,18)
assert data.id.is_unique and not data.isna().any().any()
audit=pd.read_csv(B/'ml_10K/split_audit.csv'); pred=pd.read_csv(B/'ml_10K/test_predictions.csv'); m=pd.read_csv(B/'ml_10K/model_comparison.csv').set_index('model').loc['Random Forest']
assert set(audit.query("split == 'train'").group).isdisjoint(audit.query("split == 'test'").group)
assert set(pred.id)==set(audit.query("split == 'test'").id) and len(pred)==1983
for calc,key in [(mean_absolute_error,'test_mae'),(root_mean_squared_error,'test_rmse'),(r2_score,'test_r2')]:
    assert np.isclose(calc(pred.actual_price,pred.predicted_price),m[key])
print('Verified dataset dimensions, missingness, split isolation and saved prediction metrics.')
