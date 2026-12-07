"""Run: python 05_machine_learning_10K.py [apartments_analysis_10K.csv]."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit,GroupKFold,GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error,root_mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('apartments_analysis_10K.csv')
out=p.parent/'ml_10K';out.mkdir(exist_ok=True)
d=pd.read_csv(p)
num=['square_feet','bedrooms','bathrooms','latitude','longitude']
cat=['cityname','state','pets_allowed']
bincols=['amenities_known','pool_listed','gym_listed','parking_listed','washer_dryer_listed']
cols=num+cat+bincols
X=d[cols].copy(); y=d.price
# Keep possible repeat listings together using a signature independent of the target.
sig=['cityname','state','latitude','longitude','square_feet','bedrooms','bathrooms']
groups=d.groupby(sig,sort=False).ngroup().to_numpy()
tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(X,y,groups))
assert not set(groups[tr]) & set(groups[te])
prep=ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=15),cat),('binary','passthrough',bincols)],sparse_threshold=0)
cv=GroupKFold(n_splits=5)
models=[('Linear Regression',LinearRegression(),{}),('Decision Tree',DecisionTreeRegressor(random_state=42),{'model__max_depth':[8,16,None],'model__min_samples_leaf':[2,8]}),('Random Forest',RandomForestRegressor(random_state=42,n_jobs=1,n_estimators=50),{'model__max_depth':[16,None],'model__min_samples_leaf':[1,4],'model__max_features':[.7]})]
scoring={'MAE':'neg_mean_absolute_error','RMSE':'neg_root_mean_squared_error','R2':'r2'}
res=[]; fits={}; cvrows=[]
for name,model,grid in models:
    pipe=Pipeline([('preprocess',prep),('model',model)])
    search=GridSearchCV(pipe,grid,scoring=scoring,refit='MAE',cv=cv,n_jobs=4,return_train_score=False)
    search.fit(X.iloc[tr],y.iloc[tr],groups=groups[tr]); fits[name]=search.best_estimator_
    ix=search.best_index_; c=search.cv_results_
    for i,params in enumerate(c['params']):
        cvrows.append({'model':name,'parameters':json.dumps(params),'cv_mae':-c['mean_test_MAE'][i],'cv_mae_sd':c['std_test_MAE'][i],'cv_rmse':-c['mean_test_RMSE'][i],'cv_r2':c['mean_test_R2'][i]})
    res.append({'model':name,'best_parameters':json.dumps(search.best_params_),'cv_mae':-c['mean_test_MAE'][ix],'cv_mae_sd':c['std_test_MAE'][ix],'cv_rmse':-c['mean_test_RMSE'][ix],'cv_r2':c['mean_test_R2'][ix]})
    print(name,res[-1],flush=True)
    pd.DataFrame(cvrows).to_csv(out/'cross_validation_results.csv',index=False)
# Choose on CV, not test. Evaluate all models once on the same holdout.
selected=min(res,key=lambda z:z['cv_mae'])['model']
for r in res:
    model=fits[r['model']];pred=model.predict(X.iloc[te]);r.update(test_mae=mean_absolute_error(y.iloc[te],pred),test_rmse=root_mean_squared_error(y.iloc[te],pred),test_r2=r2_score(y.iloc[te],pred),train_mae=mean_absolute_error(y.iloc[tr],model.predict(X.iloc[tr])))
base=DummyRegressor(strategy='median').fit(X.iloc[tr],y.iloc[tr]);bp=base.predict(X.iloc[te]);best=fits[selected]; pred=best.predict(X.iloc[te]);
metrics=pd.DataFrame(res);metrics.to_csv(out/'model_comparison.csv',index=False)
summary={'selected_model':selected,'total_rows':len(d),'train_rows':len(tr),'test_rows':len(te),'unique_groups':int(len(np.unique(groups))),'repeated_signature_extra_rows':int(len(d)-len(np.unique(groups))),'train_groups':len(set(groups[tr])),'test_groups':len(set(groups[te])),'group_overlap':0,'baseline_median':float(base.constant_.item()),'baseline_mae':mean_absolute_error(y.iloc[te],bp),'baseline_rmse':root_mean_squared_error(y.iloc[te],bp),'baseline_r2':r2_score(y.iloc[te],bp),'median_absolute_error':float(np.median(abs(y.iloc[te].to_numpy()-pred))),'within_200_pct':float(np.mean(abs(y.iloc[te].to_numpy()-pred)<=200)*100),'sklearn_version':sklearn.__version__}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
pd.DataFrame({'id':d.id,'group':groups,'split':np.where(np.isin(np.arange(len(d)),te),'test','train')}).to_csv(out/'split_audit.csv',index=False)
pd.DataFrame({'id':d.id.iloc[te],'actual_price':y.iloc[te],'predicted_price':pred,'absolute_error':abs(y.iloc[te]-pred)}).to_csv(out/'test_predictions.csv',index=False)
joblib.dump(best,out/'selected_model.joblib',compress=3)
imp=permutation_importance(best,X.iloc[te],y.iloc[te],scoring='neg_mean_absolute_error',n_repeats=4,random_state=42,n_jobs=2)
importance=pd.DataFrame({'feature':cols,'mae_increase':imp.importances_mean,'std':imp.importances_std}).sort_values('mae_increase',ascending=False);importance.to_csv(out/'feature_importance.csv',index=False)
idx=int(np.argmin(abs(pred-np.median(pred)))); example=X.iloc[te[idx]].to_dict();example.update(actual_price=float(y.iloc[te[idx]]),predicted_price=float(pred[idx]));(out/'example_prediction.json').write_text(json.dumps(example,indent=2,default=lambda x:x.item()))
def save(name):
    plt.tight_layout();plt.savefig(out/name,dpi=150,bbox_inches='tight');plt.close()
plt.figure(figsize=(8,4.8));plt.bar(metrics.model,metrics.test_mae);plt.ylabel('Test MAE (USD)');plt.title('Held-out model comparison');save('01_model_comparison.png')
plt.figure(figsize=(6,5));plt.scatter(y.iloc[te],pred,alpha=.35,s=12);lo=min(y.iloc[te].min(),pred.min());hi=max(y.iloc[te].max(),pred.max());plt.plot([lo,hi],[lo,hi],'--',label='Perfect prediction');plt.xlabel('Actual rent (USD)');plt.ylabel('Predicted rent (USD)');plt.title(selected+': actual vs predicted');plt.legend();save('02_actual_vs_predicted.png')
plt.figure(figsize=(8,4.8));plt.hist(y.iloc[te]-pred,bins=50);plt.xlabel('Actual minus predicted rent (USD)');plt.ylabel('Listings');plt.title('Held-out residual distribution');save('03_residual_histogram.png')
plt.figure(figsize=(8,5.5));q=importance.sort_values('mae_increase');plt.barh(q.feature,q.mae_increase,xerr=q['std']);plt.xlabel('Increase in test MAE after permutation (USD)');plt.title('Permutation feature importance');save('04_feature_importance.png')
print(metrics.to_string(index=False),json.dumps(summary,indent=2),importance.to_string(index=False),json.dumps(example,default=lambda x:x.item()),sep='\n',flush=True)
