"""Phase 4: reproducible statistical tests and regression for the 10K listings.
Run: python 04_statistical_analysis_10K.py
Requires numpy, pandas, scipy, statsmodels, matplotlib.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.oneway import anova_oneway
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shutil

BASE = Path(__file__).resolve().parent
OUT = BASE / 'statistics_10K'
OUT.mkdir(exist_ok=True)
d = pd.read_csv(BASE / 'apartments_analysis_10K.csv')
assert len(d) == 9878 and d.id.is_unique and not d.isna().any().any()
# Tests use a nominal alpha of .05; associations are not causal.
pear = stats.pearsonr(d.square_feet,d.price)
spear = stats.spearmanr(d.square_feet,d.price)
# Use states with at least 30 observations for the group tests; unequal variances allowed.
state_counts = d.state.value_counts()
states = sorted(state_counts[state_counts >= 30].index)
state_data = d[d.state.isin(states)]
groups = [state_data.loc[state_data.state == s, 'price'].to_numpy() for s in states]
welch = anova_oneway(groups, use_var='unequal')
kw = stats.kruskal(*groups)
# Restrict to listings reporting some amenities; absence of mention is not proof of absence.
known = d[d.amenities_known == 1]
a = known.loc[known.pool_listed == 1,'price']; b = known.loc[known.pool_listed == 0,'price']
t = stats.ttest_ind(a,b,equal_var=False)
ci = t.confidence_interval()
mw = stats.mannwhitneyu(a,b,alternative='two-sided')
rows = [
 {'test':'Pearson correlation (area/price)','n':len(d),'statistic':pear.statistic,'p_value':pear.pvalue,'ci_low':pear.confidence_interval().low,'ci_high':pear.confidence_interval().high},
 {'test':'Spearman correlation (sensitivity)','n':len(d),'statistic':spear.statistic,'p_value':spear.pvalue},
 {'test':'Welch ANOVA (state)','n':len(state_data),'statistic':welch.statistic,'p_value':welch.pvalue,'df_num':welch.df_num,'df_denom':welch.df_denom},
 {'test':'Kruskal-Wallis (sensitivity)','n':len(state_data),'statistic':kw.statistic,'p_value':kw.pvalue,'df_num':len(states)-1},
 {'test':'Welch t-test (pool mention)','n':len(known),'statistic':t.statistic,'p_value':t.pvalue,'df_denom':t.df,'mean_difference':a.mean()-b.mean(),'ci_low':ci.low,'ci_high':ci.high},
 {'test':'Mann-Whitney U (sensitivity)','n':len(known),'statistic':mw.statistic,'p_value':mw.pvalue},
]
pd.DataFrame(rows).to_csv(OUT/'hypothesis_tests.csv',index=False)
state_data.groupby('state').price.agg(['size','mean','median','std']).to_csv(OUT/'state_test_groups.csv')
known.groupby('pool_listed').price.agg(['size','mean','median','std']).to_csv(OUT/'pool_test_groups.csv')
# Pool rare state categories (<30) to avoid unstable estimates; keep all observations in regression.
d['state_group'] = d.state.where(d.state.isin(states),'Other')
d['log_price'] = np.log(d.price)
d['log_area'] = np.log(d.square_feet)
d['city_state'] = d.state + '|' + d.cityname.str.casefold()
features = ['log_area','bedrooms','bathrooms','amenities_known','pool_listed','gym_listed','parking_listed','washer_dryer_listed']
formula = 'log_price ~ ' + ' + '.join(features) + ' + C(state_group, Treatment(reference="TX"))'
# Multiple linear regression with log-transformed price and area. Cluster SE by city/state.
ols = smf.ols(formula,d).fit()
model = ols.get_robustcov_results(cov_type='cluster',groups=d.city_state)
hc3 = ols.get_robustcov_results(cov_type='HC3')
ci = model.conf_int()
coef = pd.DataFrame({'term':ols.model.exog_names,'coefficient':model.params,'cluster_se':model.bse,'p_value':model.pvalues,'ci_low':ci[:,0],'ci_high':ci[:,1],'hc3_p_value':hc3.pvalues})
coef['percent_change_one_unit'] = 100*np.expm1(coef.coefficient)
coef.to_csv(OUT/'regression_coefficients.csv',index=False)
(OUT/'regression_summary.txt').write_text(model.summary().as_text()+'\n\nFormula: '+formula+'\n',encoding='utf-8')
# VIF for all included regressors, using inverse correlation matrix (equivalent to auxiliary regressions with intercept).
X=ols.model.exog[:,1:]
vif=np.diag(np.linalg.inv(np.corrcoef(X,rowvar=False)))
pd.DataFrame({'term':ols.model.exog_names[1:],'VIF':vif}).to_csv(OUT/'vif.csv',index=False)
# Compare raw price vs log price for the same model specification; R^2 on different target scales is not directly comparable.
raw=smf.ols(formula.replace('log_price ~','price ~').replace('log_area','square_feet'),d).fit()
bp=het_breuschpagan(ols.resid,ols.model.exog)
raw_bp=het_breuschpagan(raw.resid,raw.model.exog)
diag={'n':len(d),'state_test_n':len(state_data),'state_groups_tested':len(states),'state_categories_regression':d.state_group.nunique(),'city_state_clusters':d.city_state.nunique(),'r_squared_log':ols.rsquared,'adj_r_squared_log':ols.rsquared_adj,'r_squared_raw':raw.rsquared,'raw_residual_skew':stats.skew(raw.resid),'log_residual_skew':stats.skew(ols.resid),'raw_bp_p':raw_bp[1],'log_bp_p':bp[1],'area_10pct_rent_change':100*np.expm1(coef.loc[coef.term=='log_area','coefficient'].iloc[0]*np.log(1.1))}
pd.Series(diag,name='value').to_csv(OUT/'regression_diagnostics.csv')
# Diagnostic figures
fig,ax=plt.subplots(figsize=(7,4.5));ax.scatter(ols.fittedvalues,ols.resid,s=6,alpha=.18);ax.axhline(0,linestyle='--');ax.set(xlabel='Fitted log monthly rent',ylabel='Residual (log rent)',title='Residuals vs fitted values');fig.tight_layout();fig.savefig(OUT/'residuals_vs_fitted.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(6,5));stats.probplot(ols.resid,dist='norm',plot=ax);ax.set_title('Normal Q–Q plot of log-rent residuals');fig.tight_layout();fig.savefig(OUT/'residual_qq.png',dpi=160);plt.close(fig)
plot=coef.set_index('term').loc[features].iloc[::-1]
fig,ax=plt.subplots(figsize=(8,5));ax.errorbar(plot.coefficient,range(len(plot)),xerr=[plot.coefficient-plot.ci_low,plot.ci_high-plot.coefficient],fmt='o',capsize=3);ax.axvline(0,linestyle='--');ax.set_yticks(range(len(plot)),plot.index);ax.set(xlabel='Log-rent coefficient (95% city-clustered CI)',title='Adjusted associations with apartment rent');fig.tight_layout();fig.savefig(OUT/'regression_coefficients.png',dpi=160);plt.close(fig)
shutil.make_archive(str(BASE/'statistics_10K_results'),'zip',OUT)
print(pd.DataFrame(rows).to_string(index=False));print(pd.Series(diag));print(coef[coef.term.isin(features)].to_string(index=False));print(pd.DataFrame({'term':ols.model.exog_names[1:],'VIF':vif}).sort_values('VIF',ascending=False).head(12).to_string(index=False))
