"""Phase 3: reproducible EDA for UCI 10K rental listings.
Run: python 03_eda_10K.py apartments_cleaned_10K.csv apartments_for_rent_classified_10K.csv
Requires pandas, numpy, matplotlib. Outputs CSV summaries and PNG figures.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

clean_path = Path(sys.argv[1]) if len(sys.argv)>1 else Path('apartments_cleaned_10K.csv')
raw_path = Path(sys.argv[2]) if len(sys.argv)>2 else Path('apartments_for_rent_classified_10K.csv')
out = clean_path.parent / 'eda_10K'; out.mkdir(exist_ok=True)
d = pd.read_csv(clean_path)
raw = pd.read_csv(raw_path, sep=';', encoding='cp1252', low_memory=False)
# IQR is diagnostic only; legitimate luxury listings are retained.
audit=[]
for c in ['price','square_feet']:
    q1,q3=d[c].quantile([.25,.75]); iqr=q3-q1; lo=q1-1.5*iqr; hi=q3+1.5*iqr
    audit.append([c,q1,q3,iqr,lo,hi,int((d[c]<lo).sum()),int((d[c]>hi).sum())])
pd.DataFrame(audit,columns=['variable','q1','q3','iqr','lower_bound','upper_bound','low_outliers','high_outliers']).to_csv(out/'iqr_audit.csv',index=False)
# Manually reviewed listing: structured price $52,500 conflicts with $500/month in description.
bad_id=5666447277
review=raw.loc[raw.id.eq(bad_id),['id','price','title','body']].copy()
assert len(review)==1 and review.price.iloc[0]==52500 and '$500.00/ month' in review.body.iloc[0]
review['reason']='Structured rent conflicts with listing description; exclude rather than guess correction.'
review.to_csv(out/'excluded_listing.csv',index=False)
a=d.loc[d.id.ne(bad_id)].copy()
assert len(d)-len(a)==1 and a.id.is_unique and not a.isna().any().any()
a.to_csv(clean_path.parent/'apartments_analysis_10K.csv',index=False)
num=['price','square_feet','bedrooms','bathrooms']; corr=a[num].corr()
a[num].describe().T.to_csv(out/'summary_statistics.csv')
corr.to_csv(out/'correlations.csv')
states=a.groupby('state').price.agg(['size','mean','median']); states.to_csv(out/'state_summary.csv')
beds=a.groupby('bedrooms').price.agg(['size','mean','median']); beds.to_csv(out/'bedroom_summary.csv')
k=a.loc[a.amenities_known.eq(1)]
pool=k.groupby('pool_listed').price.agg(['size','mean','median']); pool.to_csv(out/'pool_summary.csv')
# Exact matching feature/target signatures are a leakage risk, not proof of duplicate properties.
signature=['cityname','state','latitude','longitude','square_feet','bedrooms','bathrooms','price']
pd.DataFrame({'metric':['price_skewness','matching_signature_additional_rows','known_amenities_rows'], 'value':[a.price.skew(),a.duplicated(signature).sum(),len(k)]}).to_csv(out/'diagnostics.csv',index=False)
def save(name):
    plt.tight_layout(); plt.savefig(out/name,dpi=160,bbox_inches='tight'); plt.close()
# Log-spaced bins show the full right tail without clipping.
plt.figure(figsize=(8,4.8)); plt.hist(a.price,bins=np.geomspace(a.price.min(),a.price.max(),36),edgecolor='white'); plt.xscale('log'); plt.axvline(a.price.median(),linestyle='--',color='black',label=f'Median ${a.price.median():,.0f}'); plt.xlabel('Monthly rent (USD, log scale)'); plt.ylabel('Listings'); plt.title('Rental price distribution (n=9,878)'); plt.legend(); save('01_price_histogram.png')
plt.figure(figsize=(8,4.8)); plt.boxplot(a.price,vert=False); plt.xscale('log'); plt.xlabel('Monthly rent (USD, log scale)'); plt.title('Rental price box plot'); save('02_price_boxplot.png')
plt.figure(figsize=(8,5)); plt.scatter(a.square_feet,a.price,s=8,alpha=.23); plt.yscale('log'); plt.xlabel('Area (square feet)'); plt.ylabel('Monthly rent (USD, log scale)'); plt.title(f'Area and rent (Pearson r={a.price.corr(a.square_feet):.3f} on raw values)'); save('03_area_price_scatter.png')
plt.figure(figsize=(6,5)); plt.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); plt.xticks(range(4),num,rotation=30,ha='right'); plt.yticks(range(4),num); plt.colorbar(label='Pearson r');
for i in range(4):
    for j in range(4): plt.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
plt.title('Numerical feature correlations'); save('04_correlation_heatmap.png')
top=states.query('size >= 100').nlargest(10,'median').sort_values('median'); plt.figure(figsize=(8,5)); plt.barh(top.index,top['median']); plt.xlabel('Median monthly rent (USD)'); plt.title('Top 10 state medians (at least 100 listings)'); save('05_state_medians.png')
b=a.loc[a.bedrooms.le(4)]; plt.figure(figsize=(8,5)); plt.boxplot([b.loc[b.bedrooms.eq(i),'price'] for i in range(5)],labels=['Studio','1','2','3','4']); plt.yscale('log'); plt.xlabel('Bedrooms'); plt.ylabel('Monthly rent (USD, log scale)'); plt.title('Rent by bedrooms (0–4; sparse categories omitted from plot)'); save('06_bedroom_boxplot.png')
plt.figure(figsize=(7,4.5)); plt.boxplot([k.loc[k.pool_listed.eq(i),'price'] for i in [0,1]],labels=['Not mentioned','Mentioned']); plt.yscale('log'); plt.ylabel('Monthly rent (USD, log scale)'); plt.title('Pool mentions among listings with known amenities'); save('07_pool_boxplot.png')
print('Analysis shape:',a.shape,'Price skewness:',a.price.skew()); print(a[num].describe().to_string()); print(corr.to_string()); print(pool.to_string())
