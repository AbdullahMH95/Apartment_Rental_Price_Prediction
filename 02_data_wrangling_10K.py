import sys
from pathlib import Path
import pandas as pd

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('apartments_for_rent_classified_10K.csv')
raw = pd.read_csv(path, sep=';', encoding='cp1252', low_memory=False)
audit = [('Original dataset', len(raw))]
print('Raw shape:', raw.shape)
print('Missing values:\n', raw.isna().sum().to_string())
df = raw.drop_duplicates().copy()
audit.append(('Remove exact duplicates', len(df)))
assert df.id.is_unique, 'Conflicting listing IDs require review'
df = df.loc[df.category.eq('housing/rent/apartment')].copy()
audit.append(('Keep apartment listings', len(df)))
df = df.loc[df.price_type.eq('Monthly') & df.currency.eq('USD')].copy()
audit.append(('Keep monthly USD listings', len(df)))
required = ['price','square_feet','bedrooms','bathrooms','cityname','state','latitude','longitude']
df = df.dropna(subset=required).copy()
audit.append(('Drop missing essential values', len(df)))
valid = (df.price.gt(0) & df.square_feet.gt(0) & df.bedrooms.ge(0) & df.bedrooms.mod(1).eq(0)
         & df.bathrooms.gt(0) & df.latitude.between(-90,90) & df.longitude.between(-180,180))
df = df.loc[valid].copy()
audit.append(('Validate numeric values', len(df)))

df['listing_date'] = pd.to_datetime(df.time, unit='s', utc=True).dt.strftime('%Y-%m-%d')
df['bedrooms'] = df.bedrooms.astype('int64')
df['cityname'] = df.cityname.str.strip()
df['state'] = df.state.str.strip().str.upper()
df['pets_allowed'] = df.pets_allowed.fillna('Unknown')
df['amenities_known'] = df.amenities.notna().astype('int8')

long = df[['id','amenities']].dropna().copy()
long['amenity'] = long.amenities.str.split(',')
long = long[['id','amenity']].explode('amenity')
long['amenity'] = long.amenity.str.strip()
flags = pd.DataFrame({'id': df.id.to_numpy()})
for amenity, column in {'Pool':'pool_listed','Gym':'gym_listed','Parking':'parking_listed','Washer Dryer':'washer_dryer_listed'}.items():
    flags[column] = flags.id.isin(long.loc[long.amenity.eq(amenity),'id']).astype('int8')
df = df.merge(flags,on='id',how='left',validate='one_to_one')

cols = ['id','price','square_feet','bedrooms','bathrooms','cityname','state','latitude','longitude',
        'listing_date','source','has_photo','pets_allowed','amenities_known','pool_listed','gym_listed',
        'parking_listed','washer_dryer_listed']
clean = df[cols].copy()
assert clean.id.is_unique and not clean.isna().any().any()
assert not clean.duplicated().any()

clean.to_csv(path.parent / 'apartments_cleaned_10K.csv', index=False)
audit_df = pd.DataFrame(audit,columns=['step','records'])
audit_df['removed'] = -audit_df.records.diff().fillna(0).astype(int)
audit_df.to_csv(path.parent / 'wrangling_audit_10K.csv',index=False)
print(audit_df.to_string(index=False))
print('Clean shape:',clean.shape)
print('Clean missing:',clean.isna().sum().sum(),'Duplicate IDs:',clean.id.duplicated().sum())
print('Amenity mentions:\n', clean[['pool_listed','gym_listed','parking_listed','washer_dryer_listed']].sum().to_string())
print('Missing amenity lists:',clean.amenities_known.eq(0).sum())
print('Unknown pet policy:',clean.pets_allowed.eq('Unknown').sum())
print('State count:',clean.state.nunique(),'City-state count:',clean[['cityname','state']].drop_duplicates().shape[0])
print('Date range:',clean.listing_date.min(),clean.listing_date.max())
print('Clean summary:\n',clean[['price','square_feet','bedrooms','bathrooms']].describe().to_string())
