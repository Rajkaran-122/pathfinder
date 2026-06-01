import pandas as pd
import numpy as np

train = pd.read_csv(r'c:\Users\digital metro\Documents\flipkartgrid2.0\dataset\train.csv')
test = pd.read_csv(r'c:\Users\digital metro\Documents\flipkartgrid2.0\dataset\test.csv')

# Critical: train vs test split analysis
print('=== TRAIN-TEST SPLIT ANALYSIS ===')
print('Train days:', sorted(train['day'].unique()))
print('Test days:', sorted(test['day'].unique()))

print('Train day=48 count:', (train['day']==48).sum())
print('Train day=49 count:', (train['day']==49).sum())

# Timestamp analysis
all_ts = sorted(train['timestamp'].unique(), key=lambda x: (int(x.split(':')[0]), int(x.split(':')[1])))
print('\n=== ALL TRAIN TIMESTAMPS ===')
print(all_ts)
print('Total unique timestamps:', train['timestamp'].nunique())

# Test timestamps
test_ts = sorted(test['timestamp'].unique(), key=lambda x: (int(x.split(':')[0]), int(x.split(':')[1])))
print('\nTest timestamps:', test_ts)
print('Test unique timestamps:', test['timestamp'].nunique())

# Overlap analysis
train_geohash = set(train['geohash'].unique())
test_geohash = set(test['geohash'].unique())
print('\nTrain unique geohashes:', len(train_geohash))
print('Test unique geohashes:', len(test_geohash))
print('Common geohashes:', len(train_geohash & test_geohash))
print('Test-only geohashes:', len(test_geohash - train_geohash))

# Demand distribution by features
print('\n=== DEMAND BY ROAD TYPE ===')
print(train.groupby('RoadType')['demand'].agg(['mean','median','std','count']))
print('\n=== DEMAND BY WEATHER ===')
print(train.groupby('Weather')['demand'].agg(['mean','median','std','count']))
print('\n=== DEMAND BY LARGE VEHICLES ===')
print(train.groupby('LargeVehicles')['demand'].agg(['mean','median','std','count']))
print('\n=== DEMAND BY LANDMARKS ===')
print(train.groupby('Landmarks')['demand'].agg(['mean','median','std','count']))
print('\n=== DEMAND BY NUMBER OF LANES ===')
print(train.groupby('NumberofLanes')['demand'].agg(['mean','median','std','count']))

# Geohash prefix analysis
train['geo_prefix'] = train['geohash'].str[:4]
print('\n=== GEOHASH PREFIX ANALYSIS ===')
print(train.groupby('geo_prefix')['demand'].agg(['mean','count']))

# Correlation with numeric features
print('\n=== CORRELATION WITH DEMAND ===')
print(train[['demand','Temperature','NumberofLanes','day']].corr()['demand'])

# Key: test data structure - day 49 timestamps
train49 = train[train['day']==49]
train49_ts = sorted(train49['timestamp'].unique(), key=lambda x: (int(x.split(':')[0]), int(x.split(':')[1])))
print('\n=== TRAIN DAY=49 TIMESTAMPS ===')
print(train49_ts)
print('Train day=49 timestamps count:', train49['timestamp'].nunique())

# Which timestamps are in test but not train_day49?
train49_ts_set = set(train49['timestamp'].unique())
test_ts_set = set(test['timestamp'].unique())
print('Test timestamps NOT in train day=49:', test_ts_set - train49_ts_set)
print('Train day=49 timestamps NOT in test:', train49_ts_set - test_ts_set)

# Geohash decode check (first 4 chars are the same for all)
print('\n=== GEOHASH FIRST 4 CHARS ===')
print(train['geohash'].str[:4].unique())

# Demand skewness
print('\n=== DEMAND SKEWNESS ===')
print('Skewness:', train['demand'].skew())
print('Kurtosis:', train['demand'].kurtosis())

# Check if geohash has consistent road properties
geo_road = train.groupby('geohash').agg({
    'RoadType': 'nunique',
    'NumberofLanes': 'nunique',
    'LargeVehicles': 'nunique',
    'Landmarks': 'nunique'
})
print('\n=== GEOHASH PROPERTY CONSISTENCY ===')
print('Max unique RoadType per geohash:', geo_road['RoadType'].max())
print('Max unique NumberofLanes per geohash:', geo_road['NumberofLanes'].max())
print('Max unique LargeVehicles per geohash:', geo_road['LargeVehicles'].max())
print('Max unique Landmarks per geohash:', geo_road['Landmarks'].max())

# Geohash demand stats for top/bottom
geo_demand = train.groupby('geohash')['demand'].agg(['mean','std','count']).sort_values('mean', ascending=False)
print('\n=== TOP 10 HIGH-DEMAND GEOHASHES ===')
print(geo_demand.head(10))
print('\n=== BOTTOM 10 LOW-DEMAND GEOHASHES ===')
print(geo_demand.tail(10))
