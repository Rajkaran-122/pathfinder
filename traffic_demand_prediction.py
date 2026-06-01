#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════╗
║         TRAFFIC DEMAND PREDICTION — CHAMPIONSHIP SOLUTION          ║
║                    Flipkart Grid 2.0 Challenge                     ║
║                                                                    ║
║  Architecture: CatBoost + LightGBM + XGBoost + ExtraTrees          ║
║                → Stacking Ensemble with Ridge Meta-Learner         ║
║  Target: Maximize R² Score                                         ║
╚══════════════════════════════════════════════════════════════════════╝

Author: Traffic Demand Prediction Team
Date: June 2026

Key Insights Applied:
1. Day 48 = full day (96 timestamps), Day 49 = partial (train: 0:00-2:00, test: 2:15-13:45)
2. Geohash target statistics are the strongest predictor
3. RoadType is the strongest categorical feature (Highway = 10.7x Residential demand)
4. Demand is heavily right-skewed (skewness=3.73) → log1p transform
5. 10 test geohashes are unseen → spatial fallback strategy
"""

# ============================================================================
# SECTION 1: IMPORTS & CONFIGURATION
# ============================================================================

import pandas as pd
import numpy as np
import warnings
import os
import time
import json
from datetime import datetime

# ML Libraries
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans

# Gradient Boosting
from catboost import CatBoostRegressor, Pool
import lightgbm as lgb
import xgboost as xgb

# Hyperparameter Optimization
import optuna
from optuna.samplers import TPESampler

# Explainability
import shap

# Geohash Processing
import geohash2 as pgh

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Configuration
RANDOM_SEED = 42
N_FOLDS = 5
OPTUNA_TRIALS = 200
N_GEO_CLUSTERS = 15
USE_LOG_TRANSFORM = True
DATASET_DIR = r'.\dataset'
OUTPUT_DIR = r'.'

np.random.seed(RANDOM_SEED)

print("=" * 70)
print("  TRAFFIC DEMAND PREDICTION — CHAMPIONSHIP SOLUTION")
print("=" * 70)
print(f"  Random Seed: {RANDOM_SEED}")
print(f"  CV Folds: {N_FOLDS}")
print(f"  Optuna Trials: {OPTUNA_TRIALS}")
print(f"  Log Transform: {USE_LOG_TRANSFORM}")
print(f"  Geo Clusters: {N_GEO_CLUSTERS}")
print("=" * 70)

# ============================================================================
# SECTION 2: DATA LOADING & INITIAL EXPLORATION
# ============================================================================

print("\n📂 SECTION 2: Loading Data...")

train = pd.read_csv(os.path.join(DATASET_DIR, 'train.csv'))
test = pd.read_csv(os.path.join(DATASET_DIR, 'test.csv'))
sample_sub = pd.read_csv(os.path.join(DATASET_DIR, 'sample_submission.csv'))

print(f"  Train shape: {train.shape}")
print(f"  Test shape:  {test.shape}")
print(f"  Sample submission shape: {sample_sub.shape}")
print(f"  Sample submission columns: {list(sample_sub.columns)}")

# ============================================================================
# SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("\n📊 SECTION 3: Exploratory Data Analysis...")

# 3.1 Basic Statistics
print("\n  --- Target Variable: demand ---")
print(f"  Mean:     {train['demand'].mean():.6f}")
print(f"  Median:   {train['demand'].median():.6f}")
print(f"  Std:      {train['demand'].std():.6f}")
print(f"  Min:      {train['demand'].min():.8f}")
print(f"  Max:      {train['demand'].max():.6f}")
print(f"  Skewness: {train['demand'].skew():.4f}")
print(f"  Kurtosis: {train['demand'].kurtosis():.4f}")

# 3.2 Missing Values
print("\n  --- Missing Values ---")
for col in train.columns:
    n_miss = train[col].isnull().sum()
    if n_miss > 0:
        print(f"  {col}: {n_miss} ({n_miss/len(train)*100:.2f}%)")

# 3.3 Train-Test Temporal Split Analysis
print("\n  --- Temporal Split Analysis ---")
print(f"  Train Day 48: {(train['day']==48).sum()} rows (full day)")
print(f"  Train Day 49: {(train['day']==49).sum()} rows (partial)")
print(f"  Test Day 49:  {len(test)} rows")

train_ts = sorted(train[train['day']==49]['timestamp'].unique(), 
                   key=lambda x: (int(x.split(':')[0]), int(x.split(':')[1])))
test_ts = sorted(test['timestamp'].unique(),
                  key=lambda x: (int(x.split(':')[0]), int(x.split(':')[1])))
print(f"  Train Day 49 timestamps: {train_ts[0]} to {train_ts[-1]} ({len(train_ts)} slots)")
print(f"  Test timestamps:         {test_ts[0]} to {test_ts[-1]} ({len(test_ts)} slots)")

# 3.4 Geohash Overlap
train_geo = set(train['geohash'].unique())
test_geo = set(test['geohash'].unique())
unseen_geo = test_geo - train_geo
print(f"\n  --- Geohash Analysis ---")
print(f"  Train unique: {len(train_geo)}")
print(f"  Test unique:  {len(test_geo)}")
print(f"  Common:       {len(train_geo & test_geo)}")
print(f"  Unseen in test: {len(unseen_geo)} → {unseen_geo}")

# 3.5 Feature-Demand Relationships
print("\n  --- Demand by RoadType (STRONGEST SIGNAL) ---")
for rt, grp in train.groupby('RoadType')['demand']:
    print(f"  {rt:15s}: mean={grp.mean():.4f}, median={grp.median():.4f}, count={len(grp)}")

print("\n  --- Demand by NumberofLanes ---")
for nl, grp in train.groupby('NumberofLanes')['demand']:
    print(f"  Lanes={nl}: mean={grp.mean():.4f}, count={len(grp)}")

# 3.6 EDA Visualizations
print("\n  Generating EDA visualizations...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Traffic Demand — Exploratory Data Analysis', fontsize=16, fontweight='bold')

# Plot 1: Demand distribution
axes[0,0].hist(train['demand'], bins=80, color='#e94560', edgecolor='black', alpha=0.8)
axes[0,0].set_title('Demand Distribution (Heavy Right Skew)')
axes[0,0].set_xlabel('Demand')
axes[0,0].axvline(train['demand'].mean(), color='blue', linestyle='--', label=f"Mean: {train['demand'].mean():.3f}")
axes[0,0].legend()

# Plot 2: Log demand distribution
axes[0,1].hist(np.log1p(train['demand']), bins=80, color='#533483', edgecolor='black', alpha=0.8)
axes[0,1].set_title('Log1p(Demand) Distribution')
axes[0,1].set_xlabel('Log1p(Demand)')

# Plot 3: Demand by RoadType
rt_means = train.groupby('RoadType')['demand'].mean().sort_values(ascending=False)
axes[0,2].barh(rt_means.index, rt_means.values, color=['#e94560', '#0f3460', '#533483'])
axes[0,2].set_title('Mean Demand by Road Type')
axes[0,2].set_xlabel('Mean Demand')

# Plot 4: Demand by NumberofLanes
nl_means = train.groupby('NumberofLanes')['demand'].mean()
axes[1,0].bar(nl_means.index.astype(str), nl_means.values, color='#16213e', edgecolor='black')
axes[1,0].set_title('Mean Demand by Number of Lanes')
axes[1,0].set_xlabel('Lanes')

# Plot 5: Demand by Weather
w_means = train.groupby('Weather')['demand'].mean().sort_values(ascending=False)
axes[1,1].barh(w_means.index, w_means.values, color=['#f0a500', '#e94560', '#0f3460', '#533483'])
axes[1,1].set_title('Mean Demand by Weather')

# Plot 6: Demand by Hour (from timestamp)
train_tmp = train.copy()
train_tmp['hour'] = train_tmp['timestamp'].apply(lambda x: int(x.split(':')[0]))
hourly = train_tmp.groupby('hour')['demand'].mean()
axes[1,2].plot(hourly.index, hourly.values, color='#e94560', linewidth=2, marker='o', markersize=4)
axes[1,2].set_title('Mean Demand by Hour of Day')
axes[1,2].set_xlabel('Hour')
axes[1,2].fill_between(hourly.index, hourly.values, alpha=0.2, color='#e94560')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'eda_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: eda_analysis.png")

# ============================================================================
# SECTION 4: DATA PREPROCESSING & MISSING VALUE HANDLING
# ============================================================================

print("\n🔧 SECTION 4: Data Preprocessing...")

# Combine train and test for consistent feature engineering
train['is_train'] = 1
test['is_train'] = 0
test['demand'] = np.nan

combined = pd.concat([train, test], axis=0, ignore_index=True)
print(f"  Combined shape: {combined.shape}")

# 4.1 Missing Value Strategy
print("\n  --- Missing Value Imputation ---")

# Temperature: median imputation by geohash (location-specific climate)
geo_temp_median = combined.groupby('geohash')['Temperature'].transform('median')
global_temp_median = combined['Temperature'].median()
combined['Temperature'] = combined['Temperature'].fillna(geo_temp_median).fillna(global_temp_median)
print(f"  Temperature: filled with geohash median → global median fallback")

# RoadType: create 'Unknown' category (CatBoost handles natively, but LightGBM/XGBoost need encoding)
combined['RoadType'] = combined['RoadType'].fillna('Unknown')
print(f"  RoadType: filled with 'Unknown' category")

# Weather: mode imputation by timestamp (weather is time-dependent)
weather_mode = combined.groupby('timestamp')['Weather'].transform(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown')
combined['Weather'] = combined['Weather'].fillna(weather_mode).fillna('Unknown')
print(f"  Weather: filled with timestamp mode → 'Unknown' fallback")

print(f"\n  Remaining missing values: {combined.isnull().sum().sum() - combined['demand'].isnull().sum()}")

# ============================================================================
# SECTION 5: ADVANCED FEATURE ENGINEERING (40+ Features)
# ============================================================================

print("\n⚙️ SECTION 5: Advanced Feature Engineering...")

# ─────────────────────────────────────────────
# 5.1 TEMPORAL FEATURES
# ─────────────────────────────────────────────
print("\n  [5.1] Temporal Features...")

combined['hour'] = combined['timestamp'].apply(lambda x: int(x.split(':')[0]))
combined['minute'] = combined['timestamp'].apply(lambda x: int(x.split(':')[1]))
combined['time_slot'] = combined['hour'] * 4 + combined['minute'] // 15  # 0-95
combined['minutes_from_midnight'] = combined['hour'] * 60 + combined['minute']

# Cyclical Encoding (preserves temporal continuity)
combined['hour_sin'] = np.sin(2 * np.pi * combined['hour'] / 24)
combined['hour_cos'] = np.cos(2 * np.pi * combined['hour'] / 24)
combined['slot_sin'] = np.sin(2 * np.pi * combined['time_slot'] / 96)
combined['slot_cos'] = np.cos(2 * np.pi * combined['time_slot'] / 96)

# Time-of-Day Period (domain knowledge: rush hours, night, etc.)
def get_time_period(hour):
    if hour < 5: return 0      # Late Night
    elif hour < 8: return 1    # Early Morning
    elif hour < 10: return 2   # Morning Rush
    elif hour < 12: return 3   # Mid Morning
    elif hour < 14: return 4   # Lunch Peak
    elif hour < 17: return 5   # Afternoon
    elif hour < 20: return 6   # Evening Rush
    elif hour < 22: return 7   # Evening
    else: return 8             # Night

combined['time_period'] = combined['hour'].apply(get_time_period)

# Is rush hour flag
combined['is_rush_hour'] = combined['hour'].apply(lambda h: 1 if h in [7,8,9,17,18,19] else 0)

# Is daytime flag
combined['is_daytime'] = combined['hour'].apply(lambda h: 1 if 6 <= h <= 20 else 0)

print(f"    Created: hour, minute, time_slot, minutes_from_midnight")
print(f"    Created: hour_sin, hour_cos, slot_sin, slot_cos")
print(f"    Created: time_period, is_rush_hour, is_daytime")

# ─────────────────────────────────────────────
# 5.2 SPATIAL FEATURES (GEOHASH DECODING)
# ─────────────────────────────────────────────
print("\n  [5.2] Spatial Features (Geohash Decoding)...")

# Decode geohash to latitude/longitude
geo_coords = {}
for gh in combined['geohash'].unique():
    try:
        lat, lon = pgh.decode(gh)
        geo_coords[gh] = (float(lat), float(lon))
    except:
        geo_coords[gh] = (0.0, 0.0)

combined['latitude'] = combined['geohash'].map(lambda x: geo_coords[x][0])
combined['longitude'] = combined['geohash'].map(lambda x: geo_coords[x][1])

# Geohash prefix features (spatial hierarchy)
combined['geo_prefix_4'] = combined['geohash'].str[:4]  # 6 unique regions
combined['geo_prefix_5'] = combined['geohash'].str[:5]  # ~100 sub-regions
combined['geo_last_char'] = combined['geohash'].str[-1]  # Fine-grained grid

# KMeans Spatial Clustering
print("    Running KMeans clustering on geohash coordinates...")
geo_unique = combined[['geohash', 'latitude', 'longitude']].drop_duplicates('geohash')
kmeans = KMeans(n_clusters=N_GEO_CLUSTERS, random_state=RANDOM_SEED, n_init=10)
geo_unique['geo_cluster'] = kmeans.fit_predict(geo_unique[['latitude', 'longitude']])

# Map cluster back
geo_cluster_map = dict(zip(geo_unique['geohash'], geo_unique['geo_cluster']))
combined['geo_cluster'] = combined['geohash'].map(geo_cluster_map)

# Distance to cluster center
cluster_centers = kmeans.cluster_centers_
combined['dist_to_cluster_center'] = combined.apply(
    lambda row: np.sqrt(
        (row['latitude'] - cluster_centers[int(row['geo_cluster'])][0])**2 + 
        (row['longitude'] - cluster_centers[int(row['geo_cluster'])][1])**2
    ), axis=1
)

# Geohash density (how many observations per geohash = traffic density proxy)
geo_density = combined.groupby('geohash').size().reset_index(name='geo_density')
combined = combined.merge(geo_density, on='geohash', how='left')

print(f"    Created: latitude, longitude, geo_prefix_4, geo_prefix_5, geo_last_char")
print(f"    Created: geo_cluster ({N_GEO_CLUSTERS} clusters), dist_to_cluster_center")
print(f"    Created: geo_density")

# ─────────────────────────────────────────────
# 5.3 GEOHASH TARGET STATISTICS (FROM TRAIN ONLY!)
# ─────────────────────────────────────────────
print("\n  [5.3] Geohash Target Statistics (MOST IMPORTANT)...")

train_data = combined[combined['is_train'] == 1].copy()

# Per-geohash demand statistics
geo_stats = train_data.groupby('geohash')['demand'].agg([
    'mean', 'median', 'std', 'min', 'max',
    lambda x: x.quantile(0.25),  # Q25
    lambda x: x.quantile(0.75),  # Q75
]).reset_index()
geo_stats.columns = ['geohash', 'geo_demand_mean', 'geo_demand_median', 
                      'geo_demand_std', 'geo_demand_min', 'geo_demand_max',
                      'geo_demand_q25', 'geo_demand_q75']
geo_stats['geo_demand_std'] = geo_stats['geo_demand_std'].fillna(0)
geo_stats['geo_demand_iqr'] = geo_stats['geo_demand_q75'] - geo_stats['geo_demand_q25']
geo_stats['geo_demand_cv'] = geo_stats['geo_demand_std'] / (geo_stats['geo_demand_mean'] + 1e-8)

combined = combined.merge(geo_stats, on='geohash', how='left')

# Fill unseen geohashes with global stats
global_demand_mean = train_data['demand'].mean()
global_demand_median = train_data['demand'].median()
global_demand_std = train_data['demand'].std()
for col in geo_stats.columns[1:]:
    if 'mean' in col:
        combined[col] = combined[col].fillna(global_demand_mean)
    elif 'median' in col:
        combined[col] = combined[col].fillna(global_demand_median)
    elif 'std' in col:
        combined[col] = combined[col].fillna(global_demand_std)
    else:
        combined[col] = combined[col].fillna(0)

print(f"    Created: geo_demand_mean, median, std, min, max, q25, q75, iqr, cv")

# ─────────────────────────────────────────────
# 5.4 DAY 48 SAME-SLOT DEMAND LAG (CRITICAL!)
# ─────────────────────────────────────────────
print("\n  [5.4] Day 48 Same-Slot Demand Lag (CRITICAL FEATURE)...")

day48 = train_data[train_data['day'] == 48].copy()

# For each geohash, get the demand at each time_slot on Day 48
day48_demand = day48.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
day48_demand.columns = ['geohash', 'time_slot', 'day48_same_slot_demand']

combined = combined.merge(day48_demand, on=['geohash', 'time_slot'], how='left')

# Fill missing with geohash mean demand
combined['day48_same_slot_demand'] = combined['day48_same_slot_demand'].fillna(
    combined['geo_demand_mean']
)

# Day 48 nearby slot demands (±1 slot, ±2 slots)
for offset in [1, 2, 4]:  # 15 min, 30 min, 1 hour
    day48_nearby_plus = day48.copy()
    day48_nearby_plus['time_slot'] = day48_nearby_plus['time_slot'] + offset
    day48_nearby_plus = day48_nearby_plus.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
    day48_nearby_plus.columns = ['geohash', 'time_slot', f'day48_slot_plus{offset}_demand']
    combined = combined.merge(day48_nearby_plus, on=['geohash', 'time_slot'], how='left')
    combined[f'day48_slot_plus{offset}_demand'] = combined[f'day48_slot_plus{offset}_demand'].fillna(
        combined['geo_demand_mean']
    )
    
    day48_nearby_minus = day48.copy()
    day48_nearby_minus['time_slot'] = day48_nearby_minus['time_slot'] - offset
    day48_nearby_minus = day48_nearby_minus.groupby(['geohash', 'time_slot'])['demand'].mean().reset_index()
    day48_nearby_minus.columns = ['geohash', 'time_slot', f'day48_slot_minus{offset}_demand']
    combined = combined.merge(day48_nearby_minus, on=['geohash', 'time_slot'], how='left')
    combined[f'day48_slot_minus{offset}_demand'] = combined[f'day48_slot_minus{offset}_demand'].fillna(
        combined['geo_demand_mean']
    )

# Day 48 hourly demand average per geohash
day48_hourly = day48.groupby(['geohash', 'hour'])['demand'].mean().reset_index()
day48_hourly.columns = ['geohash', 'hour', 'day48_hourly_demand']
combined = combined.merge(day48_hourly, on=['geohash', 'hour'], how='left')
combined['day48_hourly_demand'] = combined['day48_hourly_demand'].fillna(combined['geo_demand_mean'])

print(f"    Created: day48_same_slot_demand (MOST POWERFUL)")
print(f"    Created: day48 nearby slot demands (±15min, ±30min, ±1hr)")
print(f"    Created: day48_hourly_demand")

# ─────────────────────────────────────────────
# 5.5 GEOHASH × TIMESTAMP INTERACTION STATS
# ─────────────────────────────────────────────
print("\n  [5.5] Geohash × Timestamp Interaction Statistics...")

# Mean demand per geohash × hour
geo_hour_stats = train_data.groupby(['geohash', 'hour'])['demand'].agg(['mean', 'std']).reset_index()
geo_hour_stats.columns = ['geohash', 'hour', 'geo_hour_demand_mean', 'geo_hour_demand_std']
geo_hour_stats['geo_hour_demand_std'] = geo_hour_stats['geo_hour_demand_std'].fillna(0)
combined = combined.merge(geo_hour_stats, on=['geohash', 'hour'], how='left')
combined['geo_hour_demand_mean'] = combined['geo_hour_demand_mean'].fillna(combined['geo_demand_mean'])
combined['geo_hour_demand_std'] = combined['geo_hour_demand_std'].fillna(0)

# Mean demand per geohash × time_period
geo_period_stats = train_data.groupby(['geohash', 'time_period'])['demand'].mean().reset_index()
geo_period_stats.columns = ['geohash', 'time_period', 'geo_period_demand_mean']
combined = combined.merge(geo_period_stats, on=['geohash', 'time_period'], how='left')
combined['geo_period_demand_mean'] = combined['geo_period_demand_mean'].fillna(combined['geo_demand_mean'])

# Mean demand per geo_cluster × hour
cluster_hour_stats = train_data.groupby(['geo_cluster', 'hour'])['demand'].mean().reset_index()
cluster_hour_stats.columns = ['geo_cluster', 'hour', 'cluster_hour_demand_mean']
combined = combined.merge(cluster_hour_stats, on=['geo_cluster', 'hour'], how='left')
combined['cluster_hour_demand_mean'] = combined['cluster_hour_demand_mean'].fillna(global_demand_mean)

print(f"    Created: geo_hour_demand_mean, geo_hour_demand_std")
print(f"    Created: geo_period_demand_mean, cluster_hour_demand_mean")

# ─────────────────────────────────────────────
# 5.6 AGGREGATION FEATURES
# ─────────────────────────────────────────────
print("\n  [5.6] Aggregation Features...")

# Mean demand by timestamp (time-slot level)
ts_demand = train_data.groupby('time_slot')['demand'].agg(['mean', 'std']).reset_index()
ts_demand.columns = ['time_slot', 'slot_demand_mean', 'slot_demand_std']
combined = combined.merge(ts_demand, on='time_slot', how='left')
combined['slot_demand_mean'] = combined['slot_demand_mean'].fillna(global_demand_mean)
combined['slot_demand_std'] = combined['slot_demand_std'].fillna(0)

# Mean demand by hour
hour_demand = train_data.groupby('hour')['demand'].mean().reset_index()
hour_demand.columns = ['hour', 'hour_demand_mean']
combined = combined.merge(hour_demand, on='hour', how='left')
combined['hour_demand_mean'] = combined['hour_demand_mean'].fillna(global_demand_mean)

# Mean demand by RoadType
rt_demand = train_data.groupby('RoadType')['demand'].mean().reset_index()
rt_demand.columns = ['RoadType', 'roadtype_demand_mean']
combined = combined.merge(rt_demand, on='RoadType', how='left')
combined['roadtype_demand_mean'] = combined['roadtype_demand_mean'].fillna(global_demand_mean)

# Mean demand by Weather
w_demand = train_data.groupby('Weather')['demand'].mean().reset_index()
w_demand.columns = ['Weather', 'weather_demand_mean']
combined = combined.merge(w_demand, on='Weather', how='left')
combined['weather_demand_mean'] = combined['weather_demand_mean'].fillna(global_demand_mean)

# Mean demand by NumberofLanes
nl_demand = train_data.groupby('NumberofLanes')['demand'].mean().reset_index()
nl_demand.columns = ['NumberofLanes', 'lanes_demand_mean']
combined = combined.merge(nl_demand, on='NumberofLanes', how='left')
combined['lanes_demand_mean'] = combined['lanes_demand_mean'].fillna(global_demand_mean)

# Mean demand by geo_prefix_4
gp4_demand = train_data.groupby(combined[combined['is_train']==1]['geo_prefix_4'])['demand'].mean().reset_index()
gp4_demand.columns = ['geo_prefix_4', 'geoprefix4_demand_mean']
combined = combined.merge(gp4_demand, on='geo_prefix_4', how='left')
combined['geoprefix4_demand_mean'] = combined['geoprefix4_demand_mean'].fillna(global_demand_mean)

# Mean demand by geo_cluster
gc_demand = train_data.groupby(combined[combined['is_train']==1]['geo_cluster'])['demand'].mean().reset_index()
gc_demand.columns = ['geo_cluster', 'geocluster_demand_mean']
combined = combined.merge(gc_demand, on='geo_cluster', how='left')
combined['geocluster_demand_mean'] = combined['geocluster_demand_mean'].fillna(global_demand_mean)

print(f"    Created: slot_demand_mean/std, hour_demand_mean")
print(f"    Created: roadtype_demand_mean, weather_demand_mean, lanes_demand_mean")
print(f"    Created: geoprefix4_demand_mean, geocluster_demand_mean")

# ─────────────────────────────────────────────
# 5.7 ROAD NETWORK FEATURES
# ─────────────────────────────────────────────
print("\n  [5.7] Road Network Features...")

combined['is_highway'] = (combined['RoadType'] == 'Highway').astype(int)
combined['is_street'] = (combined['RoadType'] == 'Street').astype(int)
combined['is_major_road'] = (combined['NumberofLanes'] >= 4).astype(int)
combined['road_capacity_score'] = combined['NumberofLanes'] * (1 + 0.5 * combined['is_highway'])
combined['large_vehicles_allowed'] = (combined['LargeVehicles'] == 'Allowed').astype(int)
combined['has_landmarks'] = (combined['Landmarks'] == 'Yes').astype(int)

# Interaction features
combined['lanes_x_highway'] = combined['NumberofLanes'] * combined['is_highway']
combined['lanes_x_landmarks'] = combined['NumberofLanes'] * combined['has_landmarks']
combined['highway_x_landmarks'] = combined['is_highway'] * combined['has_landmarks']
combined['large_x_highway'] = combined['large_vehicles_allowed'] * combined['is_highway']
combined['large_x_lanes'] = combined['large_vehicles_allowed'] * combined['NumberofLanes']

print(f"    Created: is_highway, is_street, is_major_road, road_capacity_score")
print(f"    Created: large_vehicles_allowed, has_landmarks")
print(f"    Created: 5 interaction features")

# ─────────────────────────────────────────────
# 5.8 WEATHER FEATURES
# ─────────────────────────────────────────────
print("\n  [5.8] Weather Features...")

# Temperature features
combined['temp_squared'] = combined['Temperature'] ** 2
combined['temp_abs'] = combined['Temperature'].abs()
combined['is_extreme_cold'] = (combined['Temperature'] < 0).astype(int)
combined['is_extreme_hot'] = (combined['Temperature'] > 35).astype(int)
combined['is_extreme_temp'] = (combined['is_extreme_cold'] | combined['is_extreme_hot']).astype(int)

# Temperature bins (5 quantile bins)
combined['temp_bin'] = pd.qcut(combined['Temperature'], q=5, labels=False, duplicates='drop')

# Weather encoding (ordinal: impact on traffic)
weather_impact = {'Sunny': 0, 'Foggy': 1, 'Rainy': 2, 'Snowy': 3, 'Unknown': 1}
combined['weather_severity'] = combined['Weather'].map(weather_impact)

# Weather × Temperature interaction
combined['temp_x_weather_severity'] = combined['Temperature'] * combined['weather_severity']

# Weather × RoadType interaction
combined['bad_weather_highway'] = ((combined['Weather'].isin(['Rainy', 'Snowy'])) & 
                                    (combined['RoadType'] == 'Highway')).astype(int)

print(f"    Created: temp_squared, temp_abs, is_extreme_cold/hot/temp")
print(f"    Created: temp_bin, weather_severity, temp_x_weather_severity")
print(f"    Created: bad_weather_highway")

# ─────────────────────────────────────────────
# 5.9 LABEL ENCODING FOR CATEGORICAL FEATURES
# ─────────────────────────────────────────────
print("\n  [5.9] Label Encoding...")

label_encoders = {}
cat_cols_to_encode = ['RoadType', 'Weather', 'LargeVehicles', 'Landmarks', 
                       'geo_prefix_4', 'geo_prefix_5', 'geo_last_char']

for col in cat_cols_to_encode:
    le = LabelEncoder()
    combined[f'{col}_encoded'] = le.fit_transform(combined[col].astype(str))
    label_encoders[col] = le
    print(f"    Encoded: {col} → {combined[f'{col}_encoded'].nunique()} classes")

# Geohash frequency encoding
geo_freq = combined['geohash'].value_counts().to_dict()
combined['geohash_freq'] = combined['geohash'].map(geo_freq)

# ─────────────────────────────────────────────
# 5.10 FINAL FEATURE SELECTION
# ─────────────────────────────────────────────
print("\n  [5.10] Final Feature Selection...")

# Define feature columns (drop identifiers and raw categoricals)
drop_cols = ['Index', 'geohash', 'timestamp', 'demand', 'is_train',
             'RoadType', 'Weather', 'LargeVehicles', 'Landmarks',
             'geo_prefix_4', 'geo_prefix_5', 'geo_last_char']

feature_cols = [col for col in combined.columns if col not in drop_cols]

# CatBoost categorical feature indices (encoded versions)
cat_feature_names = ['RoadType_encoded', 'Weather_encoded', 'LargeVehicles_encoded', 
                      'Landmarks_encoded', 'geo_prefix_4_encoded', 'geo_prefix_5_encoded',
                      'geo_last_char_encoded', 'time_period', 'geo_cluster', 'temp_bin',
                      'weather_severity']
cat_feature_indices = [feature_cols.index(c) for c in cat_feature_names if c in feature_cols]

print(f"    Total features: {len(feature_cols)}")
print(f"    Categorical features for CatBoost: {len(cat_feature_indices)}")
print(f"\n    Feature list:")
for i, col in enumerate(feature_cols):
    marker = " ★" if col in cat_feature_names else ""
    print(f"      {i+1:3d}. {col}{marker}")

# ============================================================================
# SECTION 6: PREPARE TRAIN/TEST SETS
# ============================================================================

print("\n📋 SECTION 6: Preparing Train/Test Sets...")

train_df = combined[combined['is_train'] == 1].copy()
test_df = combined[combined['is_train'] == 0].copy()

X_train = train_df[feature_cols].values
y_train = train_df['demand'].values
X_test = test_df[feature_cols].values
test_indices = test_df['Index'].values

# Log-transform the target (skewness = 3.73)
if USE_LOG_TRANSFORM:
    y_train_transformed = np.log1p(y_train)
    print(f"  Applied log1p transform to target")
    print(f"  Original target — mean: {y_train.mean():.6f}, std: {y_train.std():.6f}")
    print(f"  Transformed    — mean: {y_train_transformed.mean():.6f}, std: {y_train_transformed.std():.6f}")
else:
    y_train_transformed = y_train

print(f"  X_train shape: {X_train.shape}")
print(f"  X_test shape:  {X_test.shape}")

# ============================================================================
# SECTION 7: OPTUNA HYPERPARAMETER OPTIMIZATION
# ============================================================================

print("\n🔬 SECTION 7: Optuna Hyperparameter Optimization...")
print(f"  Running {OPTUNA_TRIALS} trials per model...")

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)

# ─────────────────────────────────────────────
# 7.1 LightGBM Optimization
# ─────────────────────────────────────────────
print("\n  [7.1] Optimizing LightGBM...")
t_start = time.time()

def lgb_objective(trial):
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'verbosity': -1,
        'n_jobs': -1,
        'random_state': RANDOM_SEED,
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 500, 5000),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'num_leaves': trial.suggest_int('num_leaves', 31, 255),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
    }
    
    scores = []
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train_transformed[tr_idx], y_train_transformed[val_idx]
        y_val_orig = y_train[val_idx]
        
        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        
        preds = model.predict(X_val)
        if USE_LOG_TRANSFORM:
            preds = np.expm1(preds)
        preds = np.clip(preds, 0, 1)
        
        score = r2_score(y_val_orig, preds)
        scores.append(score)
    
    return np.mean(scores)

lgb_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
lgb_study.optimize(lgb_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
lgb_best_params = lgb_study.best_params
lgb_best_score = lgb_study.best_value

print(f"    ✅ LightGBM Best R²: {lgb_best_score:.6f} (took {time.time()-t_start:.1f}s)")
print(f"    Best params: {json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in lgb_best_params.items()}, indent=6)}")

# ─────────────────────────────────────────────
# 7.2 XGBoost Optimization
# ─────────────────────────────────────────────
print("\n  [7.2] Optimizing XGBoost...")
t_start = time.time()

def xgb_objective(trial):
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'verbosity': 0,
        'nthread': -1,
        'random_state': RANDOM_SEED,
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'n_estimators': trial.suggest_int('n_estimators', 500, 5000),
        'max_depth': trial.suggest_int('max_depth', 4, 12),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 50),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
        'gamma': trial.suggest_float('gamma', 0.0, 5.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
    }
    
    scores = []
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train_transformed[tr_idx], y_train_transformed[val_idx]
        y_val_orig = y_train[val_idx]
        
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  verbose=False)
        
        preds = model.predict(X_val)
        if USE_LOG_TRANSFORM:
            preds = np.expm1(preds)
        preds = np.clip(preds, 0, 1)
        
        score = r2_score(y_val_orig, preds)
        scores.append(score)
    
    return np.mean(scores)

xgb_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
xgb_study.optimize(xgb_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
xgb_best_params = xgb_study.best_params
xgb_best_score = xgb_study.best_value

print(f"    ✅ XGBoost Best R²: {xgb_best_score:.6f} (took {time.time()-t_start:.1f}s)")
print(f"    Best params: {json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in xgb_best_params.items()}, indent=6)}")

# ─────────────────────────────────────────────
# 7.3 CatBoost Optimization
# ─────────────────────────────────────────────
print("\n  [7.3] Optimizing CatBoost...")
t_start = time.time()

def cat_objective(trial):
    params = {
        'loss_function': 'RMSE',
        'eval_metric': 'R2',
        'random_seed': RANDOM_SEED,
        'verbose': 0,
        'iterations': trial.suggest_int('iterations', 500, 5000),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
        'depth': trial.suggest_int('depth', 4, 10),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
        'random_strength': trial.suggest_float('random_strength', 0.0, 2.0),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 2.0),
        'border_count': trial.suggest_int('border_count', 32, 255),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 1, 50),
    }
    
    scores = []
    for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
        X_tr, X_val = X_train[tr_idx], X_train[val_idx]
        y_tr, y_val = y_train_transformed[tr_idx], y_train_transformed[val_idx]
        y_val_orig = y_train[val_idx]
        
        model = CatBoostRegressor(**params)
        model.fit(X_tr, y_tr,
                  eval_set=(X_val, y_val),
                  cat_features=cat_feature_indices,
                  early_stopping_rounds=100,
                  verbose=0)
        
        preds = model.predict(X_val)
        if USE_LOG_TRANSFORM:
            preds = np.expm1(preds)
        preds = np.clip(preds, 0, 1)
        
        score = r2_score(y_val_orig, preds)
        scores.append(score)
    
    return np.mean(scores)

cat_study = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_SEED))
cat_study.optimize(cat_objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
cat_best_params = cat_study.best_params
cat_best_score = cat_study.best_value

print(f"    ✅ CatBoost Best R²: {cat_best_score:.6f} (took {time.time()-t_start:.1f}s)")
print(f"    Best params: {json.dumps({k: round(v, 6) if isinstance(v, float) else v for k, v in cat_best_params.items()}, indent=6)}")

# ============================================================================
# SECTION 8: K-FOLD TRAINING & OOF PREDICTIONS
# ============================================================================

print("\n🏋️ SECTION 8: K-Fold Training with Optimized Hyperparameters...")

# Storage for OOF predictions (needed for stacking)
oof_lgb = np.zeros(len(X_train))
oof_xgb = np.zeros(len(X_train))
oof_cat = np.zeros(len(X_train))
oof_et = np.zeros(len(X_train))

# Storage for test predictions (averaged across folds)
test_lgb = np.zeros(len(X_test))
test_xgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))
test_et = np.zeros(len(X_test))

# Fold-level scores
fold_scores = {'LightGBM': [], 'XGBoost': [], 'CatBoost': [], 'ExtraTrees': []}

for fold_idx, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
    print(f"\n  ── Fold {fold_idx + 1}/{N_FOLDS} ──")
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr, y_val = y_train_transformed[tr_idx], y_train_transformed[val_idx]
    y_val_orig = y_train[val_idx]
    
    # ── LightGBM ──
    lgb_params = {**lgb_best_params, 'objective': 'regression', 'metric': 'rmse',
                  'boosting_type': 'gbdt', 'verbosity': -1, 'n_jobs': -1, 
                  'random_state': RANDOM_SEED}
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    
    lgb_val_pred = lgb_model.predict(X_val)
    lgb_test_pred = lgb_model.predict(X_test)
    if USE_LOG_TRANSFORM:
        lgb_val_pred = np.expm1(lgb_val_pred)
        lgb_test_pred = np.expm1(lgb_test_pred)
    lgb_val_pred = np.clip(lgb_val_pred, 0, 1)
    lgb_test_pred = np.clip(lgb_test_pred, 0, 1)
    
    oof_lgb[val_idx] = lgb_val_pred
    test_lgb += lgb_test_pred / N_FOLDS
    lgb_score = r2_score(y_val_orig, lgb_val_pred)
    fold_scores['LightGBM'].append(lgb_score)
    
    # ── XGBoost ──
    xgb_params = {**xgb_best_params, 'objective': 'reg:squarederror', 'eval_metric': 'rmse',
                  'verbosity': 0, 'nthread': -1, 'random_state': RANDOM_SEED}
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    
    xgb_val_pred = xgb_model.predict(X_val)
    xgb_test_pred = xgb_model.predict(X_test)
    if USE_LOG_TRANSFORM:
        xgb_val_pred = np.expm1(xgb_val_pred)
        xgb_test_pred = np.expm1(xgb_test_pred)
    xgb_val_pred = np.clip(xgb_val_pred, 0, 1)
    xgb_test_pred = np.clip(xgb_test_pred, 0, 1)
    
    oof_xgb[val_idx] = xgb_val_pred
    test_xgb += xgb_test_pred / N_FOLDS
    xgb_score = r2_score(y_val_orig, xgb_val_pred)
    fold_scores['XGBoost'].append(xgb_score)
    
    # ── CatBoost ──
    cat_params = {**cat_best_params, 'loss_function': 'RMSE', 'eval_metric': 'R2',
                  'random_seed': RANDOM_SEED, 'verbose': 0}
    cat_model = CatBoostRegressor(**cat_params)
    cat_model.fit(X_tr, y_tr, eval_set=(X_val, y_val),
                  cat_features=cat_feature_indices, early_stopping_rounds=200, verbose=0)
    
    cat_val_pred = cat_model.predict(X_val)
    cat_test_pred = cat_model.predict(X_test)
    if USE_LOG_TRANSFORM:
        cat_val_pred = np.expm1(cat_val_pred)
        cat_test_pred = np.expm1(cat_test_pred)
    cat_val_pred = np.clip(cat_val_pred, 0, 1)
    cat_test_pred = np.clip(cat_test_pred, 0, 1)
    
    oof_cat[val_idx] = cat_val_pred
    test_cat += cat_test_pred / N_FOLDS
    cat_score = r2_score(y_val_orig, cat_val_pred)
    fold_scores['CatBoost'].append(cat_score)
    
    # ── Extra Trees ──
    et_model = ExtraTreesRegressor(
        n_estimators=1000, max_depth=25, min_samples_leaf=3,
        max_features=0.8, n_jobs=-1, random_state=RANDOM_SEED
    )
    et_model.fit(X_tr, y_tr)
    
    et_val_pred = et_model.predict(X_val)
    et_test_pred = et_model.predict(X_test)
    if USE_LOG_TRANSFORM:
        et_val_pred = np.expm1(et_val_pred)
        et_test_pred = np.expm1(et_test_pred)
    et_val_pred = np.clip(et_val_pred, 0, 1)
    et_test_pred = np.clip(et_test_pred, 0, 1)
    
    oof_et[val_idx] = et_val_pred
    test_et += et_test_pred / N_FOLDS
    et_score = r2_score(y_val_orig, et_val_pred)
    fold_scores['ExtraTrees'].append(et_score)
    
    print(f"    LGB: {lgb_score:.6f} | XGB: {xgb_score:.6f} | CAT: {cat_score:.6f} | ET: {et_score:.6f}")

# Print summary
print("\n" + "=" * 70)
print("  MODEL PERFORMANCE SUMMARY (5-Fold CV)")
print("=" * 70)
for model_name, scores in fold_scores.items():
    mean_s = np.mean(scores)
    std_s = np.std(scores)
    print(f"  {model_name:12s}: R² = {mean_s:.6f} ± {std_s:.6f}  |  Folds: {[f'{s:.4f}' for s in scores]}")

# ============================================================================
# SECTION 9: STACKING ENSEMBLE
# ============================================================================

print("\n🏗️ SECTION 9: Stacking Ensemble...")

# Level 2: Use OOF predictions as meta-features
oof_stack = np.column_stack([oof_lgb, oof_xgb, oof_cat, oof_et])
test_stack = np.column_stack([test_lgb, test_xgb, test_cat, test_et])

# Train Ridge meta-learner
print("  Training Ridge meta-learner on OOF predictions...")
meta_model = Ridge(alpha=1.0)
meta_cv_scores = cross_val_score(meta_model, oof_stack, y_train, cv=kf, scoring='r2')
print(f"  Meta-learner CV R²: {meta_cv_scores.mean():.6f} ± {meta_cv_scores.std():.6f}")

meta_model.fit(oof_stack, y_train)
stacking_test_preds = meta_model.predict(test_stack)
stacking_test_preds = np.clip(stacking_test_preds, 0, 1)

# OOF R² for stacking
stacking_oof_preds = meta_model.predict(oof_stack)
stacking_oof_preds = np.clip(stacking_oof_preds, 0, 1)
stacking_oof_r2 = r2_score(y_train, stacking_oof_preds)
print(f"  Stacking OOF R²: {stacking_oof_r2:.6f}")

# ============================================================================
# SECTION 10: WEIGHTED BLENDING (ALTERNATIVE ENSEMBLE)
# ============================================================================

print("\n⚖️ SECTION 10: Weighted Blending Ensemble...")

# Optimize blend weights using OOF predictions
from scipy.optimize import minimize

def blend_objective(weights):
    w = np.array(weights)
    w = w / w.sum()  # normalize
    blend_pred = (w[0] * oof_lgb + w[1] * oof_xgb + w[2] * oof_cat + w[3] * oof_et)
    blend_pred = np.clip(blend_pred, 0, 1)
    return -r2_score(y_train, blend_pred)  # negative because we minimize

result = minimize(blend_objective, x0=[0.25, 0.25, 0.25, 0.25], 
                  method='Nelder-Mead', options={'maxiter': 10000})
optimal_weights = np.array(result.x)
optimal_weights = optimal_weights / optimal_weights.sum()

print(f"  Optimal blend weights:")
print(f"    LightGBM:   {optimal_weights[0]:.4f}")
print(f"    XGBoost:    {optimal_weights[1]:.4f}")
print(f"    CatBoost:   {optimal_weights[2]:.4f}")
print(f"    ExtraTrees: {optimal_weights[3]:.4f}")

blend_oof_preds = (optimal_weights[0] * oof_lgb + optimal_weights[1] * oof_xgb + 
                   optimal_weights[2] * oof_cat + optimal_weights[3] * oof_et)
blend_oof_preds = np.clip(blend_oof_preds, 0, 1)
blend_oof_r2 = r2_score(y_train, blend_oof_preds)
print(f"  Weighted Blend OOF R²: {blend_oof_r2:.6f}")

blend_test_preds = (optimal_weights[0] * test_lgb + optimal_weights[1] * test_xgb + 
                    optimal_weights[2] * test_cat + optimal_weights[3] * test_et)
blend_test_preds = np.clip(blend_test_preds, 0, 1)

# ============================================================================
# SECTION 11: SELECT BEST ENSEMBLE & GENERATE SUBMISSION
# ============================================================================

print("\n🎯 SECTION 11: Final Ensemble Selection & Submission...")

# Compare all approaches
print("\n  ╔════════════════════════════════════════════════════════╗")
print("  ║         FINAL RESULTS COMPARISON                      ║")
print("  ╠════════════════════════════════════════════════════════╣")
print(f"  ║  LightGBM (solo)     : R² = {r2_score(y_train, oof_lgb):.6f}               ║")
print(f"  ║  XGBoost (solo)      : R² = {r2_score(y_train, oof_xgb):.6f}               ║")
print(f"  ║  CatBoost (solo)     : R² = {r2_score(y_train, oof_cat):.6f}               ║")
print(f"  ║  ExtraTrees (solo)   : R² = {r2_score(y_train, oof_et):.6f}               ║")
print(f"  ║  Stacking (Ridge)    : R² = {stacking_oof_r2:.6f}               ║")
print(f"  ║  Weighted Blend      : R² = {blend_oof_r2:.6f}               ║")
print("  ╚════════════════════════════════════════════════════════╝")

# Pick the best ensemble
all_results = {
    'LightGBM': (r2_score(y_train, oof_lgb), test_lgb),
    'XGBoost': (r2_score(y_train, oof_xgb), test_xgb),
    'CatBoost': (r2_score(y_train, oof_cat), test_cat),
    'ExtraTrees': (r2_score(y_train, oof_et), test_et),
    'Stacking': (stacking_oof_r2, stacking_test_preds),
    'WeightedBlend': (blend_oof_r2, blend_test_preds),
}

best_name = max(all_results, key=lambda x: all_results[x][0])
best_score = all_results[best_name][0]
best_preds = all_results[best_name][1]

print(f"\n  🏆 BEST MODEL: {best_name} with R² = {best_score:.6f}")
print(f"     Competition Score: max(0, 100 × R²) = {max(0, 100 * best_score):.2f}")

# Generate submission
submission = pd.DataFrame({
    'Index': test_indices.astype(int),
    'demand': best_preds
})

# Ensure correct format
submission = submission.sort_values('Index').reset_index(drop=True)
submission.to_csv(os.path.join(OUTPUT_DIR, 'submission.csv'), index=False)

print(f"\n  📄 Submission saved: submission.csv")
print(f"     Shape: {submission.shape}")
print(f"     Columns: {list(submission.columns)}")
print(f"     Demand range: [{submission['demand'].min():.6f}, {submission['demand'].max():.6f}]")
print(f"     Demand mean: {submission['demand'].mean():.6f}")

# Verify submission
assert submission.shape == (41778, 2), f"Wrong shape: {submission.shape}"
assert list(submission.columns) == ['Index', 'demand'], f"Wrong columns: {list(submission.columns)}"
assert submission.isnull().sum().sum() == 0, "Submission contains NaN values!"
print("  ✅ Submission verified: shape, columns, no nulls")

# ============================================================================
# SECTION 12: SHAP EXPLAINABILITY
# ============================================================================

print("\n🔍 SECTION 12: SHAP Explainability Analysis...")

# Use the last fold's LightGBM model for SHAP (fastest)
print("  Computing SHAP values (using LightGBM)...")
explainer = shap.TreeExplainer(lgb_model)

# Use a sample for speed
shap_sample_size = min(5000, len(X_train))
shap_sample_idx = np.random.choice(len(X_train), shap_sample_size, replace=False)
X_shap = X_train[shap_sample_idx]
shap_values = explainer.shap_values(X_shap)

# SHAP Summary Plot
fig, axes = plt.subplots(1, 2, figsize=(20, 10))

# Bar plot (feature importance)
shap_importance = np.abs(shap_values).mean(axis=0)
sorted_idx = np.argsort(shap_importance)[-20:]  # Top 20
axes[0].barh(range(len(sorted_idx)), shap_importance[sorted_idx], color='#e94560')
axes[0].set_yticks(range(len(sorted_idx)))
axes[0].set_yticklabels([feature_cols[i] for i in sorted_idx])
axes[0].set_title('Top 20 Features by SHAP Importance', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Mean |SHAP Value|')

# Feature importance from LightGBM
lgb_importance = lgb_model.feature_importances_
sorted_idx_lgb = np.argsort(lgb_importance)[-20:]
axes[1].barh(range(len(sorted_idx_lgb)), lgb_importance[sorted_idx_lgb], color='#533483')
axes[1].set_yticks(range(len(sorted_idx_lgb)))
axes[1].set_yticklabels([feature_cols[i] for i in sorted_idx_lgb])
axes[1].set_title('Top 20 Features by LightGBM Importance', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Feature Importance (Split Count)')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'shap_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: shap_analysis.png")

# SHAP Summary Bee Swarm Plot
try:
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_shap, feature_names=feature_cols, 
                      show=False, max_display=20)
    plt.title('SHAP Summary Plot — Feature Impact on Predictions', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'shap_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✅ Saved: shap_summary.png")
except Exception as e:
    print(f"  ⚠️ SHAP summary plot failed: {e}")

# ============================================================================
# SECTION 13: PREDICTION ANALYSIS & VISUALIZATION
# ============================================================================

print("\n📈 SECTION 13: Prediction Analysis...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Prediction Quality Analysis', fontsize=16, fontweight='bold')

# Plot 1: OOF Predicted vs Actual
best_oof = stacking_oof_preds if best_name == 'Stacking' else (
    blend_oof_preds if best_name == 'WeightedBlend' else all_results[best_name][1]
)
if best_name in ['Stacking', 'WeightedBlend']:
    best_oof_for_plot = stacking_oof_preds if best_name == 'Stacking' else blend_oof_preds
else:
    best_oof_for_plot = {'LightGBM': oof_lgb, 'XGBoost': oof_xgb, 
                          'CatBoost': oof_cat, 'ExtraTrees': oof_et}[best_name]

axes[0,0].scatter(y_train, best_oof_for_plot, alpha=0.1, s=5, color='#e94560')
axes[0,0].plot([0, 1], [0, 1], 'k--', linewidth=2)
axes[0,0].set_xlabel('Actual Demand')
axes[0,0].set_ylabel('Predicted Demand')
axes[0,0].set_title(f'OOF: Predicted vs Actual (R²={best_score:.4f})')

# Plot 2: Residual Distribution
residuals = y_train - best_oof_for_plot
axes[0,1].hist(residuals, bins=80, color='#533483', edgecolor='black', alpha=0.8)
axes[0,1].axvline(0, color='red', linestyle='--', linewidth=2)
axes[0,1].set_title('Residual Distribution')
axes[0,1].set_xlabel('Residual (Actual - Predicted)')

# Plot 3: Test Prediction Distribution
axes[1,0].hist(best_preds, bins=80, color='#0f3460', edgecolor='black', alpha=0.8)
axes[1,0].set_title('Test Predictions Distribution')
axes[1,0].set_xlabel('Predicted Demand')

# Plot 4: Model Correlation Matrix
model_preds_df = pd.DataFrame({
    'LightGBM': oof_lgb,
    'XGBoost': oof_xgb,
    'CatBoost': oof_cat,
    'ExtraTrees': oof_et
})
corr = model_preds_df.corr()
sns.heatmap(corr, annot=True, fmt='.4f', cmap='coolwarm', ax=axes[1,1], 
            vmin=0.9, vmax=1.0, square=True)
axes[1,1].set_title('Model Prediction Correlation (Diversity)')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'prediction_analysis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  ✅ Saved: prediction_analysis.png")

# ============================================================================
# SECTION 14: FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 70)
print("  🏆 TRAFFIC DEMAND PREDICTION — FINAL RESULTS")
print("=" * 70)
print(f"""
  Dataset:
    Train: {train.shape[0]} rows × {train.shape[1]} cols
    Test:  {test.shape[0]} rows × {test.shape[1]} cols
    
  Features Engineered: {len(feature_cols)}
  
  Model Performance (5-Fold CV R²):
    LightGBM:     {np.mean(fold_scores['LightGBM']):.6f} ± {np.std(fold_scores['LightGBM']):.6f}
    XGBoost:      {np.mean(fold_scores['XGBoost']):.6f} ± {np.std(fold_scores['XGBoost']):.6f}
    CatBoost:     {np.mean(fold_scores['CatBoost']):.6f} ± {np.std(fold_scores['CatBoost']):.6f}
    ExtraTrees:   {np.mean(fold_scores['ExtraTrees']):.6f} ± {np.std(fold_scores['ExtraTrees']):.6f}
    
  Ensemble Performance:
    Stacking (Ridge):  {stacking_oof_r2:.6f}
    Weighted Blend:    {blend_oof_r2:.6f}
    
  BEST: {best_name} → R² = {best_score:.6f}
  Competition Score: {max(0, 100 * best_score):.2f} / 100
  
  Output Files:
    ✅ submission.csv        (41,778 × 2)
    ✅ eda_analysis.png      (EDA visualizations)
    ✅ shap_analysis.png     (Feature importance)
    ✅ shap_summary.png      (SHAP beeswarm)
    ✅ prediction_analysis.png (Quality analysis)
""")
print("=" * 70)
print("  🚀 Ready for submission!")
print("=" * 70)
