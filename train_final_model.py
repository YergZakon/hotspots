"""
🎯 ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ
Обучает Random Forest на полном датасете и сохраняет для дальнейшего использования
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

print("="*80)
print("🎯 ОБУЧЕНИЕ ФИНАЛЬНОЙ МОДЕЛИ ДЛЯ ПРОГНОЗИРОВАНИЯ")
print("="*80)

# ========== ПАРАМЕТРЫ ==========
TRAIN_DATA = 'FINAL_train_with_lags.csv'
MODEL_OUTPUT = 'crime_forecast_model.pkl'
METADATA_OUTPUT = 'model_metadata.json'

# ========== ЗАГРУЗКА ДАННЫХ ==========
print(f"\n📊 Загрузка данных из {TRAIN_DATA}...")
df = pd.read_csv(TRAIN_DATA)
print(f"  Загружено: {len(df):,} записей")
print(f"  Признаков: {len(df.columns)}")

# ========== ПОДГОТОВКА ПРИЗНАКОВ ==========
print("\n🔧 Подготовка признаков...")

# Исключаем служебные колонки
exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
feature_cols = [c for c in df.columns if c not in exclude_cols]

# Группы признаков (для документации)
poi_features = [c for c in feature_cols if 'poi_' in c]
lag_features = [c for c in feature_cols if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
temporal_features = [c for c in feature_cols if any(x in c for x in ['year', 'month', 'week', 'day', 'sin', 'cos'])]
crime_type_features = [c for c in feature_cols if c.startswith('crime_type_')]
weather_features = [c for c in feature_cols if any(x in c.lower() for x in ['temp', 'wind', 'precip', 'snow'])]
spatial_features = [c for c in feature_cols if 'spatial_' in c]

print(f"  Всего признаков: {len(feature_cols)}")
print(f"    POI:        {len(poi_features)}")
print(f"    Лаговые:    {len(lag_features)}")
print(f"    Временные:  {len(temporal_features)}")
print(f"    Типы прест: {len(crime_type_features)}")
print(f"    Погодные:   {len(weather_features)}")
print(f"    Spatial:    {len(spatial_features)}")

X = df[feature_cols]
y = df['crime_count']

print(f"\n  X shape: {X.shape}")
print(f"  y shape: {y.shape}")

# ========== ОБУЧЕНИЕ МОДЕЛИ ==========
print("\n" + "="*80)
print("🚀 ОБУЧЕНИЕ RANDOM FOREST")
print("="*80)

print("\nПараметры модели:")
model_params = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 20,
    'min_samples_leaf': 10,
    'max_features': 'sqrt',
    'n_jobs': -1,
    'random_state': 42,
    'verbose': 1
}

for param, value in model_params.items():
    print(f"  {param}: {value}")

print("\nОбучение...")
print("  (Это займет 2-3 минуты...)")

start_time = datetime.now()

model = RandomForestRegressor(**model_params)
model.fit(X, y)

elapsed = (datetime.now() - start_time).total_seconds()

print(f"\n✓ Обучение завершено за {elapsed:.1f} секунд")

# ========== ОЦЕНКА НА TRAIN ==========
print("\n" + "="*80)
print("📊 ОЦЕНКА НА ТРЕНИРОВОЧНЫХ ДАННЫХ")
print("="*80)

train_pred = model.predict(X)
train_rmse = np.sqrt(np.mean((y - train_pred) ** 2))
train_mae = np.mean(np.abs(y - train_pred))
train_r2 = model.score(X, y)

print(f"\n  Train RMSE: {train_rmse:.4f}")
print(f"  Train MAE:  {train_mae:.4f}")
print(f"  Train R²:   {train_r2:.4f}")

# ========== FEATURE IMPORTANCE ==========
print("\n" + "="*80)
print("🔍 ВАЖНОСТЬ ПРИЗНАКОВ")
print("="*80)

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nТоп-10 самых важных признаков:")
for i, row in feature_importance.head(10).iterrows():
    print(f"  {row['feature']:40s} {row['importance']:.4f}")

# Групповая важность
importance_by_group = {
    'POI': feature_importance[feature_importance['feature'].isin(poi_features)]['importance'].sum(),
    'Лаги': feature_importance[feature_importance['feature'].isin(lag_features)]['importance'].sum(),
    'Типы преступлений': feature_importance[feature_importance['feature'].isin(crime_type_features)]['importance'].sum(),
    'Временные': feature_importance[feature_importance['feature'].isin(temporal_features)]['importance'].sum(),
    'Погодные': feature_importance[feature_importance['feature'].isin(weather_features)]['importance'].sum(),
    'Spatial': feature_importance[feature_importance['feature'].isin(spatial_features)]['importance'].sum()
}

print("\nВажность по группам:")
for group, importance in sorted(importance_by_group.items(), key=lambda x: x[1], reverse=True):
    print(f"  {group:20s} {importance:.1%}")

# ========== СОХРАНЕНИЕ ==========
print("\n" + "="*80)
print("💾 СОХРАНЕНИЕ МОДЕЛИ")
print("="*80)

print(f"\nСохранение модели в {MODEL_OUTPUT}...")
joblib.dump(model, MODEL_OUTPUT)
print("  ✓ Модель сохранена")

# Сохраняем метаданные
import json

metadata = {
    'model_type': 'RandomForestRegressor',
    'n_estimators': model_params['n_estimators'],
    'max_depth': model_params['max_depth'],
    'training_date': datetime.now().isoformat(),
    'training_samples': len(df),
    'n_features': len(feature_cols),
    'feature_names': feature_cols,
    'feature_groups': {
        'poi': poi_features,
        'lags': lag_features,
        'temporal': temporal_features,
        'crime_types': crime_type_features,
        'weather': weather_features,
        'spatial': spatial_features
    },
    'train_metrics': {
        'rmse': float(train_rmse),
        'mae': float(train_mae),
        'r2': float(train_r2)
    },
    'feature_importance_top10': [
        {'feature': row['feature'], 'importance': float(row['importance'])}
        for _, row in feature_importance.head(10).iterrows()
    ],
    'importance_by_group': {k: float(v) for k, v in importance_by_group.items()}
}

print(f"Сохранение метаданных в {METADATA_OUTPUT}...")
with open(METADATA_OUTPUT, 'w', encoding='utf-8') as f:
    json.dump(metadata, f, ensure_ascii=False, indent=2)
print("  ✓ Метаданные сохранены")

# ========== ФИНАЛЬНАЯ СТАТИСТИКА ==========
print("\n" + "="*80)
print("✓✓✓ МОДЕЛЬ ГОТОВА К ИСПОЛЬЗОВАНИЮ! ✓✓✓")
print("="*80)

print(f"\nСозданные файлы:")
print(f"  1. {MODEL_OUTPUT} ({os.path.getsize(MODEL_OUTPUT) / 1024 / 1024:.1f} MB)")
print(f"  2. {METADATA_OUTPUT}")

print(f"\nМетрики модели:")
print(f"  Train R²:   {train_r2:.4f}")
print(f"  Train RMSE: {train_rmse:.4f}")
print(f"  Обучено на: {len(df):,} записей")

print(f"\nДля использования модели:")
print(f"  python weekly_forecast.py")

import os
