"""
Добавление лаговых признаков к датасету с spatial features
"""

import pandas as pd
import numpy as np

print("="*80)
print("ДОБАВЛЕНИЕ ЛАГОВЫХ ПРИЗНАКОВ (С SPATIAL FEATURES)")
print("="*80)

# Загружаем данные с spatial features
print("\nЗагрузка данных...")
df = pd.read_csv('FINAL_data_with_spatial_features.csv')
print(f"Загружено: {len(df):,} записей, {len(df.columns)} признаков")

# Проверяем наличие spatial features
spatial_cols = [c for c in df.columns if any(x in c for x in ['spatial_lag_', 'spatial_decay_', 'hotspot'])]
print(f"Spatial признаков: {len(spatial_cols)}")

# Сортируем для правильного создания лагов
df = df.sort_values(['cell_id', 'week_start'])
df['week_start'] = pd.to_datetime(df['week_start'])

print("\nСоздание лаговых признаков...")
print("Это займет несколько минут...")

# Лаги: 1, 2, 4, 8 недель назад
lags = [1, 2, 4, 8]

for lag in lags:
    print(f"  Лаг {lag} недель...")

    # Лаг количества преступлений
    df[f'crime_count_lag_{lag}'] = df.groupby('cell_id')['crime_count'].shift(lag)

    # Скользящее среднее (правильно - используем shift(1) чтобы не было утечки)
    df[f'crime_count_rolling_mean_{lag}'] = df.groupby('cell_id')['crime_count'].transform(
        lambda x: x.shift(1).rolling(window=lag, min_periods=1).mean()
    )

    # Скользящее стандартное отклонение
    df[f'crime_count_rolling_std_{lag}'] = df.groupby('cell_id')['crime_count'].transform(
        lambda x: x.shift(1).rolling(window=lag, min_periods=1).std()
    )

# EMA (экспоненциальное скользящее среднее)
print("  EMA признаки...")
df['crime_count_ema_4'] = df.groupby('cell_id')['crime_count'].transform(
    lambda x: x.shift(1).ewm(span=4, adjust=False).mean()
)

lag_cols = [c for c in df.columns if any(x in c for x in ['lag_', 'rolling_', 'ema_']) and 'spatial' not in c]
print(f"\nСоздано {len(lag_cols)} лаговых признаков")

# Temporal split
print("\n" + "="*80)
print("TEMPORAL SPLIT")
print("="*80)

cutoff_date = df['week_start'].max() - pd.Timedelta(weeks=4)
print(f"Cutoff date: {cutoff_date}")

train_df = df[df['week_start'] < cutoff_date].copy()
test_df = df[df['week_start'] >= cutoff_date].copy()

print(f"\nДо удаления NaN:")
print(f"  Train: {len(train_df):,}")
print(f"  Test:  {len(test_df):,}")

# Альтернативный подход - удаляем только первые 8 недель для каждой ячейки
df_sorted = df.sort_values(['cell_id', 'week_start'])
df_sorted['week_num'] = df_sorted.groupby('cell_id').cumcount()
df_clean = df_sorted[df_sorted['week_num'] >= 8].drop('week_num', axis=1)

train_df = df_clean[df_clean['week_start'] < cutoff_date]
test_df = df_clean[df_clean['week_start'] >= cutoff_date]

print(f"\nПосле удаления первых 8 недель для каждой ячейки:")
print(f"  Train: {len(train_df):,}")
print(f"  Test:  {len(test_df):,}")

# Статистика
print("\n" + "="*80)
print("СТАТИСТИКА ФИНАЛЬНОГО ДАТАСЕТА С SPATIAL + LAGS")
print("="*80)

print(f"\nПериоды:")
print(f"  Train: {train_df['week_start'].min()} - {train_df['week_start'].max()}")
print(f"  Test:  {test_df['week_start'].min()} - {test_df['week_start'].max()}")

print(f"\nУникальных ячеек:")
print(f"  Train: {train_df['cell_id'].nunique():,}")
print(f"  Test:  {test_df['cell_id'].nunique():,}")

all_cols = list(train_df.columns)
temporal_features = [c for c in all_cols if any(x in c for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter', 'season'])]
poi_features = [c for c in all_cols if 'poi_' in c]
weather_features = [c for c in all_cols if any(x in c.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort'])]
lag_features = [c for c in all_cols if any(x in c for x in ['lag_', 'rolling_', 'ema_']) and 'spatial' not in c]
spatial_features = [c for c in all_cols if any(x in c for x in ['spatial_lag_', 'spatial_decay_', 'hotspot'])]
crime_type_features = [c for c in all_cols if c.startswith('crime_') and c != 'crime_count']

print(f"\nГруппы признаков:")
print(f"  Временные:      {len(temporal_features)}")
print(f"  Лаговые:        {len(lag_features)}")
print(f"  SPATIAL:        {len(spatial_features)}")  # <-- SPATIAL!
print(f"  POI:            {len(poi_features)}")
print(f"  Погодные:       {len(weather_features)}")
print(f"  Типы преступл.: {len(crime_type_features)}")
print(f"  Всего:          {len(all_cols)}")

# Сохранение
print("\n" + "="*80)
print("СОХРАНЕНИЕ ФАЙЛОВ")
print("="*80)

train_df.to_csv('FINAL_train_with_spatial.csv', index=False)
test_df.to_csv('FINAL_test_with_spatial.csv', index=False)
df_clean.to_csv('FINAL_full_with_spatial.csv', index=False)

print("\n✓ Созданные файлы:")
print("  1. FINAL_train_with_spatial.csv")
print("  2. FINAL_test_with_spatial.csv")
print("  3. FINAL_full_with_spatial.csv")

print("\n" + "="*80)
print("✓✓✓ ГОТОВО С SPATIAL FEATURES! ✓✓✓")
print("="*80)

print("\n📊 Датасет ПОЛНОСТЬЮ готов:")
print("  ✅ Temporal validation")
print("  ✅ Spatial grid 300x300м")
print("  ✅ POI данные (34 признака)")
print("  ✅ Погодные данные (7 признаков)")
print("  ✅ Лаговые признаки (13)")
print("  ✅ SPATIAL признаки (7) ← НОВОЕ!")

print(f"\nВсего признаков: {len(all_cols)}")

print("\nСледующий шаг:")
print("  python train_with_spatial.py")
print("  Ожидаемое улучшение PAI: +5-10% → PAI @20% = 5.5-6.0")
