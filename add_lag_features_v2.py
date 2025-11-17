"""
Добавление лаговых признаков к датасету с РЕАЛЬНОЙ погодой
Версия 2: работает с FINAL_data_with_all_features_REAL_WEATHER.csv
"""

import pandas as pd
import numpy as np

print("="*80)
print("ДОБАВЛЕНИЕ ЛАГОВЫХ ПРИЗНАКОВ (ВЕРСИЯ С РЕАЛЬНОЙ ПОГОДОЙ)")
print("="*80)

# Загружаем данные с реальной погодой
print("\nЗагрузка данных...")
df = pd.read_csv('FINAL_data_with_all_features_REAL_WEATHER.csv')
print(f"Загружено: {len(df):,} записей")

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

lag_cols = [c for c in df.columns if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
print(f"\nСоздано {len(lag_cols)} лаговых признаков")

# Проверяем NaN
print("\nСтатистика NaN в лаговых признаках:")
for col in lag_cols[:5]:
    nan_count = df[col].isna().sum()
    print(f"  {col}: {nan_count:,} NaN ({nan_count/len(df)*100:.1f}%)")

# Temporal split
print("\n" + "="*80)
print("TEMPORAL SPLIT С РЕАЛЬНОЙ ПОГОДОЙ")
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
print("СТАТИСТИКА ФИНАЛЬНОГО ДАТАСЕТА С РЕАЛЬНОЙ ПОГОДОЙ")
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
weather_features = [c for c in all_cols if any(x in c.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort', 'chill', 'freezing', 'soil'])]
lag_features = [c for c in all_cols if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
crime_type_features = [c for c in all_cols if c.startswith('crime_') and c != 'crime_count']

print(f"\nГруппы признаков:")
print(f"  Временные:      {len(temporal_features)}")
print(f"  Лаговые:        {len(lag_features)}")
print(f"  POI:            {len(poi_features)}")
print(f"  Погодные (REAL):{len(weather_features)}")  # <-- Теперь РЕАЛЬНЫЕ!
print(f"  Типы преступл.: {len(crime_type_features)}")
print(f"  Всего:          {len(all_cols)}")

# Сохранение
print("\n" + "="*80)
print("СОХРАНЕНИЕ ФАЙЛОВ")
print("="*80)

train_df.to_csv('FINAL_train_with_lags_REAL_WEATHER.csv', index=False)
test_df.to_csv('FINAL_test_with_lags_REAL_WEATHER.csv', index=False)
df_clean.to_csv('FINAL_full_with_lags_REAL_WEATHER.csv', index=False)

print("\n✓ Созданные файлы:")
print("  1. FINAL_train_with_lags_REAL_WEATHER.csv")
print("  2. FINAL_test_with_lags_REAL_WEATHER.csv")
print("  3. FINAL_full_with_lags_REAL_WEATHER.csv")

print("\n" + "="*80)
print("✓✓✓ ГОТОВО С РЕАЛЬНОЙ ПОГОДОЙ! ✓✓✓")
print("="*80)

print("\n📊 Датасет ПОЛНОСТЬЮ с реальными данными:")
print("  ✅ Temporal validation")
print("  ✅ Spatial grid 300x300м")
print("  ✅ POI данные (реальные из 2GIS)")
print("  ✅ Погодные данные (РЕАЛЬНЫЕ из метеостанции Астана!)")
print("  ✅ Лаговые признаки")

print("\nСледующий шаг:")
print("  python train_baseline_model.py")
print("  (замените имена файлов на *_REAL_WEATHER.csv)")
