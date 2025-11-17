"""
Добавление лаговых признаков к финальному датасету
КРИТИЧНО согласно рекомендациям!
"""

import pandas as pd
import numpy as np

print("="*80)
print("ДОБАВЛЕНИЕ ЛАГОВЫХ ПРИЗНАКОВ")
print("="*80)

# Загружаем финальные данные
print("\nЗагрузка данных...")
df = pd.read_csv('FINAL_data_with_all_features.csv')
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
print("TEMPORAL SPLIT С ЛАГОВЫМИ ПРИЗНАКАМИ")
print("="*80)

cutoff_date = df['week_start'].max() - pd.Timedelta(weeks=4)
print(f"Cutoff date: {cutoff_date}")

train_df = df[df['week_start'] < cutoff_date].copy()
test_df = df[df['week_start'] >= cutoff_date].copy()

print(f"\nДо удаления NaN:")
print(f"  Train: {len(train_df):,}")
print(f"  Test:  {len(test_df):,}")

# Удаляем строки с NaN в лагах
# Это правильно - первые недели для каждой ячейки не имеют истории
train_df = train_df.dropna(subset=lag_cols)
test_df = test_df.dropna(subset=lag_cols)

print(f"\nПосле удаления NaN:")
print(f"  Train: {len(train_df):,}")
print(f"  Test:  {len(test_df):,}")

if len(train_df) == 0:
    print("\n⚠ Предупреждение: Все записи имеют NaN!")
    print("Это может быть из-за того, что лаги слишком большие")
    print("Попробуем удалить только первые 8 недель для каждой ячейки...")

    # Альтернативный подход - удаляем только первые N недель
    df_sorted = df.sort_values(['cell_id', 'week_start'])
    df_sorted['week_num'] = df_sorted.groupby('cell_id').cumcount()
    df_clean = df_sorted[df_sorted['week_num'] >= 8].drop('week_num', axis=1)

    train_df = df_clean[df_clean['week_start'] < cutoff_date]
    test_df = df_clean[df_clean['week_start'] >= cutoff_date]

    print(f"\nС альтернативным подходом:")
    print(f"  Train: {len(train_df):,}")
    print(f"  Test:  {len(test_df):,}")

# Статистика
print("\n" + "="*80)
print("СТАТИСТИКА ФИНАЛЬНОГО ДАТАСЕТА С ЛАГАМИ")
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
lag_features = [c for c in all_cols if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
crime_type_features = [c for c in all_cols if c.startswith('crime_') and c != 'crime_count']

print(f"\nГруппы признаков:")
print(f"  Временные:      {len(temporal_features)}")
print(f"  Лаговые:        {len(lag_features)}")  # <-- Теперь есть!
print(f"  POI:            {len(poi_features)}")
print(f"  Погодные:       {len(weather_features)}")
print(f"  Типы преступл.: {len(crime_type_features)}")
print(f"  Всего:          {len(all_cols)}")

# Сохранение
print("\n" + "="*80)
print("СОХРАНЕНИЕ ФАЙЛОВ")
print("="*80)

train_df.to_csv('FINAL_train_with_lags.csv', index=False)
test_df.to_csv('FINAL_test_with_lags.csv', index=False)
df.to_csv('FINAL_full_with_lags.csv', index=False)

print("\n✓ Созданные файлы:")
print("  1. FINAL_train_with_lags.csv")
print("  2. FINAL_test_with_lags.csv")
print("  3. FINAL_full_with_lags.csv")

# Обновляем список признаков
feature_cols = [c for c in all_cols if c not in [
    'cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center'
]]

with open('FEATURE_LIST_WITH_LAGS.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("ПОЛНЫЙ СПИСОК ПРИЗНАКОВ (С ЛАГАМИ) ДЛЯ МОДЕЛИ\n")
    f.write("="*80 + "\n\n")
    f.write(f"Всего признаков: {len(feature_cols)}\n\n")

    f.write("-"*80 + "\n")
    f.write(f"ЛАГОВЫЕ ПРИЗНАКИ ({len(lag_features)}) - КРИТИЧНО!\n")
    f.write("-"*80 + "\n")
    for feat in sorted(lag_features):
        if feat in feature_cols:
            f.write(f"  {feat}\n")

    f.write("\n" + "-"*80 + "\n")
    f.write(f"ВРЕМЕННЫЕ ПРИЗНАКИ ({len(temporal_features)})\n")
    f.write("-"*80 + "\n")
    for feat in temporal_features:
        if feat in feature_cols:
            f.write(f"  {feat}\n")

    f.write("\n" + "-"*80 + "\n")
    f.write(f"POI ПРИЗНАКИ ({len(poi_features)})\n")
    f.write("-"*80 + "\n")
    for feat in poi_features:
        if feat in feature_cols:
            f.write(f"  {feat}\n")

    f.write("\n" + "-"*80 + "\n")
    f.write(f"ПОГОДНЫЕ ПРИЗНАКИ ({len(weather_features)})\n")
    f.write("-"*80 + "\n")
    for feat in weather_features:
        if feat in feature_cols:
            f.write(f"  {feat}\n")

    f.write("\n" + "-"*80 + "\n")
    f.write(f"ТИПЫ ПРЕСТУПЛЕНИЙ ({len(crime_type_features)})\n")
    f.write("-"*80 + "\n")
    for feat in crime_type_features:
        if feat in feature_cols:
            f.write(f"  {feat}\n")

print("  4. FEATURE_LIST_WITH_LAGS.txt")

print("\n" + "="*80)
print("✓✓✓ ГОТОВО С ЛАГАМИ! ✓✓✓")
print("="*80)

print("\n📊 Теперь датасет ПОЛНОСТЬЮ соответствует рекомендациям:")
print("  ✅ Temporal validation")
print("  ✅ Spatial grid 300x300м")
print("  ✅ POI данные")
print("  ✅ Погодные данные")
print("  ✅ Лаговые признаки (ДОБАВЛЕНО!)")

print("\nИспользуйте файлы с _with_lags для обучения модели!")
