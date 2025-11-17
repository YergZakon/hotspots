"""
Создание финального датасета с правильным temporal split
"""

import pandas as pd
import numpy as np

print("="*80)
print("СОЗДАНИЕ ФИНАЛЬНОГО ДАТАСЕТА")
print("="*80)

# Загружаем данные
print("\nЗагрузка данных...")
df = pd.read_csv('FINAL_data_with_all_features.csv')
print(f"Загружено: {len(df):,} записей")
print(f"Признаков: {len(df.columns)}")

# Преобразуем дату
df['week_start'] = pd.to_datetime(df['week_start'])

# Проверяем лаговые признаки
lag_cols = [c for c in df.columns if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
print(f"\nЛаговые признаки: {len(lag_cols)}")
if len(lag_cols) > 0:
    print("Примеры:", lag_cols[:5])
    # Проверяем сколько NaN
    nan_count = df[lag_cols].isna().any(axis=1).sum()
    print(f"Строк с NaN в лагах: {nan_count:,} ({nan_count/len(df)*100:.1f}%)")
else:
    print("⚠ Лаговые признаки не найдены!")
    print("Датасет будет содержать только базовые и POI/погодные признаки")

# Temporal split
print("\n" + "="*80)
print("TEMPORAL SPLIT")
print("="*80)

cutoff_date = df['week_start'].max() - pd.Timedelta(weeks=4)
print(f"Cutoff date: {cutoff_date}")

train_df = df[df['week_start'] < cutoff_date].copy()
test_df = df[df['week_start'] >= cutoff_date].copy()

print(f"\nДо удаления NaN:")
print(f"  Train: {len(train_df):,} записей")
print(f"  Test:  {len(test_df):,} записей")

# Удаляем NaN только если есть лаговые признаки
if len(lag_cols) > 0:
    print("\nУдаление строк с NaN в лаговых признаках...")
    train_df = train_df.dropna(subset=lag_cols)
    test_df = test_df.dropna(subset=lag_cols)

print(f"\nПосле удаления NaN:")
print(f"  Train: {len(train_df):,} записей")
print(f"  Test:  {len(test_df):,} записей")

# Если все еще 0, значит проблема в лагах - удаляем их
if len(train_df) == 0:
    print("\n⚠ ВНИМАНИЕ: Все записи имеют NaN в лагах!")
    print("Убираем лаговые признаки из датасета...")

    # Убираем лаговые колонки
    cols_to_keep = [c for c in df.columns if not any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
    train_df = df[df['week_start'] < cutoff_date][cols_to_keep].copy()
    test_df = df[df['week_start'] >= cutoff_date][cols_to_keep].copy()

    print(f"\nБез лаговых признаков:")
    print(f"  Train: {len(train_df):,} записей")
    print(f"  Test:  {len(test_df):,} записей")
    print(f"  Признаков: {len(cols_to_keep)}")

# Статистика
print("\n" + "="*80)
print("СТАТИСТИКА ДАТАСЕТА")
print("="*80)

print(f"\nПериоды:")
print(f"  Train: {train_df['week_start'].min()} - {train_df['week_start'].max()}")
print(f"  Test:  {test_df['week_start'].min()} - {test_df['week_start'].max()}")

print(f"\nУникальных ячеек:")
print(f"  Train: {train_df['cell_id'].nunique():,}")
print(f"  Test:  {test_df['cell_id'].nunique():,}")

print(f"\nЦелевая переменная (crime_count):")
print(f"  Train среднее: {train_df['crime_count'].mean():.2f}")
print(f"  Train медиана: {train_df['crime_count'].median():.2f}")
print(f"  Train макс:    {train_df['crime_count'].max():.0f}")
print(f"  Test среднее:  {test_df['crime_count'].mean():.2f}")

# Группы признаков
all_cols = list(train_df.columns)
temporal_features = [c for c in all_cols if any(x in c for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter', 'season'])]
poi_features = [c for c in all_cols if 'poi_' in c]
weather_features = [c for c in all_cols if any(x in c.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort'])]
crime_type_features = [c for c in all_cols if c.startswith('crime_') and c != 'crime_count']

print(f"\nГруппы признаков:")
print(f"  Временные:      {len(temporal_features)}")
print(f"  POI:            {len(poi_features)}")
print(f"  Погодные:       {len(weather_features)}")
print(f"  Типы преступл.: {len(crime_type_features)}")
print(f"  Всего:          {len(all_cols)}")

# Сохранение
print("\n" + "="*80)
print("СОХРАНЕНИЕ ФАЙЛОВ")
print("="*80)

train_df.to_csv('FINAL_train.csv', index=False)
test_df.to_csv('FINAL_test.csv', index=False)
df.to_csv('FINAL_full.csv', index=False)

print("\n✓ Созданные файлы:")
print("  1. FINAL_train.csv")
print("  2. FINAL_test.csv")
print("  3. FINAL_full.csv")

# Создаем список признаков для модели
feature_cols = [c for c in all_cols if c not in [
    'cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center'
]]

with open('FEATURE_LIST.txt', 'w', encoding='utf-8') as f:
    f.write("="*80 + "\n")
    f.write("СПИСОК ПРИЗНАКОВ ДЛЯ МОДЕЛИ ПРОГНОЗИРОВАНИЯ ПРЕСТУПНОСТИ\n")
    f.write("="*80 + "\n\n")
    f.write(f"Всего признаков: {len(feature_cols)}\n\n")

    f.write("-"*80 + "\n")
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

print("  4. FEATURE_LIST.txt")

print("\n" + "="*80)
print("✓✓✓ ГОТОВО! ✓✓✓")
print("="*80)

print("\nСледующие шаги:")
print("  1. Обучите baseline модель Random Forest")
print("  2. Оцените PAI метрику (Prediction Accuracy Index)")
print("  3. Проведите анализ важности признаков")
print("  4. См. рекомендации/improved_rf_model.py для примера")
