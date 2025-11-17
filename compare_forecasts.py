"""
🔍 Сравнение прогнозов для разных месяцев
Проверяем, отличаются ли прогнозы для апреля и ноября
"""

import pandas as pd
import numpy as np
from datetime import datetime
import joblib

print("="*80)
print("🔍 СРАВНЕНИЕ ПРОГНОЗОВ: АПРЕЛЬ vs НОЯБРЬ")
print("="*80)

# ========== ЗАГРУЗКА ==========
print("\n📦 Загрузка модели и данных...")
model = joblib.load('crime_forecast_model.pkl')
train_df = pd.read_csv('FINAL_train_with_lags.csv')
train_df['week_start'] = pd.to_datetime(train_df['week_start'])

feature_names = [
    "crime_кража", "crime_нанесение_телесных_повреждений", "crime_нарушение_тишины",
    "crime_открытое_хищение", "crime_повреждение_имущества",
    "crime_приставание_в_общественных_местах",
    "crime_распитие_спиртных_напитков_в_общественном_месте",
    "crime_убийство", "crime_угон", "crime_хулиганства",
    "year", "month_x", "week_of_year", "quarter", "month_sin", "month_cos",
    "week_sin", "week_cos", "crime_count_lag_1", "crime_count_rolling_mean_1",
    "crime_count_rolling_std_1", "crime_count_lag_2", "crime_count_rolling_mean_2",
    "crime_count_rolling_std_2", "crime_count_lag_4", "crime_count_rolling_mean_4",
    "crime_count_rolling_std_4", "crime_count_lag_8", "crime_count_rolling_mean_8",
    "crime_count_rolling_std_8", "crime_count_ema_4",
    "poi_bars_nightclubs_count", "poi_restaurants_cafes_count", "poi_fast_food_count",
    "poi_transport_stations_count", "poi_banks_atm_count", "poi_shopping_malls_count",
    "poi_supermarkets_count", "poi_entertainment_count", "poi_hotels_count",
    "poi_schools_count", "poi_other_count",
    "poi_bars_nightclubs_dist_1", "poi_bars_nightclubs_dist_2", "poi_bars_nightclubs_dist_3",
    "poi_transport_stations_dist_1", "poi_transport_stations_dist_2", "poi_transport_stations_dist_3",
    "poi_banks_atm_dist_1", "poi_banks_atm_dist_2", "poi_banks_atm_dist_3",
    "poi_entertainment_dist_1", "poi_entertainment_dist_2", "poi_entertainment_dist_3",
    "poi_bars_nightclubs_weighted", "poi_restaurants_cafes_weighted", "poi_fast_food_weighted",
    "poi_transport_stations_weighted", "poi_banks_atm_weighted", "poi_shopping_malls_weighted",
    "poi_supermarkets_weighted", "poi_entertainment_weighted", "poi_hotels_weighted",
    "poi_schools_weighted", "poi_other_weighted",
    "month_y", "day_of_year", "temp_mean", "temp_range", "precipitation_monthly",
    "precipitation_weekly", "has_snow", "wind_speed_mean", "is_extreme_cold",
    "is_extreme_heat", "season", "season_sin", "season_cos", "comfort_index"
]

print(f"✓ Модель загружена")
print(f"✓ Данные: {len(train_df):,} записей")

# ========== ФУНКЦИЯ ПОДГОТОВКИ ==========
def prepare_forecast_simple(df, target_month, feature_names):
    """Упрощенная версия для сравнения"""

    # Берем медианные значения для этого месяца из истории
    same_month_data = df[df['month_x'] == target_month]

    if len(same_month_data) > 0:
        # ВАЖНО: используем MEAN, не MEDIAN!
        # Данные разрежены (sparse), медиана дает 0 для большинства ячеек
        forecast_df = same_month_data.groupby('cell_id').mean(numeric_only=True).reset_index()
    else:
        # Fallback
        last_week = df['week_start'].max()
        forecast_df = df[df['week_start'] == last_week].copy()

    # Обновляем временные признаки
    forecast_df['month_x'] = target_month
    forecast_df['month_y'] = target_month
    forecast_df['year'] = 2025

    # Месячная погода для Астаны
    monthly_weather = {
        1:  {'temp': -14, 'range': 8, 'precip_m': 18, 'precip_w': 4, 'snow': 1, 'wind': 4.5, 'cold': 1, 'heat': 0, 'season': 0},
        2:  {'temp': -13, 'range': 9, 'precip_m': 15, 'precip_w': 3, 'snow': 1, 'wind': 4.8, 'cold': 1, 'heat': 0, 'season': 0},
        3:  {'temp': -2,  'range': 11, 'precip_m': 22, 'precip_w': 5, 'snow': 0, 'wind': 5.0, 'cold': 0, 'heat': 0, 'season': 1},
        4:  {'temp': 10,  'range': 13, 'precip_m': 30, 'precip_w': 7, 'snow': 0, 'wind': 4.8, 'cold': 0, 'heat': 0, 'season': 1},
        5:  {'temp': 17,  'range': 12, 'precip_m': 35, 'precip_w': 8, 'snow': 0, 'wind': 4.5, 'cold': 0, 'heat': 0, 'season': 1},
        6:  {'temp': 22,  'range': 11, 'precip_m': 42, 'precip_w': 10, 'snow': 0, 'wind': 4.2, 'cold': 0, 'heat': 0, 'season': 2},
        7:  {'temp': 24,  'range': 10, 'precip_m': 38, 'precip_w': 9, 'snow': 0, 'wind': 4.0, 'cold': 0, 'heat': 1, 'season': 2},
        8:  {'temp': 22,  'range': 11, 'precip_m': 32, 'precip_w': 7, 'snow': 0, 'wind': 4.0, 'cold': 0, 'heat': 0, 'season': 2},
        9:  {'temp': 15,  'range': 12, 'precip_m': 25, 'precip_w': 6, 'snow': 0, 'wind': 4.3, 'cold': 0, 'heat': 0, 'season': 3},
        10: {'temp': 5,   'range': 10, 'precip_m': 28, 'precip_w': 6, 'snow': 0, 'wind': 4.5, 'cold': 0, 'heat': 0, 'season': 3},
        11: {'temp': -4,  'range': 8, 'precip_m': 25, 'precip_w': 6, 'snow': 1, 'wind': 4.8, 'cold': 0, 'heat': 0, 'season': 3},
        12: {'temp': -11, 'range': 7, 'precip_m': 20, 'precip_w': 5, 'snow': 1, 'wind': 4.6, 'cold': 1, 'heat': 0, 'season': 0},
    }

    weather = monthly_weather[target_month]

    forecast_df['temp_mean'] = weather['temp']
    forecast_df['temp_range'] = weather['range']
    forecast_df['precipitation_monthly'] = weather['precip_m']
    forecast_df['precipitation_weekly'] = weather['precip_w']
    forecast_df['has_snow'] = weather['snow']
    forecast_df['wind_speed_mean'] = weather['wind']
    forecast_df['is_extreme_cold'] = weather['cold']
    forecast_df['is_extreme_heat'] = weather['heat']
    forecast_df['season'] = weather['season']

    # Циклические признаки
    forecast_df['month_sin'] = np.sin(2 * np.pi * target_month / 12)
    forecast_df['month_cos'] = np.cos(2 * np.pi * target_month / 12)
    forecast_df['season_sin'] = np.sin(2 * np.pi * weather['season'] / 4)
    forecast_df['season_cos'] = np.cos(2 * np.pi * weather['season'] / 4)

    # Индекс комфорта (упрощенный)
    forecast_df['comfort_index'] = (
        (forecast_df['temp_mean'] - 20) ** 2 / 100 +
        forecast_df['wind_speed_mean'] / 10 +
        forecast_df['precipitation_weekly'] / 20
    )

    return forecast_df[feature_names]

# ========== ПРОГНОЗ ДЛЯ АПРЕЛЯ ==========
print("\n" + "="*80)
print("📊 ПРОГНОЗ ДЛЯ АПРЕЛЯ 2025")
print("="*80)

april_data = prepare_forecast_simple(train_df, target_month=4, feature_names=feature_names)
april_pred = model.predict(april_data)

print(f"\nСтатистика прогноза:")
print(f"  Среднее:  {april_pred.mean():.4f}")
print(f"  Медиана:  {np.median(april_pred):.4f}")
print(f"  Мин:      {april_pred.min():.4f}")
print(f"  Макс:     {april_pred.max():.4f}")
print(f"  Std:      {april_pred.std():.4f}")

# Топ-10 ячеек
april_df = train_df.groupby('cell_id').first().reset_index()[['cell_id']]
april_df['prediction'] = april_pred
april_top10 = april_df.nlargest(10, 'prediction')

print(f"\nТоп-10 ячеек:")
for i, row in enumerate(april_top10.itertuples(), 1):
    print(f"  {i:2d}. cell_id={row.cell_id} → {row.prediction:.4f}")

# ========== ПРОГНОЗ ДЛЯ НОЯБРЯ ==========
print("\n" + "="*80)
print("📊 ПРОГНОЗ ДЛЯ НОЯБРЯ 2025")
print("="*80)

november_data = prepare_forecast_simple(train_df, target_month=11, feature_names=feature_names)
november_pred = model.predict(november_data)

print(f"\nСтатистика прогноза:")
print(f"  Среднее:  {november_pred.mean():.4f}")
print(f"  Медиана:  {np.median(november_pred):.4f}")
print(f"  Мин:      {november_pred.min():.4f}")
print(f"  Макс:     {november_pred.max():.4f}")
print(f"  Std:      {november_pred.std():.4f}")

# Топ-10 ячеек
november_df = train_df.groupby('cell_id').first().reset_index()[['cell_id']]
november_df['prediction'] = november_pred
november_top10 = november_df.nlargest(10, 'prediction')

print(f"\nТоп-10 ячеек:")
for i, row in enumerate(november_top10.itertuples(), 1):
    print(f"  {i:2d}. cell_id={row.cell_id} → {row.prediction:.4f}")

# ========== СРАВНЕНИЕ ==========
print("\n" + "="*80)
print("🔍 СРАВНЕНИЕ")
print("="*80)

diff_mean = april_pred.mean() - november_pred.mean()
diff_pct = (diff_mean / november_pred.mean() * 100) if november_pred.mean() != 0 else 0

print(f"\nРазница в средних прогнозах:")
print(f"  Апрель:  {april_pred.mean():.4f}")
print(f"  Ноябрь:  {november_pred.mean():.4f}")
print(f"  Разница: {diff_mean:+.4f} ({diff_pct:+.1f}%)")

# Проверка совпадения топ-10
april_top_ids = set(april_top10['cell_id'].tolist())
november_top_ids = set(november_top10['cell_id'].tolist())
overlap = april_top_ids & november_top_ids

print(f"\nСовпадение топ-10 ячеек:")
print(f"  Одинаковых: {len(overlap)}/10 ({len(overlap)*10}%)")
print(f"  Разных:     {10 - len(overlap)}/10")

# Корреляция прогнозов
correlation = np.corrcoef(april_pred, november_pred)[0, 1]
print(f"\nКорреляция прогнозов: {correlation:.4f}")

# ========== ВЫВОД ==========
print("\n" + "="*80)
print("💡 ВЫВОД")
print("="*80)

if abs(diff_pct) < 5 and len(overlap) >= 9:
    print("\n❌ ПРОБЛЕМА: Прогнозы практически ОДИНАКОВЫЕ!")
    print("   → Модель не учитывает сезонность")
    print("   → Нужно проверить prepare_forecast_data()")
elif abs(diff_pct) < 10 and len(overlap) >= 7:
    print("\n⚠️ ВНИМАНИЕ: Прогнозы СЛИШКОМ ПОХОЖИЕ")
    print("   → Небольшая сезонная вариация")
    print("   → Возможно, POI слишком доминируют")
else:
    print("\n✅ ХОРОШО: Прогнозы ОТЛИЧАЮТСЯ")
    print(f"   → Разница в средних: {abs(diff_pct):.1f}%")
    print(f"   → Разные топ-ячейки: {10-len(overlap)}/10")
    print("   → Модель учитывает сезонность!")

print("\n" + "="*80)
print("✅ АНАЛИЗ ЗАВЕРШЕН")
print("="*80)
