"""
Тест: проверяем что прогнозы для разных недель внутри месяца ОТЛИЧАЮТСЯ
"""

import pandas as pd
import numpy as np
from datetime import datetime
import joblib

print("="*80)
print("🧪 ТЕСТ: РАЗЛИЧИЕ ПРОГНОЗОВ ДЛЯ РАЗНЫХ НЕДЕЛЬ")
print("="*80)

# Загрузка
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

print(f"✓ Данные загружены: {len(train_df):,} записей")

# ========== ФУНКЦИЯ С НОВОЙ ЛОГИКОЙ ==========
def prepare_forecast_by_week(df, target_date, feature_names):
    """Подготовка с учетом недели года"""

    target_week_ts = pd.Timestamp(target_date)
    target_week_of_year = target_week_ts.isocalendar()[1]
    target_month = target_week_ts.month

    # Ищем ту же неделю года из истории
    same_week_data = df[df['week_of_year'] == target_week_of_year]

    if len(same_week_data) > 50:
        base_data = same_week_data.groupby('cell_id').mean(numeric_only=True).reset_index()
        source = f"неделя {target_week_of_year} (из {len(same_week_data):,} записей)"
    else:
        # Fallback: месяц
        same_month_data = df[df['month_x'] == target_month]
        if len(same_month_data) > 0:
            base_data = same_month_data.groupby('cell_id').mean(numeric_only=True).reset_index()
            source = f"месяц {target_month} (из {len(same_month_data):,} записей)"
        else:
            last_week = df['week_start'].max()
            base_data = df[df['week_start'] == last_week].copy()
            source = "последняя неделя (fallback)"

    # Обновляем временные признаки
    base_data['year'] = 2025
    base_data['month_x'] = target_month
    base_data['month_y'] = target_month
    base_data['week_of_year'] = target_week_of_year

    # Циклические
    base_data['month_sin'] = np.sin(2 * np.pi * target_month / 12)
    base_data['month_cos'] = np.cos(2 * np.pi * target_month / 12)
    base_data['week_sin'] = np.sin(2 * np.pi * target_week_of_year / 52)
    base_data['week_cos'] = np.cos(2 * np.pi * target_week_of_year / 52)

    # Погода для декабря
    monthly_weather = {12: {'temp': -11, 'range': 7, 'precip_m': 20, 'precip_w': 5, 'snow': 1, 'wind': 4.6, 'cold': 1, 'heat': 0, 'season': 0}}
    weather = monthly_weather[target_month]

    base_data['temp_mean'] = weather['temp']
    base_data['temp_range'] = weather['range']
    base_data['precipitation_monthly'] = weather['precip_m']
    base_data['precipitation_weekly'] = weather['precip_w']
    base_data['has_snow'] = weather['snow']
    base_data['wind_speed_mean'] = weather['wind']
    base_data['is_extreme_cold'] = weather['cold']
    base_data['is_extreme_heat'] = weather['heat']
    base_data['season'] = weather['season']
    base_data['season_sin'] = np.sin(2 * np.pi * weather['season'] / 4)
    base_data['season_cos'] = np.cos(2 * np.pi * weather['season'] / 4)

    # Comfort index
    base_data['comfort_index'] = (
        (base_data['temp_mean'] - 20) ** 2 / 100 +
        base_data['wind_speed_mean'] / 10 +
        base_data['precipitation_weekly'] / 20
    )

    return base_data[feature_names], source

# ========== ТЕСТ 1: 1 ДЕКАБРЯ vs 8 ДЕКАБРЯ ==========
print("\n" + "="*80)
print("📅 ТЕСТ 1: 1 ДЕКАБРЯ vs 8 ДЕКАБРЯ 2025")
print("="*80)

date1 = '2025-12-01'
date2 = '2025-12-08'

week1 = pd.Timestamp(date1).isocalendar()[1]
week2 = pd.Timestamp(date2).isocalendar()[1]

print(f"\n{date1} → неделя года: {week1}")
print(f"{date2} → неделя года: {week2}")

data1, source1 = prepare_forecast_by_week(train_df, date1, feature_names)
data2, source2 = prepare_forecast_by_week(train_df, date2, feature_names)

print(f"\nИсточник данных для {date1}: {source1}")
print(f"Источник данных для {date2}: {source2}")

pred1 = model.predict(data1)
pred2 = model.predict(data2)

print(f"\nПрогноз для {date1}:")
print(f"  Среднее: {pred1.mean():.4f}, Макс: {pred1.max():.4f}")

print(f"\nПрогноз для {date2}:")
print(f"  Среднее: {pred2.mean():.4f}, Макс: {pred2.max():.4f}")

diff_pct = abs(pred1.mean() - pred2.mean()) / pred1.mean() * 100
print(f"\nРазница: {diff_pct:.2f}%")

# Топ-10 сравнение
df1 = train_df.groupby('cell_id').first().reset_index()[['cell_id']]
df1['pred'] = pred1
top10_1 = set(df1.nlargest(10, 'pred')['cell_id'].tolist())

df2 = train_df.groupby('cell_id').first().reset_index()[['cell_id']]
df2['pred'] = pred2
top10_2 = set(df2.nlargest(10, 'pred')['cell_id'].tolist())

overlap = top10_1 & top10_2
print(f"Совпадение топ-10: {len(overlap)}/10")

# ========== ВЫВОД ==========
print("\n" + "="*80)
print("💡 РЕЗУЛЬТАТ")
print("="*80)

if diff_pct < 1 and len(overlap) >= 9:
    print("\n❌ ПРОВАЛ: Прогнозы ОДИНАКОВЫЕ!")
    print(f"   Разница всего {diff_pct:.2f}%, топ-10 совпадает на {len(overlap)*10}%")
    print("   → Модель не учитывает недели внутри месяца")
elif diff_pct < 5 and len(overlap) >= 7:
    print("\n⚠️ ЧАСТИЧНЫЙ УСПЕХ: Есть небольшая разница")
    print(f"   Разница {diff_pct:.2f}%, топ-10 совпадает на {len(overlap)*10}%")
else:
    print("\n✅ УСПЕХ: Прогнозы РАЗЛИЧАЮТСЯ!")
    print(f"   Разница {diff_pct:.2f}%")
    print(f"   Топ-10 совпадает на {len(overlap)*10}% (разных: {10-len(overlap)})")
    print("   → Модель учитывает недельную вариацию!")

print("\n" + "="*80)
