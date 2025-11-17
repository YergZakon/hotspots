"""
🚨 WEEKLY CRIME FORECASTING С ОБЪЯСНЕНИЯМИ 🚨

Использует обученную модель для:
1. Прогноза преступлений на следующую неделю
2. SHAP объяснений (ПОЧЕМУ предсказано преступление)
3. Экспорта в JSON/CSV/HTML карту

Использование:
    python weekly_forecast.py

Выходные файлы в forecast_output/:
    - forecast.json
    - forecast.csv
    - forecast_map.html
    - forecast_report.txt
"""

import pandas as pd
import numpy as np
import joblib
import shap
import json
import os
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

print("="*80)
print("🚨 WEEKLY CRIME FORECASTING PIPELINE 🚨")
print("="*80)


# ========== КОНФИГУРАЦИЯ ==========
CONFIG = {
    'model_path': 'crime_forecast_model.pkl',
    'metadata_path': 'model_metadata.json',
    'historical_data': 'FINAL_train_with_lags.csv',
    'top_n_hotspots': 20,
    'output_dir': 'forecast_output'
}


def load_model_and_metadata():
    """Загрузка модели и метаданных"""
    print("\n📦 Загрузка модели...")

    model = joblib.load(CONFIG['model_path'])

    with open(CONFIG['metadata_path'], 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    print(f"  ✓ Модель: {metadata['model_type']}")
    print(f"  ✓ Обучена: {metadata['training_date']}")
    print(f"  ✓ Train R²: {metadata['train_metrics']['r2']:.4f}")
    print(f"  ✓ Признаков: {metadata['n_features']}")

    return model, metadata


def prepare_forecast_data(metadata, weeks_ahead=1):
    """
    Подготовка данных для прогноза на N недель вперед

    Args:
        metadata: метаданные модели
        weeks_ahead: сколько недель вперед прогнозировать

    Returns:
        DataFrame для прогноза
    """
    print(f"\n📊 Подготовка данных для прогноза (+{weeks_ahead} неделя)...")

    # Загружаем исторические данные
    df = pd.read_csv(CONFIG['historical_data'])
    df['week_start'] = pd.to_datetime(df['week_start'])

    # Берем последнюю неделю как базу
    last_week = df['week_start'].max()
    last_week_data = df[df['week_start'] == last_week].copy()

    target_week = last_week + timedelta(weeks=weeks_ahead)

    print(f"  Последняя неделя: {last_week.date()}")
    print(f"  Целевая неделя:   {target_week.date()}")
    print(f"  Ячеек: {len(last_week_data):,}")

    # Создаем данные для целевой недели
    forecast_df = last_week_data.copy()
    forecast_df['week_start'] = target_week

    # Обновляем временные признаки
    forecast_df['year'] = target_week.year
    forecast_df['month'] = target_week.month
    forecast_df['week_of_year'] = target_week.isocalendar()[1]
    forecast_df['day_of_year'] = target_week.timetuple().tm_yday

    # Циклические признаки
    forecast_df['month_sin'] = np.sin(2 * np.pi * forecast_df['month'] / 12)
    forecast_df['month_cos'] = np.cos(2 * np.pi * forecast_df['month'] / 12)
    forecast_df['week_sin'] = np.sin(2 * np.pi * forecast_df['week_of_year'] / 52)
    forecast_df['week_cos'] = np.cos(2 * np.pi * forecast_df['week_of_year'] / 52)
    forecast_df['day_sin'] = np.sin(2 * np.pi * forecast_df['day_of_year'] / 365)
    forecast_df['day_cos'] = np.cos(2 * np.pi * forecast_df['day_of_year'] / 365)

    # Обновляем лаговые признаки
    # Текущие значения crime_count становятся "1 неделю назад"
    if 'crime_count_lag_1' in forecast_df.columns:
        forecast_df['crime_count_lag_1'] = last_week_data['crime_count'].values

    print("  ✓ Данные подготовлены")

    return forecast_df, target_week


def make_predictions(model, forecast_df, feature_names):
    """Выполнение прогноза"""
    print("\n🔮 Прогнозирование...")

    X = forecast_df[feature_names]
    predictions = model.predict(X)
    predictions = np.clip(predictions, 0, None)  # Не может быть отрицательных

    forecast_df['predicted_crimes'] = predictions
    forecast_df = forecast_df.sort_values('predicted_crimes', ascending=False)

    print(f"  ✓ Прогноз завершен")
    print(f"  Среднее: {predictions.mean():.2f} преступлений/ячейку")
    print(f"  Максимум: {predictions.max():.2f}")
    print(f"  Топ-1: {forecast_df.iloc[0]['cell_id']} → {predictions.max():.2f} преступлений")

    return forecast_df


def explain_predictions_shap(model, forecast_df, feature_names, top_n=20):
    """
    SHAP объяснения для топ-N самых опасных ячеек

    Args:
        model: обученная модель
        forecast_df: DataFrame с прогнозами
        feature_names: список имен признаков
        top_n: количество ячеек для анализа

    Returns:
        Список объяснений
    """
    print(f"\n🔍 SHAP Analysis для топ-{top_n} ячеек...")
    print("  (Это займет 2-3 минуты...)")

    # Топ-N ячеек
    top_cells = forecast_df.head(top_n).copy()
    X_top = top_cells[feature_names]

    # SHAP explainer
    print("  Создание SHAP explainer...")
    explainer = shap.TreeExplainer(model, feature_names=feature_names)

    print("  Вычисление SHAP values...")
    shap_values = explainer.shap_values(X_top)

    print("  Интерпретация...")

    explanations = []

    for idx, (_, row) in enumerate(top_cells.iterrows()):
        cell_id = row['cell_id']
        lat = row.get('cell_lat_center', 0)
        lon = row.get('cell_lon_center', 0)
        prediction = row['predicted_crimes']

        # SHAP для этой ячейки
        shap_row = shap_values[idx]
        feature_values = X_top.iloc[idx]

        # Топ-5 признаков по вкладу
        feature_df = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_row,
            'feature_value': feature_values.values
        })

        feature_df['abs_shap'] = feature_df['shap_value'].abs()
        top_features = feature_df.nlargest(5, 'abs_shap')

        # Интерпретация
        reasons = []
        for _, feat in top_features.iterrows():
            reason = interpret_feature(
                feat['feature'],
                feat['feature_value'],
                feat['shap_value']
            )
            reasons.append(reason)

        explanations.append({
            'rank': idx + 1,
            'cell_id': cell_id,
            'lat': float(lat),
            'lon': float(lon),
            'predicted_crimes': round(float(prediction), 2),
            'risk_level': get_risk_level(prediction),
            'reasons': reasons
        })

    print("  ✓ Объяснения созданы")

    return explanations


def interpret_feature(feature_name, feature_value, shap_value):
    """
    Преобразование технического признака в понятное объяснение

    Args:
        feature_name: название признака
        feature_value: значение
        shap_value: вклад в прогноз

    Returns:
        Словарь с объяснением
    """
    direction = "увеличивает" if shap_value > 0 else "снижает"
    impact = abs(shap_value)

    # POI признаки
    if 'poi_' in feature_name:
        poi_type = feature_name.replace('poi_', '').replace('_', ' ')

        if '_dist_' in feature_name:
            return {
                'type': 'POI',
                'message': f"📍 Близость к '{poi_type}' {direction} риск",
                'impact': round(float(impact), 3),
                'value': round(float(feature_value), 2),
                'direction': 'up' if shap_value > 0 else 'down'
            }
        elif '_density_' in feature_name:
            return {
                'type': 'POI',
                'message': f"📊 Плотность '{poi_type}' ({int(feature_value)} объектов) {direction} риск",
                'impact': round(float(impact), 3),
                'value': int(feature_value),
                'direction': 'up' if shap_value > 0 else 'down'
            }
        elif '_weighted_' in feature_name:
            return {
                'type': 'POI',
                'message': f"⚖️ Взвешенная плотность '{poi_type}' {direction} риск",
                'impact': round(float(impact), 3),
                'value': round(float(feature_value), 2),
                'direction': 'up' if shap_value > 0 else 'down'
            }

    # Лаговые признаки
    if 'lag_' in feature_name or 'rolling_' in feature_name or 'ema_' in feature_name:
        return {
            'type': 'Historical',
            'message': f"📅 Прошлая активность ({float(feature_value):.1f} преступлений) {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Типы преступлений
    if feature_name.startswith('crime_'):
        crime_type = feature_name.replace('crime_', '').replace('_', ' ')
        return {
            'type': 'CrimeType',
            'message': f"🚨 История '{crime_type}' ({int(feature_value)} случаев) {direction} риск",
            'impact': round(float(impact), 3),
            'value': int(feature_value),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Временные признаки
    if any(x in feature_name for x in ['month', 'week', 'day', 'sin', 'cos']):
        return {
            'type': 'Temporal',
            'message': f"🕐 Сезонный паттерн {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Погодные признаки
    if any(x in feature_name.lower() for x in ['temp', 'wind', 'precip', 'snow']):
        return {
            'type': 'Weather',
            'message': f"☁️ Погодные условия {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Прочее
    return {
        'type': 'Other',
        'message': f"➡️ {feature_name} {direction} риск",
        'impact': round(float(impact), 3),
        'value': round(float(feature_value), 2),
        'direction': 'up' if shap_value > 0 else 'down'
    }


def get_risk_level(prediction):
    """Определение уровня риска"""
    if prediction >= 5:
        return "🔴 ОЧЕНЬ ВЫСОКИЙ"
    elif prediction >= 3:
        return "🟠 ВЫСОКИЙ"
    elif prediction >= 2:
        return "🟡 СРЕДНИЙ"
    elif prediction >= 1:
        return "🟢 НИЗКИЙ"
    else:
        return "⚪ ОЧЕНЬ НИЗКИЙ"


def export_results(explanations, target_week):
    """Экспорт результатов в различные форматы"""
    print(f"\n💾 Экспорт результатов...")

    output_dir = CONFIG['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # 1. JSON для API
    json_path = f"{output_dir}/forecast.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'forecast_date': datetime.now().isoformat(),
            'target_week': target_week.isoformat(),
            'n_hotspots': len(explanations),
            'predictions': explanations
        }, f, ensure_ascii=False, indent=2)
    print(f"  ✓ JSON: {json_path}")

    # 2. CSV для Excel
    csv_data = []
    for exp in explanations:
        row = {
            'rank': exp['rank'],
            'cell_id': exp['cell_id'],
            'lat': exp['lat'],
            'lon': exp['lon'],
            'predicted_crimes': exp['predicted_crimes'],
            'risk_level': exp['risk_level']
        }

        # Топ-3 причины
        for i, reason in enumerate(exp['reasons'][:3], 1):
            row[f'reason_{i}'] = reason['message']
            row[f'reason_{i}_impact'] = reason['impact']

        csv_data.append(row)

    csv_df = pd.DataFrame(csv_data)
    csv_path = f"{output_dir}/forecast.csv"
    csv_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  ✓ CSV: {csv_path}")

    # 3. HTML карта
    create_html_map(explanations, f"{output_dir}/forecast_map.html")
    print(f"  ✓ HTML Map: {output_dir}/forecast_map.html")

    # 4. Текстовый отчет
    create_text_report(explanations, target_week, f"{output_dir}/forecast_report.txt")
    print(f"  ✓ Report: {output_dir}/forecast_report.txt")


def create_html_map(explanations, output_path):
    """Создание интерактивной HTML карты"""

    html = """<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Crime Forecast - Astana</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        body { margin: 0; padding: 0; font-family: Arial, sans-serif; }
        #map { height: 100vh; width: 100%; }
        .legend {
            background: white;
            padding: 15px;
            border-radius: 5px;
            box-shadow: 0 0 15px rgba(0,0,0,0.2);
        }
        .legend h4 { margin: 0 0 10px 0; font-size: 16px; }
        .legend-item { margin: 5px 0; font-size: 14px; }
    </style>
</head>
<body>
    <div id="map"></div>
    <script>
        var map = L.map('map').setView([51.1605, 71.4704], 11);

        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '© OpenStreetMap contributors',
            maxZoom: 18
        }).addTo(map);

        var forecasts = """ + json.dumps(explanations, ensure_ascii=False) + """;

        function getColor(crimes) {
            if (crimes >= 5) return '#8B0000';
            if (crimes >= 3) return '#DC143C';
            if (crimes >= 2) return '#FF8C00';
            if (crimes >= 1) return '#FFD700';
            return '#90EE90';
        }

        forecasts.forEach(function(fc) {
            var color = getColor(fc.predicted_crimes);
            var radius = Math.min(fc.predicted_crimes * 50 + 100, 500);

            var circle = L.circle([fc.lat, fc.lon], {
                color: color,
                fillColor: color,
                fillOpacity: 0.6,
                radius: radius
            }).addTo(map);

            var popup = '<div style="min-width: 320px;">';
            popup += '<h3 style="margin-top:0;">' + fc.risk_level + '</h3>';
            popup += '<p><strong>Прогноз:</strong> ' + fc.predicted_crimes + ' преступлений</p>';
            popup += '<p><strong>Ячейка:</strong> ' + fc.cell_id + '</p>';
            popup += '<hr style="margin: 10px 0;">';
            popup += '<p><strong>Почему эта зона опасна:</strong></p>';
            popup += '<ol style="margin: 5px 0; padding-left: 20px;">';

            fc.reasons.slice(0, 3).forEach(function(r) {
                var arrow = r.direction === 'up' ? '⬆️' : '⬇️';
                popup += '<li style="margin: 5px 0;">' + arrow + ' ' + r.message;
                popup += '<br><small>Вклад: ' + r.impact.toFixed(3) + '</small></li>';
            });

            popup += '</ol></div>';
            circle.bindPopup(popup);
        });

        var legend = L.control({position: 'bottomright'});
        legend.onAdd = function(map) {
            var div = L.DomUtil.create('div', 'legend');
            div.innerHTML = '<h4>🚨 Уровень риска</h4>';
            div.innerHTML += '<div class="legend-item"><span style="color:#8B0000;">●</span> Очень высокий (≥5)</div>';
            div.innerHTML += '<div class="legend-item"><span style="color:#DC143C;">●</span> Высокий (3-5)</div>';
            div.innerHTML += '<div class="legend-item"><span style="color:#FF8C00;">●</span> Средний (2-3)</div>';
            div.innerHTML += '<div class="legend-item"><span style="color:#FFD700;">●</span> Низкий (1-2)</div>';
            div.innerHTML += '<div class="legend-item"><span style="color:#90EE90;">●</span> Очень низкий (<1)</div>';
            return div;
        };
        legend.addTo(map);
    </script>
</body>
</html>"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)


def create_text_report(explanations, target_week, output_path):
    """Создание текстового отчета"""

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("🚨 WEEKLY CRIME FORECAST REPORT - ASTANA\n")
        f.write("="*80 + "\n\n")
        f.write(f"Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Целевая неделя: {target_week.date()}\n")
        f.write(f"Количество hot spots: {len(explanations)}\n\n")

        f.write("="*80 + "\n")
        f.write(f"ТОП-{len(explanations)} ОПАСНЫХ ЗОН\n")
        f.write("="*80 + "\n\n")

        for exp in explanations:
            f.write(f"#{exp['rank']}. {exp['risk_level']} - Ячейка {exp['cell_id']}\n")
            f.write(f"{'   '}Координаты: {exp['lat']:.6f}, {exp['lon']:.6f}\n")
            f.write(f"{'   '}Прогноз: {exp['predicted_crimes']:.2f} преступлений\n\n")
            f.write("   ПОЧЕМУ ЭТА ЗОНА ОПАСНА:\n")

            for i, reason in enumerate(exp['reasons'], 1):
                arrow = "⬆" if reason['direction'] == 'up' else "⬇"
                f.write(f"   {i}. {arrow} {reason['message']}\n")
                f.write(f"      Вклад в прогноз: {reason['impact']:.3f}\n")
                f.write(f"      Значение признака: {reason['value']}\n")

            f.write("\n" + "-"*80 + "\n\n")


def print_summary(explanations):
    """Вывод примеров прогнозов"""
    print("\n" + "="*80)
    print("📊 ПРИМЕРЫ ПРОГНОЗОВ С ОБЪЯСНЕНИЯМИ")
    print("="*80)

    for exp in explanations[:3]:
        print(f"\n#{exp['rank']}. {exp['risk_level']}")
        print(f"   Ячейка: {exp['cell_id']}")
        print(f"   Координаты: {exp['lat']:.6f}, {exp['lon']:.6f}")
        print(f"   Прогноз: {exp['predicted_crimes']:.2f} преступлений\n")
        print("   ПОЧЕМУ ЭТА ЗОНА ОПАСНА:")

        for i, reason in enumerate(exp['reasons'], 1):
            arrow = "⬆" if reason['direction'] == 'up' else "⬇"
            print(f"   {i}. {arrow} {reason['message']}")
            print(f"      Вклад: {reason['impact']:.3f}")


def main():
    """Основная функция"""

    # 1. Загрузка модели
    model, metadata = load_model_and_metadata()

    # 2. Подготовка данных
    forecast_df, target_week = prepare_forecast_data(metadata, weeks_ahead=1)

    # 3. Прогноз
    forecast_df = make_predictions(model, forecast_df, metadata['feature_names'])

    # 4. SHAP объяснения
    explanations = explain_predictions_shap(
        model,
        forecast_df,
        metadata['feature_names'],
        top_n=CONFIG['top_n_hotspots']
    )

    # 5. Экспорт
    export_results(explanations, target_week)

    # 6. Вывод примеров
    print_summary(explanations)

    # Финальная информация
    print("\n" + "="*80)
    print("✓✓✓ FORECASTING ЗАВЕРШЕН! ✓✓✓")
    print("="*80)

    print(f"\nСозданные файлы в {CONFIG['output_dir']}/:")
    print("  📄 forecast.json - для API интеграции")
    print("  📊 forecast.csv - для Excel")
    print("  🗺️  forecast_map.html - интерактивная карта")
    print("  📝 forecast_report.txt - текстовый отчет")

    print(f"\n💡 Для просмотра карты:")
    print(f"   Откройте файл {CONFIG['output_dir']}/forecast_map.html в браузере")

    print(f"\n📈 Статистика прогноза:")
    total_predicted = sum(exp['predicted_crimes'] for exp in explanations)
    print(f"   Топ-{CONFIG['top_n_hotspots']} ячеек:")
    print(f"   Прогноз: {total_predicted:.1f} преступлений")
    print(f"   Среднее: {total_predicted / CONFIG['top_n_hotspots']:.2f} преступлений/ячейку")


if __name__ == "__main__":
    main()
