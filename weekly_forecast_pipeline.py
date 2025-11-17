"""
🚨 WEEKLY CRIME FORECASTING PIPELINE 🚨
Система для еженедельного прогнозирования преступлений с объяснениями

Возможности:
1. Прогноз на следующую неделю для всех ячеек
2. Объяснения через SHAP values (почему эта ячейка опасна)
3. Рейтинг топ-N самых опасных зон
4. Экспорт в JSON/CSV для интеграции с системами МВД
5. Визуализация на карте (HTML)
"""

import pandas as pd
import numpy as np
import joblib
import shap
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("🚨 WEEKLY CRIME FORECASTING PIPELINE 🚨")
print("="*80)


class CrimeForecastPipeline:
    """Pipeline для прогнозирования преступлений с объяснениями"""

    def __init__(self, model_path='best_rf_model.pkl'):
        """
        Инициализация pipeline

        Args:
            model_path: путь к обученной модели (Random Forest или LightGBM)
        """
        print(f"\n📦 Загрузка модели из {model_path}...")
        self.model = joblib.load(model_path)
        self.feature_names = None
        self.explainer = None

    def prepare_forecast_data(self, historical_data_path, target_week=None):
        """
        Подготовка данных для прогноза

        Args:
            historical_data_path: путь к историческим данным
            target_week: неделя для прогноза (None = следующая неделя)

        Returns:
            DataFrame готовый для прогноза
        """
        print(f"\n📊 Загрузка исторических данных...")
        df = pd.read_csv(historical_data_path)
        df['week_start'] = pd.to_datetime(df['week_start'])

        # Определяем целевую неделю
        if target_week is None:
            target_week = df['week_start'].max() + timedelta(weeks=1)

        print(f"  Последняя неделя в данных: {df['week_start'].max()}")
        print(f"  Целевая неделя прогноза:   {target_week}")

        # Создаем записи для всех ячеек на целевую неделю
        unique_cells = df['cell_id'].unique()
        print(f"  Уникальных ячеек: {len(unique_cells):,}")

        # Берем последние данные для каждой ячейки как базу
        latest_data = df[df['week_start'] == df['week_start'].max()].copy()

        # Обновляем временные признаки на целевую неделю
        forecast_df = latest_data.copy()
        forecast_df['week_start'] = target_week

        # Обновляем циклические временные признаки
        forecast_df['year'] = target_week.year
        forecast_df['month'] = target_week.month
        forecast_df['week_of_year'] = target_week.isocalendar()[1]
        forecast_df['day_of_year'] = target_week.timetuple().tm_yday

        # Циклические encoding
        forecast_df['month_sin'] = np.sin(2 * np.pi * forecast_df['month'] / 12)
        forecast_df['month_cos'] = np.cos(2 * np.pi * forecast_df['month'] / 12)
        forecast_df['week_sin'] = np.sin(2 * np.pi * forecast_df['week_of_year'] / 52)
        forecast_df['week_cos'] = np.cos(2 * np.pi * forecast_df['week_of_year'] / 52)
        forecast_df['day_sin'] = np.sin(2 * np.pi * forecast_df['day_of_year'] / 365)
        forecast_df['day_cos'] = np.cos(2 * np.pi * forecast_df['day_of_year'] / 365)

        # Обновляем лаговые признаки
        # Берем текущие значения как "lag 1 week ago"
        if 'crime_count_lag_1' in forecast_df.columns:
            forecast_df['crime_count_lag_1'] = latest_data['crime_count'].values

        print(f"\n✓ Подготовлено {len(forecast_df):,} записей для прогноза")

        return forecast_df

    def predict(self, forecast_df):
        """
        Прогноз преступлений

        Args:
            forecast_df: подготовленный DataFrame

        Returns:
            DataFrame с прогнозами
        """
        print(f"\n🔮 Прогнозирование...")

        # Определяем признаки для модели
        exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
        feature_cols = [c for c in forecast_df.columns if c not in exclude_cols]

        self.feature_names = feature_cols
        X = forecast_df[feature_cols]

        # Прогноз
        predictions = self.model.predict(X)

        # Добавляем прогнозы
        forecast_df['predicted_crime_count'] = predictions
        forecast_df['predicted_crime_count'] = forecast_df['predicted_crime_count'].clip(lower=0)

        # Сортируем по убыванию риска
        forecast_df = forecast_df.sort_values('predicted_crime_count', ascending=False)

        print(f"  ✓ Прогноз завершен")
        print(f"  Среднее: {predictions.mean():.2f} преступлений/ячейку")
        print(f"  Максимум: {predictions.max():.2f}")
        print(f"  Топ-1 ячейка: {forecast_df.iloc[0]['cell_id']} ({predictions.max():.2f} преступлений)")

        return forecast_df

    def explain_predictions(self, forecast_df, top_n=20):
        """
        Объяснение прогнозов через SHAP values

        Args:
            forecast_df: DataFrame с прогнозами
            top_n: количество топ-опасных ячеек для анализа

        Returns:
            DataFrame с SHAP объяснениями
        """
        print(f"\n🔍 SHAP Analysis для топ-{top_n} ячеек...")
        print("  (Это займет несколько минут...)")

        # Берем топ-N ячеек
        top_cells = forecast_df.head(top_n).copy()
        X_top = top_cells[self.feature_names]

        # Создаем SHAP explainer
        # Для Random Forest используем TreeExplainer (быстрый)
        print("  Создание SHAP explainer...")

        if hasattr(self.model, 'estimators_'):  # Random Forest
            # Используем sample для ускорения (100 деревьев вместо всех)
            sample_size = min(100, len(self.model.estimators_))
            explainer = shap.TreeExplainer(self.model, feature_names=self.feature_names)
        else:  # LightGBM
            explainer = shap.TreeExplainer(self.model)

        self.explainer = explainer

        # Вычисляем SHAP values
        print("  Вычисление SHAP values...")
        shap_values = explainer.shap_values(X_top)

        # Для каждой ячейки сохраняем топ-5 причин
        explanations = []

        for idx, row in top_cells.iterrows():
            cell_id = row['cell_id']
            prediction = row['predicted_crime_count']

            # Получаем SHAP values для этой ячейки
            row_idx = top_cells.index.get_loc(idx)
            shap_row = shap_values[row_idx]
            feature_values = X_top.iloc[row_idx]

            # Топ-5 признаков по абсолютному вкладу
            feature_importance = pd.DataFrame({
                'feature': self.feature_names,
                'shap_value': shap_row,
                'feature_value': feature_values.values
            })

            feature_importance['abs_shap'] = feature_importance['shap_value'].abs()
            top_features = feature_importance.nlargest(5, 'abs_shap')

            # Интерпретация признаков
            reasons = []
            for _, feat in top_features.iterrows():
                reason = self._interpret_feature(
                    feat['feature'],
                    feat['feature_value'],
                    feat['shap_value']
                )
                reasons.append(reason)

            explanations.append({
                'cell_id': cell_id,
                'lat': row['cell_lat_center'],
                'lon': row['cell_lon_center'],
                'predicted_crimes': round(prediction, 2),
                'risk_level': self._risk_level(prediction),
                'reasons': reasons,
                'top_features': top_features.to_dict('records')
            })

        print(f"  ✓ Объяснения созданы для {len(explanations)} ячеек")

        return explanations

    def _interpret_feature(self, feature_name, feature_value, shap_value):
        """
        Преобразование технического признака в понятное объяснение

        Args:
            feature_name: название признака
            feature_value: значение признака
            shap_value: SHAP value (вклад в прогноз)

        Returns:
            Текстовое объяснение
        """
        direction = "увеличивает" if shap_value > 0 else "снижает"
        impact = abs(shap_value)

        # POI признаки
        if 'poi_' in feature_name:
            poi_type = feature_name.replace('poi_', '').replace('_', ' ')

            if '_dist_' in feature_name:
                dist_num = feature_name.split('_')[-1]
                return {
                    'type': 'POI',
                    'message': f"Близость к '{poi_type}' (#{dist_num}) {direction} риск",
                    'technical': f"{feature_name}={feature_value:.3f}",
                    'impact': round(impact, 4),
                    'direction': 'positive' if shap_value > 0 else 'negative'
                }
            elif '_density_' in feature_name:
                return {
                    'type': 'POI',
                    'message': f"Плотность '{poi_type}' ({int(feature_value)} объектов) {direction} риск",
                    'technical': f"{feature_name}={feature_value:.1f}",
                    'impact': round(impact, 4),
                    'direction': 'positive' if shap_value > 0 else 'negative'
                }
            elif '_weighted_' in feature_name:
                return {
                    'type': 'POI',
                    'message': f"Взвешенная плотность '{poi_type}' {direction} риск",
                    'technical': f"{feature_name}={feature_value:.3f}",
                    'impact': round(impact, 4),
                    'direction': 'positive' if shap_value > 0 else 'negative'
                }

        # Лаговые признаки
        if 'lag_' in feature_name or 'rolling_' in feature_name or 'ema_' in feature_name:
            weeks = feature_name.split('_')[-1]
            return {
                'type': 'Historical',
                'message': f"Прошлая активность ({weeks} назад: {feature_value:.1f} преступлений) {direction} риск",
                'technical': f"{feature_name}={feature_value:.2f}",
                'impact': round(impact, 4),
                'direction': 'positive' if shap_value > 0 else 'negative'
            }

        # Типы преступлений
        if feature_name.startswith('crime_type_'):
            crime_type = feature_name.replace('crime_type_', '').replace('_', ' ')
            return {
                'type': 'CrimeType',
                'message': f"История '{crime_type}' ({int(feature_value)} случаев) {direction} риск",
                'technical': f"{feature_name}={feature_value:.0f}",
                'impact': round(impact, 4),
                'direction': 'positive' if shap_value > 0 else 'negative'
            }

        # Временные признаки
        if any(x in feature_name for x in ['month', 'week', 'day', 'sin', 'cos']):
            return {
                'type': 'Temporal',
                'message': f"Сезонный паттерн ({feature_name}) {direction} риск",
                'technical': f"{feature_name}={feature_value:.3f}",
                'impact': round(impact, 4),
                'direction': 'positive' if shap_value > 0 else 'negative'
            }

        # Погодные признаки
        if any(x in feature_name.lower() for x in ['temp', 'wind', 'precip', 'snow']):
            return {
                'type': 'Weather',
                'message': f"Погодные условия ({feature_name}={feature_value:.1f}) {direction} риск",
                'technical': f"{feature_name}={feature_value:.2f}",
                'impact': round(impact, 4),
                'direction': 'positive' if shap_value > 0 else 'negative'
            }

        # Spatial признаки
        if 'spatial_' in feature_name:
            return {
                'type': 'Spatial',
                'message': f"Активность в соседних районах {direction} риск",
                'technical': f"{feature_name}={feature_value:.3f}",
                'impact': round(impact, 4),
                'direction': 'positive' if shap_value > 0 else 'negative'
            }

        # Остальное
        return {
            'type': 'Other',
            'message': f"{feature_name} {direction} риск",
            'technical': f"{feature_name}={feature_value:.3f}",
            'impact': round(impact, 4),
            'direction': 'positive' if shap_value > 0 else 'negative'
        }

    def _risk_level(self, prediction):
        """Определение уровня риска"""
        if prediction >= 5:
            return "ОЧЕНЬ ВЫСОКИЙ"
        elif prediction >= 3:
            return "ВЫСОКИЙ"
        elif prediction >= 2:
            return "СРЕДНИЙ"
        elif prediction >= 1:
            return "НИЗКИЙ"
        else:
            return "ОЧЕНЬ НИЗКИЙ"

    def export_forecast(self, explanations, output_dir='forecast_output'):
        """
        Экспорт прогнозов в различные форматы

        Args:
            explanations: список объяснений
            output_dir: директория для сохранения
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n💾 Экспорт результатов в {output_dir}/...")

        # 1. JSON для API
        json_path = f"{output_dir}/forecast.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump({
                'forecast_date': datetime.now().isoformat(),
                'target_week': explanations[0]['cell_id'] if explanations else None,
                'predictions': explanations
            }, f, ensure_ascii=False, indent=2)
        print(f"  ✓ JSON: {json_path}")

        # 2. CSV для Excel
        csv_data = []
        for exp in explanations:
            row = {
                'cell_id': exp['cell_id'],
                'lat': exp['lat'],
                'lon': exp['lon'],
                'predicted_crimes': exp['predicted_crimes'],
                'risk_level': exp['risk_level']
            }

            # Добавляем топ-3 причины
            for i, reason in enumerate(exp['reasons'][:3], 1):
                row[f'reason_{i}'] = reason['message']
                row[f'reason_{i}_impact'] = reason['impact']

            csv_data.append(row)

        csv_df = pd.DataFrame(csv_data)
        csv_path = f"{output_dir}/forecast.csv"
        csv_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"  ✓ CSV: {csv_path}")

        # 3. HTML карта
        self._create_map(explanations, f"{output_dir}/forecast_map.html")
        print(f"  ✓ HTML Map: {output_dir}/forecast_map.html")

        # 4. Текстовый отчет
        self._create_report(explanations, f"{output_dir}/forecast_report.txt")
        print(f"  ✓ Report: {output_dir}/forecast_report.txt")

    def _create_map(self, explanations, output_path):
        """Создание HTML карты с прогнозами"""

        html_template = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Crime Forecast Map - Astana</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        body {{ margin: 0; padding: 0; font-family: Arial, sans-serif; }}
        #map {{ height: 100vh; width: 100%; }}
        .legend {{
            background: white;
            padding: 10px;
            border-radius: 5px;
            box-shadow: 0 0 15px rgba(0,0,0,0.2);
        }}
        .legend h4 {{ margin: 0 0 10px 0; }}
        .legend-item {{ margin: 5px 0; }}
        .legend-color {{
            display: inline-block;
            width: 20px;
            height: 20px;
            margin-right: 5px;
            border-radius: 3px;
        }}
    </style>
</head>
<body>
    <div id="map"></div>
    <script>
        // Создание карты (центр Астаны)
        var map = L.map('map').setView([51.1605, 71.4704], 11);

        // Добавление базовой карты
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '© OpenStreetMap contributors',
            maxZoom: 18
        }}).addTo(map);

        // Данные прогнозов
        var forecasts = {forecasts_json};

        // Функция для цвета по уровню риска
        function getRiskColor(predicted_crimes) {{
            if (predicted_crimes >= 5) return '#8B0000';  // Темно-красный
            if (predicted_crimes >= 3) return '#DC143C';  // Красный
            if (predicted_crimes >= 2) return '#FF8C00';  // Оранжевый
            if (predicted_crimes >= 1) return '#FFD700';  // Желтый
            return '#90EE90';  // Светло-зеленый
        }}

        // Добавление маркеров
        forecasts.forEach(function(fc) {{
            var color = getRiskColor(fc.predicted_crimes);
            var radius = Math.min(fc.predicted_crimes * 50 + 100, 500);

            var circle = L.circle([fc.lat, fc.lon], {{
                color: color,
                fillColor: color,
                fillOpacity: 0.5,
                radius: radius
            }}).addTo(map);

            // Popup с информацией
            var popupContent = '<div style="min-width: 300px;">';
            popupContent += '<h3>🚨 ' + fc.risk_level + '</h3>';
            popupContent += '<p><strong>Прогноз:</strong> ' + fc.predicted_crimes + ' преступлений</p>';
            popupContent += '<p><strong>Ячейка:</strong> ' + fc.cell_id + '</p>';
            popupContent += '<hr>';
            popupContent += '<p><strong>Основные причины:</strong></p>';
            popupContent += '<ol>';

            fc.reasons.slice(0, 3).forEach(function(reason) {{
                var icon = reason.direction === 'positive' ? '⬆️' : '⬇️';
                popupContent += '<li>' + icon + ' ' + reason.message + ' <br><small>Вклад: ' + reason.impact.toFixed(4) + '</small></li>';
            }});

            popupContent += '</ol>';
            popupContent += '</div>';

            circle.bindPopup(popupContent);
        }});

        // Легенда
        var legend = L.control({{position: 'bottomright'}});
        legend.onAdd = function(map) {{
            var div = L.DomUtil.create('div', 'legend');
            div.innerHTML = '<h4>Уровень риска</h4>';
            div.innerHTML += '<div class="legend-item"><span class="legend-color" style="background: #8B0000;"></span> Очень высокий (≥5)</div>';
            div.innerHTML += '<div class="legend-item"><span class="legend-color" style="background: #DC143C;"></span> Высокий (3-5)</div>';
            div.innerHTML += '<div class="legend-item"><span class="legend-color" style="background: #FF8C00;"></span> Средний (2-3)</div>';
            div.innerHTML += '<div class="legend-item"><span class="legend-color" style="background: #FFD700;"></span> Низкий (1-2)</div>';
            div.innerHTML += '<div class="legend-item"><span class="legend-color" style="background: #90EE90;"></span> Очень низкий (<1)</div>';
            return div;
        }};
        legend.addTo(map);
    </script>
</body>
</html>
"""

        # Заменяем данные
        forecasts_json = json.dumps(explanations, ensure_ascii=False)
        html_content = html_template.replace('{forecasts_json}', forecasts_json)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    def _create_report(self, explanations, output_path):
        """Создание текстового отчета"""

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("🚨 WEEKLY CRIME FORECAST REPORT\n")
            f.write("="*80 + "\n\n")
            f.write(f"Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Количество ячеек: {len(explanations)}\n\n")

            f.write("="*80 + "\n")
            f.write("ТОП-20 ОПАСНЫХ ЗОН\n")
            f.write("="*80 + "\n\n")

            for i, exp in enumerate(explanations, 1):
                f.write(f"#{i}. Ячейка {exp['cell_id']}\n")
                f.write(f"   Координаты: {exp['lat']:.6f}, {exp['lon']:.6f}\n")
                f.write(f"   Прогноз: {exp['predicted_crimes']:.2f} преступлений\n")
                f.write(f"   Уровень риска: {exp['risk_level']}\n\n")

                f.write("   Основные причины:\n")
                for j, reason in enumerate(exp['reasons'][:5], 1):
                    icon = "⬆️" if reason['direction'] == 'positive' else "⬇️"
                    f.write(f"   {j}. {icon} {reason['message']}\n")
                    f.write(f"      Вклад: {reason['impact']:.4f}\n")
                    f.write(f"      ({reason['technical']})\n\n")

                f.write("-"*80 + "\n\n")


def main():
    """Основная функция для запуска pipeline"""

    # ========== ПАРАМЕТРЫ ==========
    MODEL_PATH = 'best_rf_model.pkl'  # Путь к обученной модели
    DATA_PATH = 'FINAL_train_with_lags.csv'  # Исторические данные
    TOP_N = 20  # Сколько топ-ячеек анализировать
    OUTPUT_DIR = 'forecast_output'  # Директория для результатов

    # ========== PIPELINE ==========

    # 1. Инициализация
    pipeline = CrimeForecastPipeline(model_path=MODEL_PATH)

    # 2. Подготовка данных для прогноза
    forecast_df = pipeline.prepare_forecast_data(
        historical_data_path=DATA_PATH,
        target_week=None  # None = следующая неделя
    )

    # 3. Прогноз
    forecast_df = pipeline.predict(forecast_df)

    # 4. Объяснения через SHAP
    explanations = pipeline.explain_predictions(forecast_df, top_n=TOP_N)

    # 5. Экспорт результатов
    pipeline.export_forecast(explanations, output_dir=OUTPUT_DIR)

    # ========== ВЫВОД ПРИМЕРОВ ==========
    print("\n" + "="*80)
    print("📊 ПРИМЕРЫ ПРОГНОЗОВ С ОБЪЯСНЕНИЯМИ")
    print("="*80)

    for i, exp in enumerate(explanations[:3], 1):
        print(f"\n#{i}. ЯЧЕЙКА {exp['cell_id']}")
        print(f"   Координаты: {exp['lat']:.6f}, {exp['lon']:.6f}")
        print(f"   Прогноз: {exp['predicted_crimes']:.2f} преступлений")
        print(f"   Уровень риска: {exp['risk_level']}\n")

        print("   Почему эта ячейка опасна:")
        for j, reason in enumerate(exp['reasons'][:5], 1):
            icon = "⬆️" if reason['direction'] == 'positive' else "⬇️"
            print(f"   {j}. {icon} {reason['message']}")
            print(f"      Вклад в прогноз: {reason['impact']:.4f}")
        print()

    print("="*80)
    print("✓✓✓ FORECASTING PIPELINE ЗАВЕРШЕН! ✓✓✓")
    print("="*80)

    print(f"\nФайлы созданы в {OUTPUT_DIR}/:")
    print("  1. forecast.json - для API интеграции")
    print("  2. forecast.csv - для Excel")
    print("  3. forecast_map.html - интерактивная карта")
    print("  4. forecast_report.txt - текстовый отчет")

    print("\n💡 Для просмотра карты:")
    print(f"   Откройте файл {OUTPUT_DIR}/forecast_map.html в браузере")


if __name__ == "__main__":
    main()
