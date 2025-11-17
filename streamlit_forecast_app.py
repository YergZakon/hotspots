"""
🚨 CRIME FORECASTING DASHBOARD - STREAMLIT APP 🚨

Интерактивное приложение для прогнозирования преступлений в Астане

Возможности:
- Выбор даты для прогноза
- Интерактивная карта с hot spots
- Таблица с объяснениями (SHAP)
- Экспорт в JSON/CSV
- Статистика и визуализации

Запуск:
    streamlit run streamlit_forecast_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import json
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import warnings

warnings.filterwarnings('ignore')


# ========== РУСИФИКАЦИЯ ПРИЗНАКОВ ==========
FEATURE_RUSSIAN = {
    # POI типы
    'bars_nightclubs': 'бары и ночные клубы',
    'restaurants_cafes': 'рестораны и кафе',
    'fast_food': 'фастфуд',
    'transport_stations': 'транспортные станции',
    'banks_atm': 'банки и банкоматы',
    'shopping_malls': 'торговые центры',
    'supermarkets': 'супермаркеты',
    'entertainment': 'развлекательные заведения',
    'hotels': 'отели',
    'schools': 'школы',

    # Типы преступлений
    'кража': 'кража',
    'нанесение_телесных_повреждений': 'нанесение телесных повреждений',
    'нарушение_тишины': 'нарушение тишины',
    'открытое_хищение': 'открытое хищение (грабёж)',
    'повреждение_имущества': 'повреждение имущества',
    'приставание_в_общественных_местах': 'приставание в общественных местах',
    'распитие_спиртных_напитков_в_общественном_месте': 'распитие алкоголя в общественном месте',
    'убийство': 'убийство',
    'угон': 'угон транспортного средства',
    'хулиганства': 'хулиганство',

    # Прочие признаки
    'cell_lat_center': 'широта ячейки',
    'cell_lon_center': 'долгота ячейки',
    'temp_mean': 'средняя температура',
    'precipitation_monthly': 'осадки за месяц',
    'has_snow': 'наличие снега',
    'wind_speed_mean': 'скорость ветра',
}


# ========== КОНФИГУРАЦИЯ ==========
st.set_page_config(
    page_title="Crime Forecasting - Astana",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Стили
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #DC143C;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem;
    }
    .risk-high {
        background-color: #DC143C;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #FF8C00;
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .risk-low {
        background-color: #FFD700;
        color: black;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
    .stProgress .st-bo {
        background-color: #DC143C;
    }
</style>
""", unsafe_allow_html=True)


# ========== ЗАГРУЗКА МОДЕЛИ ==========
@st.cache_resource
def load_model():
    """Загрузка модели с temporal validation и метаданных"""
    try:
        # Используем валидированную модель с temporal holdout
        model = joblib.load('rf_model_temporal.pkl')

        # Загружаем метрики валидации
        with open('model_metrics_temporal.json', 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        # Добавляем список feature_names из модели
        # Получаем feature_names из первой строки X_train_temporal.csv
        feature_names_df = pd.read_csv('X_train_temporal.csv', nrows=0)
        metadata['feature_names'] = feature_names_df.columns.tolist()

        return model, metadata
    except FileNotFoundError:
        st.error(f"❌ Ошибка: не найдена валидированная модель")
        st.info("Запустите сначала: python проверка/train_model_temporal.py")
        st.stop()
    except Exception as e:
        st.error(f"❌ Ошибка загрузки модели: {e}")
        st.stop()


@st.cache_data
def load_historical_data():
    """Загрузка исторических данных"""
    try:
        df = pd.read_csv('FINAL_train_with_lags.csv')
        df['week_start'] = pd.to_datetime(df['week_start'])
        return df
    except Exception as e:
        st.error(f"❌ Ошибка загрузки данных: {e}")
        st.stop()


# ========== ФУНКЦИИ ПРОГНОЗИРОВАНИЯ ==========
def prepare_forecast_data(df, target_week, feature_names):
    """Подготовка данных для прогноза"""

    last_week = df['week_start'].max()
    target_week_ts = pd.Timestamp(target_week)

    # Проверяем, есть ли данные для целевой недели в истории
    if target_week_ts in df['week_start'].values:
        # Если дата в прошлом - используем исторические данные
        forecast_df = df[df['week_start'] == target_week_ts].copy()
        return forecast_df, target_week_ts

    # Если дата в будущем - делаем прогноз
    # ВАЖНО: Используем НЕДЕЛЮ ГОДА для учета внутримесячной вариации
    target_week_of_year = target_week_ts.isocalendar()[1]
    target_month = target_week_ts.month

    # Ищем данные из той же недели года из предыдущих лет
    same_week_data = df[df['week_of_year'] == target_week_of_year]

    if len(same_week_data) > 50:  # Минимум данных для надёжной оценки
        # Берем среднее по той же неделе года из истории
        # Группируем по cell_id и берем СРЕДНИЕ значения (mean, не median!)
        # Median дает 0 для разреженных данных о преступности
        base_data = same_week_data.groupby('cell_id').mean(numeric_only=True).reset_index()
    else:
        # Fallback: используем данные из того же месяца
        same_month_data = df[df['month_x'] == target_month]
        if len(same_month_data) > 0:
            base_data = same_month_data.groupby('cell_id').mean(numeric_only=True).reset_index()
        else:
            # Последний fallback: используем последнюю неделю
            base_data = df[df['week_start'] == last_week].copy()

    # Убедимся что есть все ячейки
    all_cells = df['cell_id'].unique()
    if 'cell_id' not in base_data.columns:
        base_data = df[df['week_start'] == last_week].copy()

    forecast_df = base_data.copy()
    forecast_df['week_start'] = target_week_ts

    # Обновляем временные признаки
    forecast_df['year'] = target_week_ts.year
    forecast_df['month_x'] = target_month
    forecast_df['month_y'] = target_month
    forecast_df['week_of_year'] = target_week_ts.isocalendar()[1]
    forecast_df['day_of_year'] = target_week_ts.timetuple().tm_yday

    # Квартал
    forecast_df['quarter'] = (target_month - 1) // 3 + 1

    # Циклические признаки
    forecast_df['month_sin'] = np.sin(2 * np.pi * target_month / 12)
    forecast_df['month_cos'] = np.cos(2 * np.pi * target_month / 12)
    forecast_df['week_sin'] = np.sin(2 * np.pi * forecast_df['week_of_year'] / 52)
    forecast_df['week_cos'] = np.cos(2 * np.pi * forecast_df['week_of_year'] / 52)
    forecast_df['day_sin'] = np.sin(2 * np.pi * forecast_df['day_of_year'] / 365)
    forecast_df['day_cos'] = np.cos(2 * np.pi * forecast_df['day_of_year'] / 365)

    # Сезон
    if target_month in [12, 1, 2]:
        season = 0  # зима
    elif target_month in [3, 4, 5]:
        season = 1  # весна
    elif target_month in [6, 7, 8]:
        season = 2  # лето
    else:
        season = 3  # осень

    forecast_df['season'] = season
    forecast_df['season_sin'] = np.sin(2 * np.pi * season / 4)
    forecast_df['season_cos'] = np.cos(2 * np.pi * season / 4)

    # Обновляем погодные признаки на основе средних по месяцам для Астаны
    monthly_weather = {
        1:  {'temp': -14, 'range': 8, 'precip_m': 18, 'precip_w': 4, 'snow': 1, 'wind': 4.5, 'cold': 1, 'heat': 0},
        2:  {'temp': -13, 'range': 9, 'precip_m': 15, 'precip_w': 3, 'snow': 1, 'wind': 4.8, 'cold': 1, 'heat': 0},
        3:  {'temp': -5,  'range': 10, 'precip_m': 20, 'precip_w': 5, 'snow': 1, 'wind': 5.0, 'cold': 0, 'heat': 0},
        4:  {'temp': 8,   'range': 12, 'precip_m': 28, 'precip_w': 7, 'snow': 0, 'wind': 5.2, 'cold': 0, 'heat': 0},
        5:  {'temp': 16,  'range': 13, 'precip_m': 35, 'precip_w': 8, 'snow': 0, 'wind': 4.8, 'cold': 0, 'heat': 0},
        6:  {'temp': 21,  'range': 12, 'precip_m': 40, 'precip_w': 10, 'snow': 0, 'wind': 4.5, 'cold': 0, 'heat': 0},
        7:  {'temp': 23,  'range': 11, 'precip_m': 38, 'precip_w': 9, 'snow': 0, 'wind': 4.2, 'cold': 0, 'heat': 1},
        8:  {'temp': 21,  'range': 11, 'precip_m': 30, 'precip_w': 7, 'snow': 0, 'wind': 4.0, 'cold': 0, 'heat': 0},
        9:  {'temp': 14,  'range': 11, 'precip_m': 25, 'precip_w': 6, 'snow': 0, 'wind': 4.3, 'cold': 0, 'heat': 0},
        10: {'temp': 5,   'range': 10, 'precip_m': 28, 'precip_w': 7, 'snow': 0, 'wind': 4.6, 'cold': 0, 'heat': 0},
        11: {'temp': -4,  'range': 8, 'precip_m': 25, 'precip_w': 6, 'snow': 1, 'wind': 4.8, 'cold': 0, 'heat': 0},
        12: {'temp': -11, 'range': 7, 'precip_m': 20, 'precip_w': 5, 'snow': 1, 'wind': 4.6, 'cold': 1, 'heat': 0},
    }

    weather = monthly_weather[target_month]
    if 'temp_mean' in forecast_df.columns:
        forecast_df['temp_mean'] = weather['temp']
    if 'temp_range' in forecast_df.columns:
        forecast_df['temp_range'] = weather['range']
    if 'precipitation_monthly' in forecast_df.columns:
        forecast_df['precipitation_monthly'] = weather['precip_m']
    if 'precipitation_weekly' in forecast_df.columns:
        forecast_df['precipitation_weekly'] = weather['precip_w']
    if 'has_snow' in forecast_df.columns:
        forecast_df['has_snow'] = weather['snow']
    if 'wind_speed_mean' in forecast_df.columns:
        forecast_df['wind_speed_mean'] = weather['wind']
    if 'is_extreme_cold' in forecast_df.columns:
        forecast_df['is_extreme_cold'] = weather['cold']
    if 'is_extreme_heat' in forecast_df.columns:
        forecast_df['is_extreme_heat'] = weather['heat']

    # Индекс комфорта
    if 'comfort_index' in forecast_df.columns:
        comfort = 0.0
        if -5 <= weather['temp'] <= 20:
            comfort = 1.0 - abs(weather['temp'] - 10) / 15.0
        forecast_df['comfort_index'] = comfort

    return forecast_df, last_week


def make_predictions(model, forecast_df, feature_names):
    """Прогноз"""
    X = forecast_df[feature_names]
    predictions = model.predict(X)
    predictions = np.clip(predictions, 0, None)

    forecast_df['predicted_crimes'] = predictions
    forecast_df = forecast_df.sort_values('predicted_crimes', ascending=False)

    return forecast_df


def parse_cell_id(cell_id):
    """Извлечь координаты из cell_id формата 'lon_lat'"""
    try:
        parts = str(cell_id).split('_')
        # cell_id формат: lon_lat
        lon = float(parts[0])  # первая часть = longitude (71.xx)
        lat = float(parts[1])  # вторая часть = latitude (51.xx)

        # Проверка что координаты в разумных пределах для Астаны
        # Астана: lat ~51.16, lon ~71.47
        if 40 < lat < 60 and 60 < lon < 80:
            return lat, lon  # возвращаем (latitude, longitude)
        else:
            return 0.0, 0.0
    except:
        return 0.0, 0.0


def explain_with_shap(model, forecast_df, feature_names, top_n=20, progress_bar=None):
    """SHAP объяснения"""

    top_cells = forecast_df.head(top_n).copy()
    X_top = top_cells[feature_names]

    # SHAP explainer
    explainer = shap.TreeExplainer(model, feature_names=feature_names)

    if progress_bar:
        progress_bar.progress(50, text="Вычисление SHAP values...")

    shap_values = explainer.shap_values(X_top)

    if progress_bar:
        progress_bar.progress(80, text="Интерпретация признаков...")

    explanations = []

    for idx, (_, row) in enumerate(top_cells.iterrows()):
        cell_id = row['cell_id']

        # Извлекаем координаты из cell_id
        lat, lon = parse_cell_id(cell_id)

        # ВАЖНО: НЕ используем cell_lat_center и cell_lon_center из датафрейма,
        # т.к. там координаты перепутаны! Используем только parse_cell_id()

        prediction = row['predicted_crimes']

        # SHAP
        shap_row = shap_values[idx]
        feature_values = X_top.iloc[idx]

        feature_df = pd.DataFrame({
            'feature': feature_names,
            'shap_value': shap_row,
            'feature_value': feature_values.values
        })

        feature_df['abs_shap'] = feature_df['shap_value'].abs()
        top_features = feature_df.nlargest(5, 'abs_shap')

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

    if progress_bar:
        progress_bar.progress(100, text="Готово!")

    return explanations


def translate_poi_type(poi_text):
    """Перевод типа POI на русский"""
    for eng, rus in FEATURE_RUSSIAN.items():
        if eng in poi_text:
            return rus
    return poi_text


def interpret_feature(feature_name, feature_value, shap_value):
    """Интерпретация признака на русском языке"""

    direction = "увеличивает" if shap_value > 0 else "снижает"
    impact = abs(shap_value)

    # POI
    if 'poi_' in feature_name:
        # Извлекаем тип POI
        poi_type_eng = feature_name.replace('poi_', '').split('_dist')[0].split('_count')[0].split('_weighted')[0]
        poi_type_rus = FEATURE_RUSSIAN.get(poi_type_eng, poi_type_eng)

        if '_dist_' in feature_name:
            dist_num = feature_name.split('_dist_')[-1]
            emoji = "📍"
            if dist_num == '1':
                msg = f"Расстояние до ближайшего объекта '{poi_type_rus}' ({feature_value:.0f}м)"
            else:
                msg = f"Расстояние до {dist_num}-го объекта '{poi_type_rus}' ({feature_value:.0f}м)"
        elif '_count' in feature_name:
            emoji = "📊"
            msg = f"Количество '{poi_type_rus}' ({int(feature_value)} объектов)"
        elif '_weighted' in feature_name:
            emoji = "⚖️"
            msg = f"Взвешенное влияние '{poi_type_rus}'"
        else:
            emoji = "📌"
            msg = f"Признак '{poi_type_rus}'"

        return {
            'emoji': emoji,
            'message': f"{msg} {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Лаги
    if 'lag_' in feature_name or 'rolling_' in feature_name or 'ema_' in feature_name:
        if 'lag_' in feature_name:
            lag_num = feature_name.split('_')[-1]
            emoji = "📅"
            msg = f"Преступления {lag_num} недель назад ({float(feature_value):.2f})"
        elif 'rolling_mean' in feature_name:
            emoji = "📈"
            msg = f"Среднее за период ({float(feature_value):.2f})"
        elif 'rolling_std' in feature_name:
            emoji = "📊"
            msg = f"Вариативность за период ({float(feature_value):.2f})"
        elif 'ema_' in feature_name:
            emoji = "📉"
            msg = f"Экспоненциальное среднее ({float(feature_value):.2f})"
        else:
            emoji = "📅"
            msg = f"Исторический паттерн ({float(feature_value):.2f})"

        return {
            'emoji': emoji,
            'message': f"{msg} {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Типы преступлений
    if feature_name.startswith('crime_'):
        crime_type_eng = feature_name.replace('crime_', '')
        crime_type_rus = FEATURE_RUSSIAN.get(crime_type_eng, crime_type_eng)
        return {
            'emoji': "🚨",
            'message': f"История '{crime_type_rus}' ({int(feature_value)} случаев) {direction} риск",
            'impact': round(float(impact), 3),
            'value': int(feature_value),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Погодные признаки
    if any(x in feature_name for x in ['temp', 'precip', 'snow', 'wind']):
        feature_rus = FEATURE_RUSSIAN.get(feature_name, feature_name)
        return {
            'emoji': "🌡️",
            'message': f"{feature_rus.capitalize()} ({feature_value:.1f}) {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 2),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Временные
    if any(x in feature_name for x in ['month', 'week', 'day', 'year', 'quarter']):
        if 'sin' in feature_name or 'cos' in feature_name:
            return {
                'emoji': "🕐",
                'message': f"Циклический паттерн времени {direction} риск",
                'impact': round(float(impact), 3),
                'value': round(float(feature_value), 2),
                'direction': 'up' if shap_value > 0 else 'down'
            }
        else:
            return {
                'emoji': "📆",
                'message': f"Временной признак (значение: {feature_value:.0f}) {direction} риск",
                'impact': round(float(impact), 3),
                'value': round(float(feature_value), 2),
                'direction': 'up' if shap_value > 0 else 'down'
            }

    # Географические - переводим координаты в понятные районы
    if 'lat' in feature_name or 'lon' in feature_name:
        # Определяем район по координатам (приблизительное деление Астаны)
        if 'lat' in feature_name:
            # Широта: север-юг
            if feature_value > 51.18:
                district = "северная часть города (район Есиль)"
            elif feature_value > 51.13:
                district = "центральная часть города (район Алматы)"
            else:
                district = "южная часть города (район Сарыарка)"
        else:  # lon
            # Долгота: запад-восток
            if feature_value > 71.47:
                district = "восточная часть города"
            elif feature_value > 71.42:
                district = "центральная часть города"
            else:
                district = "западная часть города"

        return {
            'emoji': "🗺️",
            'message': f"Расположение в '{district}' {direction} риск",
            'impact': round(float(impact), 3),
            'value': round(float(feature_value), 4),
            'direction': 'up' if shap_value > 0 else 'down'
        }

    # Остальное
    feature_rus = FEATURE_RUSSIAN.get(feature_name, feature_name)
    return {
        'emoji': "➡️",
        'message': f"{feature_rus} {direction} риск",
        'impact': round(float(impact), 3),
        'value': round(float(feature_value), 2),
        'direction': 'up' if shap_value > 0 else 'down'
    }


def get_risk_level(prediction):
    """Уровень риска"""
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


def get_risk_color(prediction):
    """Цвет для карты"""
    if prediction >= 5:
        return '#8B0000'
    elif prediction >= 3:
        return '#DC143C'
    elif prediction >= 2:
        return '#FF8C00'
    elif prediction >= 1:
        return '#FFD700'
    else:
        return '#90EE90'


# ========== ВИЗУАЛИЗАЦИИ ==========
def create_map(explanations):
    """Создание интерактивной карты"""

    # Центр Астаны
    astana_center = [51.1605, 71.4704]

    m = folium.Map(
        location=astana_center,
        zoom_start=11,
        tiles='OpenStreetMap'
    )

    valid_points = 0
    invalid_points = 0

    for exp in explanations:
        lat = exp['lat']
        lon = exp['lon']
        prediction = exp['predicted_crimes']

        # Пропускаем точки с невалидными координатами
        if lat == 0.0 or lon == 0.0:
            invalid_points += 1
            continue

        valid_points += 1

        color = get_risk_color(prediction)
        radius = min(prediction * 50 + 100, 500)

        # Popup с информацией
        popup_html = f"""
        <div style="font-family: Arial; min-width: 300px;">
            <h3 style="margin-top: 0;">{exp['risk_level']}</h3>
            <p><strong>Прогноз:</strong> {prediction} преступлений</p>
            <p><strong>Ячейка:</strong> {exp['cell_id']}</p>
            <hr>
            <p><strong>Основные причины:</strong></p>
            <ol>
        """

        for reason in exp['reasons'][:3]:
            arrow = "⬆️" if reason['direction'] == 'up' else "⬇️"
            popup_html += f"<li>{arrow} {reason['message']}<br><small>Вклад: {reason['impact']:.3f}</small></li>"

        popup_html += "</ol></div>"

        folium.Circle(
            location=[lat, lon],
            radius=radius,
            color=color,
            fill=True,
            fillColor=color,
            fillOpacity=0.6,
            popup=folium.Popup(popup_html, max_width=400)
        ).add_to(m)

    return m, valid_points, invalid_points


def create_bar_chart(explanations, top_n=10):
    """График топ-N зон"""

    df = pd.DataFrame(explanations[:top_n])

    fig = go.Figure(data=[
        go.Bar(
            x=df['predicted_crimes'],
            y=df['cell_id'],
            orientation='h',
            marker=dict(
                color=df['predicted_crimes'],
                colorscale='Reds',
                showscale=True
            ),
            text=df['predicted_crimes'].round(2),
            textposition='auto'
        )
    ])

    fig.update_layout(
        title=f"Топ-{top_n} опасных зон",
        xaxis_title="Прогноз преступлений",
        yaxis_title="Ячейка",
        height=500,
        yaxis={'categoryorder': 'total ascending'}
    )

    return fig


def create_risk_distribution(explanations):
    """Распределение по уровням риска"""

    risk_counts = {}
    for exp in explanations:
        level = exp['risk_level']
        risk_counts[level] = risk_counts.get(level, 0) + 1

    df = pd.DataFrame(list(risk_counts.items()), columns=['Уровень риска', 'Количество'])

    fig = px.pie(
        df,
        values='Количество',
        names='Уровень риска',
        title='Распределение по уровням риска',
        color_discrete_sequence=['#8B0000', '#DC143C', '#FF8C00', '#FFD700', '#90EE90']
    )

    return fig


# ========== ГЛАВНОЕ ПРИЛОЖЕНИЕ ==========
def main():
    """Главная функция приложения"""

    # Заголовок
    st.markdown('<div class="main-header">🚨 CRIME FORECASTING SYSTEM</div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Система прогнозирования преступлений в Астане с объяснениями через SHAP</p>', unsafe_allow_html=True)

    st.divider()

    # Боковая панель
    with st.sidebar:
        st.header("⚙️ Настройки")

        # Загрузка модели
        with st.spinner("Загрузка модели..."):
            model, metadata = load_model()
            df = load_historical_data()

        st.success("✅ Модель с temporal validation загружена")

        # Информация о модели с валидацией
        with st.expander("📊 О модели (Temporal Validation)"):
            st.write(f"**Метод валидации:** {metadata.get('метод_валидации', 'Temporal Holdout')}")
            st.write(f"**Обучена:** {metadata.get('дата_обучения', 'N/A')[:10]}")
            st.write(f"**Признаков:** {metadata.get('размер_данных', {}).get('признаков', 'N/A')}")

            st.write("**Метрики на test (2024-2025):**")
            test_metrics = metadata.get('базовые_метрики', {}).get('test', {})
            st.write(f"  • R²: {test_metrics.get('R2', 0):.4f}")
            st.write(f"  • RMSE: {test_metrics.get('RMSE', 0):.4f}")

            crim_metrics = metadata.get('криминологические_метрики', {})
            st.write(f"**PAI @20%:** {crim_metrics.get('PAI@20%', 0):.1f} 🟢")
            st.write(f"**Hit Rate @20%:** {crim_metrics.get('Hit_Rate@20%', 0)*100:.1f}%")

        st.divider()

        # Выбор даты
        st.subheader("📅 Выбор даты")

        # Расширенный диапазон дат: с 2024 года до конца 2025
        from datetime import date as dt_date
        min_date = dt_date(2024, 1, 1)
        max_date = dt_date(2025, 12, 31)

        # Получаем последнюю дату из данных
        last_week_in_data = df['week_start'].max()

        # По умолчанию - сегодняшняя дата или первая доступная
        from datetime import datetime
        today = datetime.now().date()
        default_date = today if min_date <= today <= max_date else min_date

        selected_date = st.date_input(
            "Выберите дату для прогноза:",
            value=default_date,
            min_value=min_date,
            max_value=max_date,
            help="Прогноз будет сделан на неделю начиная с выбранной даты. Доступны даты с 2024 по 2025 год."
        )

        target_week = pd.Timestamp(selected_date)

        st.info(f"Прогноз на неделю: {target_week.date()}")
        st.caption(f"Последние данные в модели: {last_week_in_data.date()}")

        st.divider()

        # Настройки прогноза
        st.subheader("🎯 Параметры")

        top_n = st.slider(
            "Количество hot spots",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
            help="Сколько самых опасных зон анализировать"
        )

        show_map = st.checkbox("Показать карту", value=True)
        show_table = st.checkbox("Показать таблицу", value=True)
        show_charts = st.checkbox("Показать графики", value=True)

        st.divider()

        # Кнопка прогноза
        forecast_button = st.button("🚀 СОЗДАТЬ ПРОГНОЗ", type="primary", use_container_width=True)

    # Основная область
    if forecast_button:
        # Прогресс
        progress_bar = st.progress(0, text="Подготовка данных...")

        # Шаг 1: Подготовка данных
        forecast_df, last_week_used = prepare_forecast_data(df, target_week, metadata['feature_names'])
        progress_bar.progress(20, text="Прогнозирование...")

        # Шаг 2: Прогноз
        forecast_df = make_predictions(model, forecast_df, metadata['feature_names'])
        progress_bar.progress(40, text="SHAP анализ...")

        # Шаг 3: SHAP объяснения
        explanations = explain_with_shap(model, forecast_df, metadata['feature_names'], top_n, progress_bar)

        progress_bar.empty()

        # Сохраняем в session_state
        st.session_state['explanations'] = explanations
        st.session_state['target_week'] = target_week
        st.session_state['forecast_df'] = forecast_df

        # Статистика прогноза
        total_cells = len(forecast_df)
        total_predicted = forecast_df['predicted_crimes'].sum()
        min_pred = forecast_df['predicted_crimes'].min()
        max_pred = forecast_df['predicted_crimes'].max()
        mean_pred = forecast_df['predicted_crimes'].mean()

        st.success(f"✅ Прогноз на неделю {target_week.date()} готов!")
        st.info(f"📊 Спрогнозировано для {total_cells} ячеек: мин={min_pred:.2f}, макс={max_pred:.2f}, среднее={mean_pred:.2f}")

    # Отображение результатов
    if 'explanations' in st.session_state:
        explanations = st.session_state['explanations']
        target_week = st.session_state['target_week']
        forecast_df = st.session_state['forecast_df']

        st.divider()

        # Метрики
        st.header("📊 Статистика прогноза")

        col1, col2, col3, col4 = st.columns(4)

        total_predicted = sum(exp['predicted_crimes'] for exp in explanations)
        avg_predicted = total_predicted / len(explanations)
        max_predicted = max(exp['predicted_crimes'] for exp in explanations)
        high_risk_count = sum(1 for exp in explanations if exp['predicted_crimes'] >= 3)

        with col1:
            st.metric("Всего прогноз", f"{total_predicted:.1f}", "преступлений")

        with col2:
            st.metric("Среднее", f"{avg_predicted:.2f}", "на ячейку")

        with col3:
            st.metric("Максимум", f"{max_predicted:.2f}", "в одной зоне")

        with col4:
            st.metric("Высокий риск", high_risk_count, "зон")

        st.divider()

        # Карта
        if show_map:
            st.header("🗺️ Карта hot spots")

            map_obj, valid_points, invalid_points = create_map(explanations)

            if valid_points == 0:
                st.error(f"⚠️ Нет точек с валидными координатами!")
                st.info("Все координаты вне диапазона Астаны (lat: 40-60, lon: 60-80)")
            else:
                st.success(f"✓ Карта создана: {valid_points} точек")
                st_folium(map_obj, width=1400, height=600)

            st.divider()

        # Графики
        if show_charts:
            st.header("📈 Визуализации")

            col1, col2 = st.columns(2)

            with col1:
                bar_chart = create_bar_chart(explanations, top_n=10)
                st.plotly_chart(bar_chart, use_container_width=True)

            with col2:
                pie_chart = create_risk_distribution(explanations)
                st.plotly_chart(pie_chart, use_container_width=True)

            st.divider()

        # Таблица с объяснениями
        if show_table:
            st.header("📋 Детальная информация")

            for exp in explanations:
                with st.expander(f"#{exp['rank']}. {exp['risk_level']} - Ячейка {exp['cell_id']} → {exp['predicted_crimes']:.2f} преступлений"):

                    col1, col2 = st.columns([1, 2])

                    with col1:
                        st.write("**Координаты:**")
                        st.write(f"Lat: {exp['lat']:.6f}")
                        st.write(f"Lon: {exp['lon']:.6f}")
                        st.write(f"\n**Уровень риска:**")
                        st.write(exp['risk_level'])

                    with col2:
                        st.write("**Почему эта зона опасна:**")

                        for i, reason in enumerate(exp['reasons'], 1):
                            arrow = "⬆️" if reason['direction'] == 'up' else "⬇️"
                            st.write(f"{i}. {arrow} {reason['emoji']} {reason['message']}")
                            st.caption(f"   Вклад в прогноз: {reason['impact']:.3f}")

        st.divider()

        # Экспорт
        st.header("💾 Экспорт результатов")

        col1, col2 = st.columns(2)

        with col1:
            # JSON
            json_data = json.dumps({
                'forecast_date': datetime.now().isoformat(),
                'target_week': target_week.isoformat(),
                'predictions': explanations
            }, ensure_ascii=False, indent=2)

            st.download_button(
                label="📄 Скачать JSON",
                data=json_data,
                file_name=f"forecast_{target_week.date()}.json",
                mime="application/json"
            )

        with col2:
            # CSV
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

                for i, reason in enumerate(exp['reasons'][:3], 1):
                    row[f'reason_{i}'] = reason['message']
                    row[f'reason_{i}_impact'] = reason['impact']

                csv_data.append(row)

            csv_df = pd.DataFrame(csv_data)

            st.download_button(
                label="📊 Скачать CSV",
                data=csv_df.to_csv(index=False, encoding='utf-8-sig'),
                file_name=f"forecast_{target_week.date()}.csv",
                mime="text/csv"
            )

    else:
        # Приветственное сообщение
        st.info("👈 Выберите дату в боковой панели и нажмите '🚀 СОЗДАТЬ ПРОГНОЗ'")

        # Пример
        st.subheader("Как это работает?")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write("### 1️⃣ Выберите дату")
            st.write("Выберите дату начала недели для прогноза")

        with col2:
            st.write("### 2️⃣ Создайте прогноз")
            st.write("Система проанализирует данные и создаст прогноз с SHAP объяснениями")

        with col3:
            st.write("### 3️⃣ Изучите результаты")
            st.write("Карта, графики, таблица с причинами - всё готово для МВД")


if __name__ == "__main__":
    main()
