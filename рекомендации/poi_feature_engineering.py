"""
Data Preparation Pipeline для интеграции POI данных от 2GIS
в систему прогнозирования преступности

Этот скрипт подготавливает данные для модели, интегрируя:
1. Исторические данные о преступлениях
2. POI данные от 2GIS
3. Погодные данные (когда будут доступны)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import geopandas as gpd
from shapely.geometry import Point
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore')


class POIFeatureEngineering:
    """
    Класс для создания признаков на основе POI данных
    """
    
    def __init__(self, grid_size=300):
        """
        Parameters:
        -----------
        grid_size : int
            Размер ячейки сетки в метрах (по умолчанию 300м)
        """
        self.grid_size = grid_size
        
        # Категории POI с высоким криминогенным риском
        # Основано на Routine Activity Theory
        self.high_risk_categories = {
            'bars_nightclubs': ['bar', 'nightclub', 'pub'],
            'restaurants_cafes': ['restaurant', 'cafe', 'fast_food'],
            'entertainment': ['casino', 'cinema', 'theatre'],
            'transport': ['bus_station', 'metro_station', 'railway_station'],
            'retail': ['shopping_mall', 'supermarket', 'convenience'],
            'finance': ['bank', 'atm', 'money_exchange']
        }
    
    def load_poi_data(self, filepath):
        """
        Загрузка POI данных от 2GIS
        
        Ожидаемый формат CSV:
        - id: уникальный идентификатор POI
        - name: название заведения
        - category: категория (бар, ресторан и т.д.)
        - latitude: широта
        - longitude: долгота
        - address: адрес (опционально)
        """
        print("Загрузка POI данных от 2GIS...")
        poi_df = pd.read_csv(filepath)
        
        print(f"Загружено {len(poi_df)} POI")
        print(f"Категории: {poi_df['category'].nunique()}")
        
        return poi_df
    
    def calculate_poi_density(self, crime_df, poi_df):
        """
        Расчет плотности POI в каждой ячейке сетки
        
        Метод 1 (простой): Подсчет количества POI в каждой ячейке
        """
        print("\nРасчет плотности POI...")
        
        # Создаем GeoDataFrame для POI
        poi_gdf = gpd.GeoDataFrame(
            poi_df,
            geometry=gpd.points_from_xy(poi_df.longitude, poi_df.latitude),
            crs='EPSG:4326'
        )
        
        # Преобразуем в метрическую систему координат (для Астаны)
        poi_gdf = poi_gdf.to_crs('EPSG:32642')  # UTM Zone 42N для Казахстана
        
        # Создаем GeoDataFrame для ячеек преступлений
        crime_gdf = gpd.GeoDataFrame(
            crime_df,
            geometry=gpd.points_from_xy(crime_df.longitude, crime_df.latitude),
            crs='EPSG:4326'
        )
        crime_gdf = crime_gdf.to_crs('EPSG:32642')
        
        # Создаем буферы вокруг центров ячеек
        # Буфер = grid_size / 2 (радиус)
        crime_gdf['buffer'] = crime_gdf.geometry.buffer(self.grid_size / 2)
        
        # Считаем POI в каждой категории для каждой ячейки
        for category_group, keywords in self.high_risk_categories.items():
            print(f"  Обработка категории: {category_group}")
            
            # Фильтруем POI по категории
            category_poi = poi_gdf[
                poi_gdf['category'].str.lower().str.contains('|'.join(keywords), na=False)
            ]
            
            # Подсчитываем POI в каждой ячейке
            counts = []
            for idx, row in crime_gdf.iterrows():
                # Количество POI в буфере
                count = category_poi[category_poi.geometry.within(row['buffer'])].shape[0]
                counts.append(count)
            
            crime_gdf[f'poi_{category_group}_count'] = counts
        
        # Общее количество POI
        crime_gdf['poi_total_count'] = crime_gdf[[
            f'poi_{cat}_count' for cat in self.high_risk_categories.keys()
        ]].sum(axis=1)
        
        # Преобразуем обратно в исходную систему координат
        crime_gdf = crime_gdf.to_crs('EPSG:4326')
        
        # Удаляем временные колонки
        crime_gdf = crime_gdf.drop(columns=['buffer', 'geometry'])
        
        return crime_gdf
    
    def calculate_poi_distance(self, crime_df, poi_df, n_nearest=5):
        """
        Расчет расстояния до ближайших POI
        
        Метод 2: Расстояние до ближайших N POI каждой категории
        """
        print(f"\nРасчет расстояния до {n_nearest} ближайших POI...")
        
        results = crime_df.copy()
        
        # Преобразуем координаты в массивы
        crime_coords = np.column_stack([crime_df['latitude'], crime_df['longitude']])
        
        for category_group, keywords in self.high_risk_categories.items():
            print(f"  Обработка категории: {category_group}")
            
            # Фильтруем POI по категории
            category_poi = poi_df[
                poi_df['category'].str.lower().str.contains('|'.join(keywords), na=False)
            ]
            
            if len(category_poi) == 0:
                # Если POI нет, заполняем большими значениями
                for i in range(n_nearest):
                    results[f'poi_{category_group}_dist_{i+1}'] = 9999.0
                continue
            
            # Координаты POI
            poi_coords = np.column_stack([category_poi['latitude'], category_poi['longitude']])
            
            # Строим KD-дерево для быстрого поиска ближайших соседей
            tree = cKDTree(poi_coords)
            
            # Находим N ближайших POI для каждой ячейки
            distances, indices = tree.query(crime_coords, k=min(n_nearest, len(category_poi)))
            
            # Сохраняем расстояния
            if n_nearest == 1:
                results[f'poi_{category_group}_dist_1'] = distances
            else:
                for i in range(min(n_nearest, len(category_poi))):
                    results[f'poi_{category_group}_dist_{i+1}'] = distances[:, i]
        
        return results
    
    def calculate_poi_weights(self, crime_df, poi_df):
        """
        Расчет взвешенной плотности POI с учетом расстояния
        
        Метод 3 (продвинутый): Взвешенная плотность с экспоненциальным затуханием
        W = Σ exp(-d/σ) для всех POI, где d - расстояние, σ - параметр масштаба
        """
        print("\nРасчет взвешенной плотности POI...")
        
        results = crime_df.copy()
        sigma = self.grid_size  # Параметр масштаба = размер ячейки
        
        # Координаты ячеек
        crime_coords = np.column_stack([crime_df['latitude'], crime_df['longitude']])
        
        for category_group, keywords in self.high_risk_categories.items():
            print(f"  Обработка категории: {category_group}")
            
            # Фильтруем POI по категории
            category_poi = poi_df[
                poi_df['category'].str.lower().str.contains('|'.join(keywords), na=False)
            ]
            
            if len(category_poi) == 0:
                results[f'poi_{category_group}_weighted'] = 0.0
                continue
            
            # Координаты POI
            poi_coords = np.column_stack([category_poi['latitude'], category_poi['longitude']])
            
            # Вычисляем взвешенную плотность для каждой ячейки
            weighted_density = []
            for crime_point in crime_coords:
                # Расстояния от ячейки до всех POI категории
                distances = np.linalg.norm(poi_coords - crime_point, axis=1)
                
                # Веса с экспоненциальным затуханием
                weights = np.exp(-distances / sigma)
                
                # Суммарный вес
                total_weight = np.sum(weights)
                weighted_density.append(total_weight)
            
            results[f'poi_{category_group}_weighted'] = weighted_density
        
        return results
    
    def create_all_poi_features(self, crime_df, poi_df):
        """
        Создание всех POI признаков
        """
        print("\n" + "="*60)
        print("Создание POI признаков")
        print("="*60)
        
        # Метод 1: Плотность (количество в ячейке)
        print("\n1. Плотность POI:")
        result_df = self.calculate_poi_density(crime_df, poi_df)
        
        # Метод 2: Расстояние до ближайших
        print("\n2. Расстояние до ближайших POI:")
        result_df = self.calculate_poi_distance(result_df, poi_df, n_nearest=3)
        
        # Метод 3: Взвешенная плотность
        print("\n3. Взвешенная плотность POI:")
        result_df = self.calculate_poi_weights(result_df, poi_df)
        
        print("\n" + "="*60)
        print(f"Создано {len([c for c in result_df.columns if 'poi_' in c])} POI признаков")
        print("="*60)
        
        return result_df


class WeatherFeatureEngineering:
    """
    Класс для создания признаков на основе погодных данных
    """
    
    def __init__(self):
        pass
    
    def load_weather_data(self, filepath):
        """
        Загрузка погодных данных
        
        Ожидаемый формат:
        - date: дата
        - temperature: температура (°C)
        - precipitation: осадки (мм)
        - humidity: влажность (%)
        - wind_speed: скорость ветра (м/с)
        """
        print("Загрузка погодных данных...")
        weather_df = pd.read_csv(filepath, parse_dates=['date'])
        return weather_df
    
    def aggregate_to_weekly(self, weather_df):
        """
        Агрегация ежедневных погодных данных в еженедельные
        """
        print("Агрегация погодных данных...")
        
        # Добавляем номер недели
        weather_df['year_week'] = weather_df['date'].dt.strftime('%Y-%U')
        
        # Агрегируем
        weekly_weather = weather_df.groupby('year_week').agg({
            'temperature': ['mean', 'max', 'min'],
            'precipitation': 'sum',
            'humidity': 'mean',
            'wind_speed': 'mean'
        })
        
        # Сброс индекса
        weekly_weather.columns = ['_'.join(col).strip() for col in weekly_weather.columns]
        weekly_weather = weekly_weather.reset_index()
        
        return weekly_weather
    
    def merge_with_crime_data(self, crime_df, weather_df):
        """
        Объединение погодных данных с данными о преступлениях
        """
        # Добавляем year_week в crime_df
        crime_df['year_week'] = pd.to_datetime(crime_df['date']).dt.strftime('%Y-%U')
        
        # Объединяем
        result_df = crime_df.merge(weather_df, on='year_week', how='left')
        
        return result_df


# Пример использования
if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║        Data Preparation Pipeline для POI интеграции           ║
    ╚════════════════════════════════════════════════════════════════╝
    
    Этот pipeline создаст следующие признаки:
    
    1. POI признаки (на основе Routine Activity Theory):
       ✓ Плотность POI по категориям (бары, рестораны и т.д.)
       ✓ Расстояние до ближайших POI
       ✓ Взвешенная плотность с учетом расстояния
    
    2. Погодные признаки:
       ✓ Средняя/макс/мин температура за неделю
       ✓ Общее количество осадков
       ✓ Средняя влажность и скорость ветра
    
    Использование:
    --------------
    
    # Шаг 1: Загрузка данных
    poi_eng = POIFeatureEngineering(grid_size=300)
    
    # Шаг 2: Интеграция POI
    crime_with_poi = poi_eng.create_all_poi_features(crime_df, poi_df)
    
    # Шаг 3: Добавление погоды (когда будет доступна)
    weather_eng = WeatherFeatureEngineering()
    final_df = weather_eng.merge_with_crime_data(crime_with_poi, weather_df)
    """)
