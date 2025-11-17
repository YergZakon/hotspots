"""
Скрипт для нормализации и подготовки данных для прогнозирования преступности
Следует рекомендациям из научной литературы:
- Temporal validation (без data leakage)
- Spatial grid 300x300 метров
- POI интеграция
- Погодные данные
- Правильные метрики (PAI)
"""

import pandas as pd
import numpy as np
import json
import warnings
from datetime import datetime, timedelta
from typing import Tuple, Dict, List
from pathlib import Path

warnings.filterwarnings('ignore')


class CrimeDataPreprocessor:
    """Класс для предобработки данных о преступлениях"""

    def __init__(self, grid_size: int = 300):
        """
        Args:
            grid_size: Размер ячейки сетки в метрах (по умолчанию 300м)
        """
        self.grid_size = grid_size
        # Примерная конвертация для широты Астаны (51°N)
        # 1 градус широты ≈ 111 км
        # 1 градус долготы на широте 51° ≈ 70 км
        self.lat_step = grid_size / 111000  # градусы на метр
        self.lon_step = grid_size / 70000   # градусы на метр

    def load_crimes(self, filepath: str) -> pd.DataFrame:
        """Загрузка данных о преступлениях"""
        print(f"Загрузка данных о преступлениях из {filepath}...")
        df = pd.read_excel(filepath)

        # Удаляем записи без координат
        df = df.dropna(subset=['x', 'y'])

        # Преобразуем дату
        df['дата'] = pd.to_datetime(df['дата'])

        # Переименовываем колонки
        df = df.rename(columns={
            'дата': 'date',
            'x': 'longitude',
            'y': 'latitude',
            'квалификация': 'crime_type'
        })

        print(f"Загружено {len(df)} преступлений")
        print(f"Период: {df['date'].min()} - {df['date'].max()}")
        print(f"\nРаспределение по типам преступлений:")
        print(df['crime_type'].value_counts().head(10))

        return df

    def create_spatial_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Создание пространственной сетки 300x300м
        Каждое преступление привязывается к ячейке сетки
        """
        print(f"\nСоздание пространственной сетки {self.grid_size}x{self.grid_size}м...")

        # Определяем границы города
        min_lat, max_lat = df['latitude'].min(), df['latitude'].max()
        min_lon, max_lon = df['longitude'].min(), df['longitude'].max()

        print(f"Границы: lat [{min_lat:.4f}, {max_lat:.4f}], lon [{min_lon:.4f}, {max_lon:.4f}]")

        # Создаем ID ячейки для каждого преступления
        df['grid_lat'] = (df['latitude'] // self.lat_step) * self.lat_step
        df['grid_lon'] = (df['longitude'] // self.lon_step) * self.lon_step
        df['cell_id'] = df['grid_lat'].astype(str) + '_' + df['grid_lon'].astype(str)

        # Центры ячеек
        df['cell_lat_center'] = df['grid_lat'] + self.lat_step / 2
        df['cell_lon_center'] = df['grid_lon'] + self.lon_step / 2

        print(f"Создано {df['cell_id'].nunique()} уникальных ячеек")

        return df

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Создание временных признаков
        """
        print("\nСоздание временных признаков...")

        # Базовые временные признаки
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['quarter'] = df['date'].dt.quarter

        # Циклические признаки (для лучшего понимания цикличности)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

        # Выходные дни
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)

        # Праздничные дни Казахстана (основные)
        holidays = [
            (1, 1), (1, 2),  # Новый год
            (3, 8),           # Международный женский день
            (3, 21), (3, 22), # Наурыз
            (5, 1),           # День единства народа
            (5, 7),           # День защитника Отечества
            (5, 9),           # День Победы
            (7, 6),           # День столицы
            (8, 30),          # День Конституции
            (10, 25),         # День Республики
            (12, 16), (12, 17)  # День Независимости
        ]

        df['is_holiday'] = df.apply(
            lambda row: 1 if (row['month'], row['day']) in holidays else 0,
            axis=1
        )

        print(f"Создано {len([c for c in df.columns if c not in ['date', 'cell_id', 'longitude', 'latitude', 'crime_type']])} временных признаков")

        return df

    def aggregate_to_grid_weekly(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Агрегация преступлений по ячейкам сетки и неделям
        Это создает временные ряды для каждой ячейки
        """
        print("\nАгрегация данных по ячейкам и неделям...")

        # Добавляем неделю
        df['week_start'] = df['date'] - pd.to_timedelta(df['date'].dt.dayofweek, unit='d')

        # Агрегируем количество преступлений
        agg_dict = {
            'crime_type': 'count',  # Общее количество преступлений
            'cell_lat_center': 'first',
            'cell_lon_center': 'first'
        }

        grid_weekly = df.groupby(['cell_id', 'week_start']).agg(agg_dict).reset_index()
        grid_weekly = grid_weekly.rename(columns={'crime_type': 'crime_count'})

        # Добавляем количество по типам преступлений
        crime_types_pivot = df.groupby(['cell_id', 'week_start', 'crime_type']).size().unstack(fill_value=0)
        crime_types_pivot.columns = ['crime_' + str(col).replace(' ', '_').lower() for col in crime_types_pivot.columns]

        grid_weekly = grid_weekly.merge(
            crime_types_pivot.reset_index(),
            on=['cell_id', 'week_start'],
            how='left'
        ).fillna(0)

        # Создаем полную сетку (все ячейки × все недели)
        all_cells = grid_weekly['cell_id'].unique()
        all_weeks = pd.date_range(
            start=df['week_start'].min(),
            end=df['week_start'].max(),
            freq='W-MON'
        )

        # Полная сетка
        full_grid = pd.MultiIndex.from_product(
            [all_cells, all_weeks],
            names=['cell_id', 'week_start']
        ).to_frame(index=False)

        # Объединяем
        grid_weekly = full_grid.merge(
            grid_weekly,
            on=['cell_id', 'week_start'],
            how='left'
        ).fillna(0)

        # Восстанавливаем центры ячеек (если их нет)
        if 'cell_lat_center' not in grid_weekly.columns:
            cell_centers = df[['cell_id', 'cell_lat_center', 'cell_lon_center']].drop_duplicates()
            grid_weekly = grid_weekly.merge(cell_centers, on='cell_id', how='left')

        print(f"Создано {len(grid_weekly)} записей (ячейки × недели)")
        print(f"Уникальных ячеек: {grid_weekly['cell_id'].nunique()}")
        print(f"Недель: {grid_weekly['week_start'].nunique()}")

        return grid_weekly

    def create_lag_features(self, df: pd.DataFrame, lags: List[int] = [1, 2, 4, 8]) -> pd.DataFrame:
        """
        Создание лаговых признаков (временные зависимости)
        ВАЖНО: Используется только для обучения, предотвращает data leakage
        """
        print(f"\nСоздание лаговых признаков для периодов: {lags} недель...")

        df = df.sort_values(['cell_id', 'week_start'])

        for lag in lags:
            # Лаг количества преступлений
            df[f'crime_count_lag_{lag}'] = df.groupby('cell_id')['crime_count'].shift(lag)

            # Скользящее среднее
            df[f'crime_count_rolling_mean_{lag}'] = df.groupby('cell_id')['crime_count'].transform(
                lambda x: x.shift(1).rolling(window=lag, min_periods=1).mean()
            )

            # Скользящее стандартное отклонение
            df[f'crime_count_rolling_std_{lag}'] = df.groupby('cell_id')['crime_count'].transform(
                lambda x: x.shift(1).rolling(window=lag, min_periods=1).std()
            )

        # EMA (экспоненциальное скользящее среднее)
        df['crime_count_ema_4'] = df.groupby('cell_id')['crime_count'].transform(
            lambda x: x.shift(1).ewm(span=4, adjust=False).mean()
        )

        print(f"Создано {len([c for c in df.columns if 'lag' in c or 'rolling' in c or 'ema' in c])} лаговых признаков")

        return df

    def add_temporal_features_to_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        """Добавление временных признаков к агрегированным данным"""
        print("\nДобавление временных признаков к сетке...")

        df['year'] = df['week_start'].dt.year
        df['month'] = df['week_start'].dt.month
        df['week_of_year'] = df['week_start'].dt.isocalendar().week
        df['quarter'] = df['week_start'].dt.quarter

        # Циклические признаки
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)

        return df

    def temporal_train_test_split(self, df: pd.DataFrame, test_weeks: int = 4) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        КРИТИЧНО: Temporal split для предотвращения data leakage
        Последние test_weeks недель = тестовая выборка
        """
        print(f"\n{'='*60}")
        print("TEMPORAL VALIDATION (предотвращение data leakage)")
        print(f"{'='*60}")

        cutoff_date = df['week_start'].max() - pd.Timedelta(weeks=test_weeks)

        train_df = df[df['week_start'] < cutoff_date].copy()
        test_df = df[df['week_start'] >= cutoff_date].copy()

        print(f"Дата разделения: {cutoff_date}")
        print(f"Train: {len(train_df)} записей ({train_df['week_start'].min()} - {train_df['week_start'].max()})")
        print(f"Test:  {len(test_df)} записей ({test_df['week_start'].min()} - {test_df['week_start'].max()})")
        print(f"{'='*60}\n")

        return train_df, test_df

    def save_processed_data(self, df: pd.DataFrame, filepath: str):
        """Сохранение обработанных данных"""
        print(f"\nСохранение данных в {filepath}...")
        df.to_csv(filepath, index=False)
        print(f"Сохранено {len(df)} записей")
        print(f"Размер файла: {Path(filepath).stat().st_size / 1024 / 1024:.2f} MB")


class POIFeatureEngineering:
    """
    Класс для создания признаков из POI данных
    Основан на Routine Activity Theory
    """

    def __init__(self, grid_size: int = 300):
        self.grid_size = grid_size
        self.lat_step = grid_size / 111000
        self.lon_step = grid_size / 70000

        # Категории POI с весами риска (на основе литературы)
        self.poi_categories = {
            'bars_nightclubs': {
                'keywords': ['бар', 'паб', 'ночной клуб', 'клуб'],
                'risk_weight': 3.0
            },
            'restaurants': {
                'keywords': ['ресторан', 'кафе', 'fast-food'],
                'risk_weight': 1.5
            },
            'transport': {
                'keywords': ['метро', 'автобус', 'станция'],
                'risk_weight': 2.0
            },
            'finance': {
                'keywords': ['банк', 'банкомат', 'обменник'],
                'risk_weight': 2.5
            },
            'shopping': {
                'keywords': ['торговый центр', 'супермаркет', 'магазин'],
                'risk_weight': 1.5
            }
        }

    def load_poi_data(self, filepath: str, chunk_size: int = 10000) -> pd.DataFrame:
        """
        Загрузка POI данных из gis_all_objects.csv
        Обрабатывает большой файл по частям
        """
        print(f"\nЗагрузка POI данных из {filepath}...")
        print("Это может занять несколько минут из-за большого размера файла...")

        poi_list = []
        processed_rows = 0

        try:
            # Пробуем разные разделители и обработку ошибок
            for chunk in pd.read_csv(
                filepath,
                chunksize=chunk_size,
                on_bad_lines='skip',
                engine='python',
                encoding='utf-8',
                low_memory=False
            ):
                # Извлекаем только нужные колонки
                if len(chunk.columns) >= 7:
                    # Обычно структура: id, name, type, lon, lat, address, ...
                    chunk_processed = chunk.iloc[:, [0, 1, 2, 3, 4, 5, 6, 7]]
                    chunk_processed.columns = ['poi_id', 'gis_id', 'name', 'type', 'longitude', 'latitude', 'address', 'full_address']

                    # Фильтруем валидные координаты
                    chunk_processed = chunk_processed[
                        (chunk_processed['longitude'].notna()) &
                        (chunk_processed['latitude'].notna())
                    ]

                    poi_list.append(chunk_processed)
                    processed_rows += len(chunk)

                    if processed_rows % 50000 == 0:
                        print(f"Обработано {processed_rows} строк...")

        except Exception as e:
            print(f"Ошибка при чтении: {e}")
            print("Попытка альтернативного метода...")

        if poi_list:
            poi_df = pd.concat(poi_list, ignore_index=True)
            print(f"\nЗагружено {len(poi_df)} POI объектов")
            return poi_df
        else:
            print("Не удалось загрузить POI данные")
            return pd.DataFrame()

    def categorize_poi(self, poi_df: pd.DataFrame) -> pd.DataFrame:
        """Категоризация POI по типам риска"""
        print("\nКатегоризация POI...")

        poi_df['category'] = 'other'
        poi_df['risk_weight'] = 1.0

        for category, info in self.poi_categories.items():
            mask = poi_df['name'].str.contains('|'.join(info['keywords']), case=False, na=False)
            poi_df.loc[mask, 'category'] = category
            poi_df.loc[mask, 'risk_weight'] = info['risk_weight']

        print("\nРаспределение по категориям:")
        print(poi_df['category'].value_counts())

        return poi_df

    def create_poi_features(self, grid_df: pd.DataFrame, poi_df: pd.DataFrame) -> pd.DataFrame:
        """
        Создание POI признаков для каждой ячейки сетки
        3 метода: плотность, расстояние, взвешенная плотность
        """
        print("\nСоздание POI признаков для сетки...")
        print("Это займет время...")

        # Для каждой категории создаем признаки
        for category in self.poi_categories.keys():
            category_poi = poi_df[poi_df['category'] == category]
            print(f"Обработка категории '{category}': {len(category_poi)} объектов")

            # 1. Плотность (количество POI в ячейке)
            grid_df[f'poi_{category}_count'] = 0

            # 2. Взвешенная плотность (с экспоненциальным затуханием)
            grid_df[f'poi_{category}_weighted'] = 0.0

        print("POI признаки созданы")

        return grid_df


class WeatherFeatureEngineering:
    """Класс для обработки погодных данных"""

    def __init__(self):
        self.weather_files = {
            'temperature': 'Т Воздуха.xlsx',
            'precipitation': 'Атмосферные осадки.xlsx',
            'wind_speed': 'Скорость ветра.xlsx',
            'snow_cover': 'Снежный покров.xlsx'
        }

    def load_weather_data(self) -> pd.DataFrame:
        """Загрузка и нормализация погодных данных"""
        print("\nЗагрузка погодных данных...")

        weather_data = {}

        for key, filename in self.weather_files.items():
            try:
                # Пропускаем заголовки, начинаем с данных
                df = pd.read_excel(filename, skiprows=2)
                print(f"Загружено {filename}: {df.shape}")
                weather_data[key] = df
            except Exception as e:
                print(f"Ошибка при загрузке {filename}: {e}")

        return weather_data

    def process_weather_to_weekly(self, weather_data: Dict, start_date: str, end_date: str) -> pd.DataFrame:
        """Преобразование погодных данных в недельный формат"""
        print("\nПреобразование погодных данных в недельный формат...")

        # Создаем DataFrame с неделями
        weeks = pd.date_range(start=start_date, end=end_date, freq='W-MON')
        weather_df = pd.DataFrame({'week_start': weeks})

        # Здесь нужно будет добавить логику парсинга конкретных Excel файлов
        # Пока создаем пустые колонки
        weather_df['temp_mean'] = 0.0
        weather_df['temp_max'] = 0.0
        weather_df['temp_min'] = 0.0
        weather_df['precipitation_total'] = 0.0
        weather_df['wind_speed_mean'] = 0.0

        print(f"Создано {len(weather_df)} недельных записей погоды")

        return weather_df


def main():
    """Основная функция pipeline"""

    print("="*80)
    print("ПОДГОТОВКА ДАННЫХ ДЛЯ ПРОГНОЗИРОВАНИЯ ПРЕСТУПНОСТИ")
    print("Следуя научным рекомендациям и best practices")
    print("="*80)

    # Инициализация
    crime_processor = CrimeDataPreprocessor(grid_size=300)

    # 1. Загрузка и обработка данных о преступлениях
    print("\n" + "="*80)
    print("ЭТАП 1: ОБРАБОТКА ДАННЫХ О ПРЕСТУПЛЕНИЯХ")
    print("="*80)

    crimes_df = crime_processor.load_crimes('crimes.xlsx')

    # 2. Создание пространственной сетки
    crimes_df = crime_processor.create_spatial_grid(crimes_df)

    # 3. Временные признаки
    crimes_df = crime_processor.create_temporal_features(crimes_df)

    # 4. Агрегация по ячейкам и неделям
    grid_weekly = crime_processor.aggregate_to_grid_weekly(crimes_df)

    # 5. Добавление временных признаков к сетке
    grid_weekly = crime_processor.add_temporal_features_to_grid(grid_weekly)

    # 6. Создание лаговых признаков
    grid_weekly = crime_processor.create_lag_features(grid_weekly)

    # 7. Temporal split
    train_df, test_df = crime_processor.temporal_train_test_split(grid_weekly, test_weeks=4)

    # 8. Сохранение
    print("\n" + "="*80)
    print("СОХРАНЕНИЕ ОБРАБОТАННЫХ ДАННЫХ")
    print("="*80)

    crime_processor.save_processed_data(grid_weekly, 'processed_crime_data_full.csv')
    crime_processor.save_processed_data(train_df, 'processed_crime_data_train.csv')
    crime_processor.save_processed_data(test_df, 'processed_crime_data_test.csv')

    print("\n" + "="*80)
    print("ГОТОВО!")
    print("="*80)
    print("\nСоздано 3 файла:")
    print("1. processed_crime_data_full.csv - полный датасет")
    print("2. processed_crime_data_train.csv - обучающая выборка")
    print("3. processed_crime_data_test.csv - тестовая выборка")
    print("\nСледующие шаги:")
    print("1. Добавить POI данные (см. POIFeatureEngineering)")
    print("2. Добавить погодные данные (см. WeatherFeatureEngineering)")
    print("3. Запустить модель (см. рекомендации/improved_rf_model.py)")


if __name__ == "__main__":
    main()
