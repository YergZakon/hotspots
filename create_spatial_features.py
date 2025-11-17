"""
Создание Spatial Features для прогнозирования преступности
Реализация near-repeat victimization theory и пространственных зависимостей
"""

import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')


class SpatialFeatureEngineering:
    """Создание пространственных признаков для crime prediction"""

    def __init__(self, grid_size=300):
        """
        Args:
            grid_size: Размер ячейки в метрах (по умолчанию 300м)
        """
        self.grid_size = grid_size
        self.cell_neighbors = {}  # Кэш соседей для каждой ячейки

    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """
        Расстояние между двумя точками по формуле Haversine (в метрах)
        """
        R = 6371000  # Радиус Земли в метрах

        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))

        return R * c

    def get_neighbors(self, cell_id, cell_centers, k=8, max_distance=500):
        """
        Получить k ближайших соседних ячеек

        Args:
            cell_id: ID текущей ячейки
            cell_centers: DataFrame с колонками [cell_id, cell_lat_center, cell_lon_center]
            k: Количество соседей (8 = все стороны + диагонали)
            max_distance: Максимальное расстояние в метрах

        Returns:
            list: Список ID соседних ячеек
        """
        # Проверяем кэш
        cache_key = f"{cell_id}_{k}_{max_distance}"
        if cache_key in self.cell_neighbors:
            return self.cell_neighbors[cache_key]

        # Получаем координаты текущей ячейки
        current_cell = cell_centers[cell_centers['cell_id'] == cell_id]
        if len(current_cell) == 0:
            return []

        current_lat = current_cell['cell_lat_center'].iloc[0]
        current_lon = current_cell['cell_lon_center'].iloc[0]

        # Строим KD-tree для всех ячеек
        coords = cell_centers[['cell_lat_center', 'cell_lon_center']].values
        tree = cKDTree(coords)

        # Находим k+1 ближайших (включая саму ячейку)
        distances, indices = tree.query([current_lat, current_lon], k=k+1)

        # Исключаем саму ячейку и фильтруем по расстоянию
        neighbors = []
        for dist, idx in zip(distances[1:], indices[1:]):  # Пропускаем первый (сама ячейка)
            # Приблизительный перевод градусов в метры (для Астаны)
            dist_meters = dist * 111000  # 1 градус ≈ 111км на широте

            if dist_meters <= max_distance:
                neighbor_id = cell_centers.iloc[idx]['cell_id']
                neighbors.append(neighbor_id)

        # Кэшируем результат
        self.cell_neighbors[cache_key] = neighbors

        return neighbors

    def create_spatial_lag_features(self, df, lags=[1, 2, 4]):
        """
        Spatial lag features: среднее количество преступлений в соседних ячейках

        Args:
            df: DataFrame с колонками [cell_id, week_start, crime_count, cell_lat_center, cell_lon_center]
            lags: Количество недель назад для spatial lag

        Returns:
            DataFrame с добавленными spatial lag признаками
        """
        print("\nСоздание Spatial Lag Features...")
        print("Это займет несколько минут...")

        # Сортируем по времени
        df = df.sort_values(['cell_id', 'week_start'])

        # Получаем уникальные ячейки с координатами
        cell_centers = df[['cell_id', 'cell_lat_center', 'cell_lon_center']].drop_duplicates()

        print(f"  Всего уникальных ячеек: {len(cell_centers)}")

        # Создаем маппинг cell_id -> соседи (один раз)
        print("  Построение графа соседства...")
        cell_to_neighbors = {}
        for idx, row in cell_centers.iterrows():
            cell_id = row['cell_id']
            neighbors = self.get_neighbors(cell_id, cell_centers, k=8, max_distance=500)
            cell_to_neighbors[cell_id] = neighbors

        # Для каждой недели создаем маппинг cell_id -> crime_count
        print("  Расчет spatial lag...")

        for lag in lags:
            print(f"    Spatial lag {lag} недель...")

            # Создаем временной лаг (crime_count N недель назад)
            df[f'crime_count_lag_{lag}_temp'] = df.groupby('cell_id')['crime_count'].shift(lag)

            # Для каждой строки считаем среднее по соседям
            spatial_lag_values = []

            # Группируем по неделям для эффективности
            for week, week_df in df.groupby('week_start'):
                # Создаем маппинг cell_id -> crime_count для этой недели
                week_crime_map = dict(zip(week_df['cell_id'], week_df[f'crime_count_lag_{lag}_temp']))

                # Для каждой ячейки в этой неделе
                for cell_id in week_df['cell_id']:
                    neighbors = cell_to_neighbors.get(cell_id, [])

                    if len(neighbors) == 0:
                        spatial_lag_values.append(0.0)
                        continue

                    # Собираем crime_count соседей
                    neighbor_crimes = [
                        week_crime_map.get(n, 0.0)
                        for n in neighbors
                        if n in week_crime_map
                    ]

                    # Среднее по соседям
                    if len(neighbor_crimes) > 0:
                        spatial_lag = np.mean(neighbor_crimes)
                    else:
                        spatial_lag = 0.0

                    spatial_lag_values.append(spatial_lag)

            # Добавляем признак
            df[f'spatial_lag_{lag}'] = spatial_lag_values

            # Удаляем временный признак
            df = df.drop(f'crime_count_lag_{lag}_temp', axis=1)

        print(f"  ✓ Создано {len(lags)} spatial lag признаков")

        return df

    def create_spatial_decay_features(self, df, decay_distances=[300, 600, 900]):
        """
        Distance decay features: взвешенное влияние соседних ячеек

        Формула: weight = exp(-distance / decay_distance)

        Args:
            df: DataFrame
            decay_distances: Расстояния затухания в метрах

        Returns:
            DataFrame с добавленными distance decay признаками
        """
        print("\nСоздание Distance Decay Features...")

        # Получаем уникальные ячейки с координатами
        cell_centers = df[['cell_id', 'cell_lat_center', 'cell_lon_center']].drop_duplicates()

        # Для каждого расстояния затухания
        for decay_dist in decay_distances:
            print(f"  Decay distance {decay_dist}м...")

            decay_values = []

            # Группируем по неделям
            for week, week_df in df.groupby('week_start'):
                # Маппинг cell_id -> crime_count
                week_crime_map = dict(zip(week_df['cell_id'], week_df['crime_count']))

                # Для каждой ячейки
                for cell_id in week_df['cell_id']:
                    # Получаем координаты текущей ячейки
                    current_cell = cell_centers[cell_centers['cell_id'] == cell_id]
                    if len(current_cell) == 0:
                        decay_values.append(0.0)
                        continue

                    current_lat = current_cell['cell_lat_center'].iloc[0]
                    current_lon = current_cell['cell_lon_center'].iloc[0]

                    # Находим всех соседей в радиусе decay_dist * 2
                    neighbors = self.get_neighbors(
                        cell_id, cell_centers,
                        k=20,
                        max_distance=decay_dist * 2
                    )

                    # Взвешенная сумма преступлений
                    weighted_sum = 0.0
                    total_weight = 0.0

                    for neighbor_id in neighbors:
                        if neighbor_id not in week_crime_map:
                            continue

                        # Расстояние до соседа
                        neighbor_cell = cell_centers[cell_centers['cell_id'] == neighbor_id]
                        if len(neighbor_cell) == 0:
                            continue

                        neighbor_lat = neighbor_cell['cell_lat_center'].iloc[0]
                        neighbor_lon = neighbor_cell['cell_lon_center'].iloc[0]

                        distance = self.haversine_distance(
                            current_lat, current_lon,
                            neighbor_lat, neighbor_lon
                        )

                        # Вес с экспоненциальным затуханием
                        weight = np.exp(-distance / decay_dist)

                        # Взвешенная сумма
                        weighted_sum += weight * week_crime_map[neighbor_id]
                        total_weight += weight

                    # Нормализованное значение
                    if total_weight > 0:
                        decay_value = weighted_sum / total_weight
                    else:
                        decay_value = 0.0

                    decay_values.append(decay_value)

            # Добавляем признак
            df[f'spatial_decay_{decay_dist}m'] = decay_values

        print(f"  ✓ Создано {len(decay_distances)} distance decay признаков")

        return df

    def create_hotspot_features(self, df, percentile=90):
        """
        Hotspot features: расстояние до ближайшего hot spot

        Hot spot = ячейка с crime_count > percentile

        Args:
            df: DataFrame
            percentile: Процентиль для определения hot spot

        Returns:
            DataFrame с добавленными hotspot признаками
        """
        print("\nСоздание Hotspot Features...")

        cell_centers = df[['cell_id', 'cell_lat_center', 'cell_lon_center']].drop_duplicates()

        distance_to_hotspot = []
        is_near_hotspot = []

        # Для каждой недели
        for week, week_df in df.groupby('week_start'):
            # Определяем hot spots для этой недели
            hotspot_threshold = week_df['crime_count'].quantile(percentile / 100)
            hotspots = week_df[week_df['crime_count'] >= hotspot_threshold]['cell_id'].values

            if len(hotspots) == 0:
                # Нет hot spots на этой неделе
                for _ in range(len(week_df)):
                    distance_to_hotspot.append(999999.0)  # Большое число
                    is_near_hotspot.append(0)
                continue

            # Координаты hot spots
            hotspot_coords = cell_centers[cell_centers['cell_id'].isin(hotspots)][
                ['cell_lat_center', 'cell_lon_center']
            ].values

            # KD-tree для hot spots
            if len(hotspot_coords) > 0:
                hotspot_tree = cKDTree(hotspot_coords)
            else:
                hotspot_tree = None

            # Для каждой ячейки в этой неделе
            for cell_id in week_df['cell_id']:
                current_cell = cell_centers[cell_centers['cell_id'] == cell_id]
                if len(current_cell) == 0:
                    distance_to_hotspot.append(999999.0)
                    is_near_hotspot.append(0)
                    continue

                current_lat = current_cell['cell_lat_center'].iloc[0]
                current_lon = current_cell['cell_lon_center'].iloc[0]

                if hotspot_tree is not None:
                    # Расстояние до ближайшего hot spot
                    dist, idx = hotspot_tree.query([current_lat, current_lon])
                    dist_meters = dist * 111000  # Приблизительно

                    distance_to_hotspot.append(dist_meters)
                    is_near_hotspot.append(1 if dist_meters < 600 else 0)  # В пределах 600м
                else:
                    distance_to_hotspot.append(999999.0)
                    is_near_hotspot.append(0)

        df['distance_to_hotspot'] = distance_to_hotspot
        df['is_near_hotspot'] = is_near_hotspot

        print(f"  ✓ Создано 2 hotspot признака")

        return df


def main():
    """Основная функция"""

    print("="*80)
    print("СОЗДАНИЕ SPATIAL FEATURES")
    print("="*80)

    # ========== ЭТАП 1: ЗАГРУЗКА ДАННЫХ ==========
    print("\n" + "="*80)
    print("ЭТАП 1: ЗАГРУЗКА ДАННЫХ")
    print("="*80)

    print("\nЗагрузка данных...")
    df = pd.read_csv('FINAL_data_with_all_features.csv')
    print(f"Загружено: {len(df):,} записей")

    # Проверяем наличие необходимых колонок
    required_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
    missing_cols = [c for c in required_cols if c not in df.columns]

    if missing_cols:
        print(f"❌ Отсутствуют колонки: {missing_cols}")
        return

    df['week_start'] = pd.to_datetime(df['week_start'])

    # ========== ЭТАП 2: СОЗДАНИЕ SPATIAL FEATURES ==========
    print("\n" + "="*80)
    print("ЭТАП 2: СОЗДАНИЕ SPATIAL FEATURES")
    print("="*80)

    spatial_eng = SpatialFeatureEngineering(grid_size=300)

    # 1. Spatial Lag Features
    df = spatial_eng.create_spatial_lag_features(df, lags=[1, 2, 4])

    # 2. Distance Decay Features
    df = spatial_eng.create_spatial_decay_features(df, decay_distances=[300, 600, 900])

    # 3. Hotspot Features
    df = spatial_eng.create_hotspot_features(df, percentile=90)

    # ========== ЭТАП 3: СТАТИСТИКА ==========
    print("\n" + "="*80)
    print("ЭТАП 3: СТАТИСТИКА SPATIAL FEATURES")
    print("="*80)

    spatial_features = [c for c in df.columns if any(
        x in c for x in ['spatial_lag_', 'spatial_decay_', 'hotspot', 'is_near_hotspot']
    )]

    print(f"\nСоздано {len(spatial_features)} spatial признаков:")
    for feat in spatial_features:
        mean_val = df[feat].mean()
        std_val = df[feat].std()
        print(f"  {feat:30s}: mean={mean_val:8.4f}, std={std_val:8.4f}")

    # ========== ЭТАП 4: СОХРАНЕНИЕ ==========
    print("\n" + "="*80)
    print("ЭТАП 4: СОХРАНЕНИЕ")
    print("="*80)

    output_file = 'FINAL_data_with_spatial_features.csv'
    df.to_csv(output_file, index=False)

    print(f"\n✓ Сохранено: {output_file}")
    print(f"  Записей: {len(df):,}")
    print(f"  Признаков: {len(df.columns)}")

    # Статистика всех групп признаков
    print("\n" + "="*80)
    print("ФИНАЛЬНАЯ СТАТИСТИКА ПРИЗНАКОВ")
    print("="*80)

    all_cols = list(df.columns)
    lag_features = [c for c in all_cols if any(x in c for x in ['lag_', 'rolling_', 'ema_']) and 'spatial' not in c]
    poi_features = [c for c in all_cols if 'poi_' in c]
    temporal_features = [c for c in all_cols if any(x in c for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter', 'season'])]
    weather_features = [c for c in all_cols if any(x in c.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort'])]
    crime_type_features = [c for c in all_cols if c.startswith('crime_') and c != 'crime_count']
    spatial_features_final = [c for c in all_cols if any(x in c for x in ['spatial_lag_', 'spatial_decay_', 'hotspot', 'is_near_hotspot'])]

    print(f"\nГруппы признаков:")
    print(f"  Временные:      {len(temporal_features)}")
    print(f"  Лаговые:        {len(lag_features)}")
    print(f"  SPATIAL (NEW):  {len(spatial_features_final)}")  # <-- НОВОЕ!
    print(f"  POI:            {len(poi_features)}")
    print(f"  Погодные:       {len(weather_features)}")
    print(f"  Типы преступл.: {len(crime_type_features)}")
    print(f"  {'='*40}")
    print(f"  ВСЕГО:          {len(all_cols)}")

    print("\n" + "="*80)
    print("✓✓✓ SPATIAL FEATURES СОЗДАНЫ! ✓✓✓")
    print("="*80)

    print("\nСледующие шаги:")
    print("  1. Пересоздать train/test split:")
    print("     python create_final_dataset.py (используйте новый файл)")
    print("  2. Добавить lag features:")
    print("     python add_lag_features.py (используйте новый файл)")
    print("  3. Переобучить модель с spatial features:")
    print("     python train_baseline_model.py")
    print("  4. Ожидаемое улучшение PAI: +10-15% → PAI @20% > 5.5")


if __name__ == "__main__":
    main()
