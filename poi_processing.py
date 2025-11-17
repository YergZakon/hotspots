"""
Скрипт для обработки POI данных из gis_all_objects.csv
Создает признаки на основе Routine Activity Theory
"""

import pandas as pd
import numpy as np
import json
from scipy.spatial import cKDTree
from typing import Dict, List
import warnings

warnings.filterwarnings('ignore')


class POIProcessor:
    """Улучшенный процессор POI данных"""

    def __init__(self, grid_size: int = 300):
        self.grid_size = grid_size

        # Категории POI с ключевыми словами (на русском для 2GIS)
        self.poi_categories = {
            'bars_nightclubs': {
                'keywords': ['бар', 'паб', 'пивная', 'ночной клуб', 'караоке'],
                'risk_weight': 3.0,
                'description': 'Бары, пабы, ночные клубы'
            },
            'restaurants_cafes': {
                'keywords': ['ресторан', 'кафе', 'столовая', 'кофейня'],
                'risk_weight': 1.5,
                'description': 'Рестораны и кафе'
            },
            'fast_food': {
                'keywords': ['фаст-фуд', 'фастфуд', 'fast food', 'макдоналдс', 'kfc'],
                'risk_weight': 1.8,
                'description': 'Заведения быстрого питания'
            },
            'transport_stations': {
                'keywords': ['станция', 'остановка', 'вокзал', 'аэропорт'],
                'risk_weight': 2.0,
                'description': 'Транспортные узлы'
            },
            'banks_atm': {
                'keywords': ['банк', 'банкомат', 'касса', 'обмен валют'],
                'risk_weight': 2.5,
                'description': 'Банки и банкоматы'
            },
            'shopping_malls': {
                'keywords': ['торговый центр', 'тц', 'молл', 'mall'],
                'risk_weight': 1.8,
                'description': 'Торговые центры'
            },
            'supermarkets': {
                'keywords': ['супермаркет', 'магазин', 'маркет', 'гипермаркет'],
                'risk_weight': 1.5,
                'description': 'Супермаркеты и магазины'
            },
            'entertainment': {
                'keywords': ['развлечен', 'кинотеатр', 'боулинг', 'бильярд', 'игровой'],
                'risk_weight': 2.0,
                'description': 'Развлекательные заведения'
            },
            'hotels': {
                'keywords': ['гостиница', 'отель', 'хостел', 'hotel'],
                'risk_weight': 1.7,
                'description': 'Гостиницы и отели'
            },
            'schools': {
                'keywords': ['школа', 'лицей', 'гимназия', 'колледж'],
                'risk_weight': 0.8,
                'description': 'Образовательные учреждения'
            }
        }

    def load_and_parse_poi(self, filepath: str) -> pd.DataFrame:
        """
        Загрузка POI данных из CSV
        Обрабатывает сложную структуру 2GIS данных
        """
        print(f"\nЗагрузка POI данных из {filepath}...")
        print("Это может занять несколько минут...")

        poi_records = []
        errors = 0
        processed = 0

        try:
            # Читаем файл построчно для лучшего контроля
            with open(filepath, 'r', encoding='utf-8') as f:
                header = f.readline()  # Пропускаем заголовок

                for i, line in enumerate(f):
                    try:
                        # Разбиваем строку
                        parts = line.strip().split(',', maxsplit=7)

                        if len(parts) >= 8:
                            poi_id = parts[0]
                            gis_id = parts[1]
                            name = parts[2].replace('"', '')
                            poi_type = parts[3]
                            lon = float(parts[4])
                            lat = float(parts[5])
                            address = parts[6].replace('"', '')

                            # Парсим JSON данные если есть
                            rubrics = []
                            if len(parts) > 8:
                                try:
                                    # Извлекаем рубрики из части строки
                                    rubric_part = parts[8]
                                    if rubric_part and rubric_part != '{}':
                                        rubrics = [rubric_part]
                                except:
                                    pass

                            poi_records.append({
                                'poi_id': poi_id,
                                'gis_id': gis_id,
                                'name': name,
                                'type': poi_type,
                                'longitude': lon,
                                'latitude': lat,
                                'address': address,
                                'rubrics': ','.join(rubrics)
                            })

                            processed += 1

                            if processed % 10000 == 0:
                                print(f"Обработано {processed} POI объектов...")

                    except Exception as e:
                        errors += 1
                        if errors < 10:  # Показываем первые ошибки
                            pass  # Тихо пропускаем

                    # Ограничиваем для тестирования (можно убрать)
                    if processed >= 100000:
                        print(f"Достигнут лимит обработки: {processed} объектов")
                        break

        except Exception as e:
            print(f"Критическая ошибка: {e}")

        if poi_records:
            poi_df = pd.DataFrame(poi_records)
            print(f"\nУспешно загружено: {len(poi_df)} POI объектов")
            print(f"Ошибок при парсинге: {errors}")
            return poi_df
        else:
            print("Не удалось загрузить POI данные!")
            return pd.DataFrame()

    def categorize_poi(self, poi_df: pd.DataFrame) -> pd.DataFrame:
        """Категоризация POI по типам риска"""

        if len(poi_df) == 0:
            print("POI датафрейм пуст!")
            return poi_df

        print("\nКатегоризация POI...")

        poi_df['category'] = 'other'
        poi_df['risk_weight'] = 1.0

        # Категоризируем по ключевым словам в названии и рубриках
        for category, info in self.poi_categories.items():
            # Ищем в названии
            name_mask = poi_df['name'].str.contains(
                '|'.join(info['keywords']),
                case=False,
                na=False,
                regex=True
            )

            # Ищем в рубриках
            rubric_mask = poi_df['rubrics'].str.contains(
                '|'.join(info['keywords']),
                case=False,
                na=False,
                regex=True
            )

            # Объединяем маски
            mask = name_mask | rubric_mask

            poi_df.loc[mask, 'category'] = category
            poi_df.loc[mask, 'risk_weight'] = info['risk_weight']

        print("\nРаспределение POI по категориям риска:")
        category_counts = poi_df['category'].value_counts()
        for cat, count in category_counts.items():
            if cat in self.poi_categories:
                desc = self.poi_categories[cat]['description']
                weight = self.poi_categories[cat]['risk_weight']
                print(f"  {cat:25s} ({desc:30s}): {count:6d} (вес: {weight})")
            else:
                print(f"  {cat:25s}: {count:6d}")

        return poi_df

    def create_poi_density_features(
        self,
        grid_df: pd.DataFrame,
        poi_df: pd.DataFrame,
        radius_meters: float = 500
    ) -> pd.DataFrame:
        """
        Создание признаков плотности POI для каждой ячейки
        Метод 1: Подсчет POI в радиусе
        """

        if len(poi_df) == 0:
            print("POI данные отсутствуют, пропускаем создание признаков")
            return grid_df

        print(f"\nСоздание признаков плотности POI (радиус {radius_meters}м)...")

        # Конвертируем радиус в градусы (примерно)
        lat_radius = radius_meters / 111000
        lon_radius = radius_meters / 70000  # для широты Астаны

        # Для каждой категории
        for category in list(self.poi_categories.keys()) + ['other']:
            category_poi = poi_df[poi_df['category'] == category]

            if len(category_poi) == 0:
                grid_df[f'poi_{category}_count'] = 0
                continue

            print(f"  Обработка категории '{category}': {len(category_poi)} объектов")

            # Создаем KD-дерево для быстрого поиска ближайших соседей
            poi_coords = category_poi[['latitude', 'longitude']].values
            tree = cKDTree(poi_coords)

            # Для каждой уникальной ячейки считаем количество POI
            counts = []
            unique_cells = grid_df[['cell_lat_center', 'cell_lon_center']].drop_duplicates()

            for _, row in unique_cells.iterrows():
                cell_coords = np.array([row['cell_lat_center'], row['cell_lon_center']])

                # Находим все POI в радиусе
                indices = tree.query_ball_point(
                    cell_coords,
                    r=max(lat_radius, lon_radius)
                )

                counts.append({
                    'cell_lat_center': row['cell_lat_center'],
                    'cell_lon_center': row['cell_lon_center'],
                    f'poi_{category}_count': len(indices)
                })

            counts_df = pd.DataFrame(counts)

            # Объединяем с основным датафреймом
            grid_df = grid_df.merge(
                counts_df,
                on=['cell_lat_center', 'cell_lon_center'],
                how='left'
            )
            grid_df[f'poi_{category}_count'] = grid_df[f'poi_{category}_count'].fillna(0)

        print(f"Создано {len([c for c in grid_df.columns if 'poi_' in c and '_count' in c])} признаков плотности")

        return grid_df

    def create_poi_distance_features(
        self,
        grid_df: pd.DataFrame,
        poi_df: pd.DataFrame,
        k_nearest: int = 3
    ) -> pd.DataFrame:
        """
        Создание признаков расстояния до ближайших POI
        Метод 2: Расстояние до k ближайших POI каждой категории
        """

        if len(poi_df) == 0:
            print("POI данные отсутствуют, пропускаем создание признаков расстояния")
            return grid_df

        print(f"\nСоздание признаков расстояния до {k_nearest} ближайших POI...")

        # Для каждой категории высокого риска
        high_risk_categories = [cat for cat, info in self.poi_categories.items() if info['risk_weight'] >= 2.0]

        for category in high_risk_categories:
            category_poi = poi_df[poi_df['category'] == category]

            if len(category_poi) == 0:
                for k in range(1, k_nearest + 1):
                    grid_df[f'poi_{category}_dist_{k}'] = np.inf
                continue

            print(f"  Обработка категории '{category}': {len(category_poi)} объектов")

            # KD-дерево
            poi_coords = category_poi[['latitude', 'longitude']].values
            tree = cKDTree(poi_coords)

            # Для каждой уникальной ячейки
            distances_list = []
            unique_cells = grid_df[['cell_lat_center', 'cell_lon_center']].drop_duplicates()

            for _, row in unique_cells.iterrows():
                cell_coords = np.array([row['cell_lat_center'], row['cell_lon_center']])

                # Находим k ближайших
                distances, indices = tree.query(cell_coords, k=min(k_nearest, len(category_poi)))

                dist_dict = {
                    'cell_lat_center': row['cell_lat_center'],
                    'cell_lon_center': row['cell_lon_center']
                }

                # Добавляем расстояния
                if isinstance(distances, (int, float)):
                    distances = [distances]

                for k in range(1, k_nearest + 1):
                    if k - 1 < len(distances):
                        dist_dict[f'poi_{category}_dist_{k}'] = distances[k - 1]
                    else:
                        dist_dict[f'poi_{category}_dist_{k}'] = np.inf

                distances_list.append(dist_dict)

            distances_df = pd.DataFrame(distances_list)

            # Объединяем
            grid_df = grid_df.merge(
                distances_df,
                on=['cell_lat_center', 'cell_lon_center'],
                how='left'
            )

        print(f"Создано {len([c for c in grid_df.columns if 'poi_' in c and '_dist_' in c])} признаков расстояния")

        return grid_df

    def create_poi_weighted_features(
        self,
        grid_df: pd.DataFrame,
        poi_df: pd.DataFrame,
        decay_distance: float = 300
    ) -> pd.DataFrame:
        """
        Создание взвешенных признаков POI
        Метод 3: Взвешенная плотность с экспоненциальным затуханием
        """

        if len(poi_df) == 0:
            print("POI данные отсутствуют, пропускаем создание взвешенных признаков")
            return grid_df

        print(f"\nСоздание взвешенных признаков POI (затухание на {decay_distance}м)...")

        # Для каждой категории
        for category in list(self.poi_categories.keys()) + ['other']:
            category_poi = poi_df[poi_df['category'] == category]

            if len(category_poi) == 0:
                grid_df[f'poi_{category}_weighted'] = 0.0
                continue

            print(f"  Обработка категории '{category}': {len(category_poi)} объектов")

            risk_weight = category_poi['risk_weight'].iloc[0] if len(category_poi) > 0 else 1.0

            # KD-дерево
            poi_coords = category_poi[['latitude', 'longitude']].values
            tree = cKDTree(poi_coords)

            # Для каждой уникальной ячейки
            weighted_list = []
            unique_cells = grid_df[['cell_lat_center', 'cell_lon_center']].drop_duplicates()

            decay_radius = (decay_distance * 3) / 111000  # Ищем в радиусе 3x decay

            for _, row in unique_cells.iterrows():
                cell_coords = np.array([row['cell_lat_center'], row['cell_lon_center']])

                # Находим все POI в радиусе
                indices = tree.query_ball_point(cell_coords, r=decay_radius)

                # Вычисляем взвешенную сумму
                weighted_sum = 0.0
                for idx in indices:
                    poi_coords_single = poi_coords[idx]
                    distance = np.linalg.norm(cell_coords - poi_coords_single) * 111000  # в метры

                    # Экспоненциальное затухание
                    weight = risk_weight * np.exp(-distance / decay_distance)
                    weighted_sum += weight

                weighted_list.append({
                    'cell_lat_center': row['cell_lat_center'],
                    'cell_lon_center': row['cell_lon_center'],
                    f'poi_{category}_weighted': weighted_sum
                })

            weighted_df = pd.DataFrame(weighted_list)

            # Объединяем
            grid_df = grid_df.merge(
                weighted_df,
                on=['cell_lat_center', 'cell_lon_center'],
                how='left'
            )
            grid_df[f'poi_{category}_weighted'] = grid_df[f'poi_{category}_weighted'].fillna(0)

        print(f"Создано {len([c for c in grid_df.columns if 'poi_' in c and '_weighted' in c])} взвешенных признаков")

        return grid_df

    def save_poi_features(self, grid_df: pd.DataFrame, poi_df: pd.DataFrame, output_prefix: str = 'with_poi'):
        """Сохранение данных с POI признаками"""
        print(f"\nСохранение данных с POI признаками...")

        # Сохраняем обработанные POI
        poi_df.to_csv(f'{output_prefix}_poi_processed.csv', index=False)
        print(f"Сохранено {len(poi_df)} POI объектов в {output_prefix}_poi_processed.csv")

        # Сохраняем grid с признаками
        grid_df.to_csv(f'{output_prefix}_grid_data.csv', index=False)
        print(f"Сохранено {len(grid_df)} записей grid в {output_prefix}_grid_data.csv")

        # Статистика по признакам
        poi_features = [c for c in grid_df.columns if 'poi_' in c]
        print(f"\nСоздано всего {len(poi_features)} POI признаков:")
        print(f"  - Плотность (count): {len([c for c in poi_features if '_count' in c])}")
        print(f"  - Расстояние (dist): {len([c for c in poi_features if '_dist_' in c])}")
        print(f"  - Взвешенная (weighted): {len([c for c in poi_features if '_weighted' in c])}")


def main():
    """Основная функция для обработки POI"""

    print("="*80)
    print("ОБРАБОТКА POI ДАННЫХ")
    print("="*80)

    # Инициализация
    poi_processor = POIProcessor(grid_size=300)

    # 1. Загрузка POI
    print("\n" + "="*80)
    print("ЭТАП 1: ЗАГРУЗКА POI ИЗ GIS_ALL_OBJECTS.CSV")
    print("="*80)

    poi_df = poi_processor.load_and_parse_poi('gis_all_objects.csv')

    if len(poi_df) == 0:
        print("\nОШИБКА: Не удалось загрузить POI данные!")
        print("Проверьте файл gis_all_objects.csv")
        return

    # 2. Категоризация
    print("\n" + "="*80)
    print("ЭТАП 2: КАТЕГОРИЗАЦИЯ POI")
    print("="*80)

    poi_df = poi_processor.categorize_poi(poi_df)

    # 3. Загрузка grid данных
    print("\n" + "="*80)
    print("ЭТАП 3: ЗАГРУЗКА ОБРАБОТАННЫХ ДАННЫХ CRIME GRID")
    print("="*80)

    try:
        grid_df = pd.read_csv('processed_crime_data_full.csv')
        print(f"Загружено {len(grid_df)} записей из processed_crime_data_full.csv")
    except FileNotFoundError:
        print("ОШИБКА: Файл processed_crime_data_full.csv не найден!")
        print("Сначала запустите data_preparation.py")
        return

    # 4. Создание POI признаков
    print("\n" + "="*80)
    print("ЭТАП 4: СОЗДАНИЕ POI ПРИЗНАКОВ")
    print("="*80)

    # Метод 1: Плотность
    grid_df = poi_processor.create_poi_density_features(grid_df, poi_df, radius_meters=500)

    # Метод 2: Расстояние
    grid_df = poi_processor.create_poi_distance_features(grid_df, poi_df, k_nearest=3)

    # Метод 3: Взвешенная плотность
    grid_df = poi_processor.create_poi_weighted_features(grid_df, poi_df, decay_distance=300)

    # 5. Сохранение
    print("\n" + "="*80)
    print("ЭТАП 5: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    poi_processor.save_poi_features(grid_df, poi_df, output_prefix='with_poi')

    print("\n" + "="*80)
    print("ГОТОВО!")
    print("="*80)
    print("\nСозданные файлы:")
    print("1. with_poi_poi_processed.csv - обработанные POI данные")
    print("2. with_poi_grid_data.csv - grid данные с POI признаками")
    print("\nСледующие шаги:")
    print("1. Добавить погодные данные")
    print("2. Запустить модель обучения")


if __name__ == "__main__":
    main()
