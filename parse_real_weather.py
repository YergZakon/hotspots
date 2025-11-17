"""
Парсинг реальных погодных данных из Excel файлов
Замена синтетических данных на реальные измерения
"""

import pandas as pd
import numpy as np
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')


class RealWeatherParser:
    """Парсер реальных погодных данных из Excel"""

    def __init__(self):
        self.weather_files = {
            'temperature': 'Т Воздуха.xlsx',
            'precipitation': 'Атмосферные осадки.xlsx',
            'wind_speed': 'Скорость ветра.xlsx',
            'snow_cover': 'Снежный покров.xlsx',
            'dew_point': 'Т Точки росы.xlsx',
            'soil_temp': 'Т Почвы.xlsx',
            'vapor_deficit': 'Дефицит насыщения.xlsx'
        }

    def parse_weather_file(self, filepath: str, weather_type: str) -> pd.DataFrame:
        """
        Универсальный парсер для всех погодных файлов

        Структура файлов:
        Строка 0-1: Заголовки
        Строка 2: Станция | Дата | Сред | Макс | Мин
        Строка 3+: Астана | 2015-01-01 | значения...
        """
        print(f"\nПарсинг {weather_type} из {filepath}...")

        try:
            # Читаем без заголовков
            df = pd.read_excel(filepath, header=None)

            # Пропускаем первые 3 строки (заголовки)
            df = df.iloc[3:].copy()

            # Присваиваем имена колонкам
            df.columns = ['station', 'date', 'mean', 'max', 'min']

            # Преобразуем дату
            df['date'] = pd.to_datetime(df['date'], errors='coerce')

            # Преобразуем числовые значения
            for col in ['mean', 'max', 'min']:
                df[col] = pd.to_numeric(df[col], errors='coerce')

            # Удаляем строки с NaN в дате
            df = df.dropna(subset=['date'])

            # Фильтруем только станцию Астана
            df = df[df['station'] == 'Астана'].copy()

            # Сортируем по дате
            df = df.sort_values('date')

            print(f"  Загружено {len(df)} дневных записей")
            print(f"  Период: {df['date'].min()} - {df['date'].max()}")

            # Переименовываем колонки с префиксом типа погоды
            df = df.rename(columns={
                'mean': f'{weather_type}_mean',
                'max': f'{weather_type}_max',
                'min': f'{weather_type}_min'
            })

            # Оставляем только дату и значения
            df = df[['date', f'{weather_type}_mean', f'{weather_type}_max', f'{weather_type}_min']]

            return df

        except Exception as e:
            print(f"  ❌ Ошибка при парсинге {filepath}: {e}")
            return pd.DataFrame()

    def aggregate_to_weekly(self, daily_df: pd.DataFrame, value_cols: list) -> pd.DataFrame:
        """
        Агрегация дневных данных в недельные

        Для каждой недели берем:
        - mean: среднее за неделю
        - max: максимум за неделю
        - min: минимум за неделю
        """
        if len(daily_df) == 0:
            return pd.DataFrame()

        # Создаем колонку с началом недели
        # ВАЖНО: используем понедельник как в crime data
        # Pandas W возвращает воскресенье, нужно сдвинуть на понедельник
        daily_df['week_start'] = daily_df['date'] - pd.to_timedelta(daily_df['date'].dt.dayofweek, unit='D')
        daily_df['week_start'] = daily_df['week_start'].dt.normalize()

        # Агрегируем по неделям
        weekly_df = daily_df.groupby('week_start').agg({
            **{col: 'mean' for col in value_cols if '_mean' in col},
            **{col: 'max' for col in value_cols if '_max' in col},
            **{col: 'min' for col in value_cols if '_min' in col}
        }).reset_index()

        return weekly_df

    def parse_all_weather(self) -> pd.DataFrame:
        """Парсинг всех погодных файлов и объединение в один датафрейм"""

        print("="*80)
        print("ПАРСИНГ РЕАЛЬНЫХ ПОГОДНЫХ ДАННЫХ")
        print("="*80)

        all_weather = None

        for weather_type, filename in self.weather_files.items():
            try:
                # Парсим дневные данные
                daily_df = self.parse_weather_file(filename, weather_type)

                if len(daily_df) == 0:
                    print(f"  ⚠ Пропускаем {weather_type}")
                    continue

                # Получаем колонки со значениями
                value_cols = [c for c in daily_df.columns if c != 'date']

                # Агрегируем в недельные
                weekly_df = self.aggregate_to_weekly(daily_df, value_cols)

                print(f"  ✓ {weather_type}: {len(weekly_df)} недельных записей")

                # Объединяем с основным датафреймом
                if all_weather is None:
                    all_weather = weekly_df
                else:
                    all_weather = all_weather.merge(
                        weekly_df,
                        on='week_start',
                        how='outer'
                    )

            except FileNotFoundError:
                print(f"  ⚠ Файл {filename} не найден")
            except Exception as e:
                print(f"  ❌ Ошибка обработки {filename}: {e}")

        # Сортируем по дате
        if all_weather is not None:
            all_weather = all_weather.sort_values('week_start')

        return all_weather

    def create_additional_features(self, weather_df: pd.DataFrame) -> pd.DataFrame:
        """
        Создание дополнительных погодных признаков

        - Температурные индексы
        - Индекс комфорта
        - Экстремальные условия
        """
        print("\nСоздание дополнительных погодных признаков...")

        if 'temperature_mean' not in weather_df.columns:
            print("  ⚠ Нет температурных данных")
            return weather_df

        df = weather_df.copy()

        # Температурный диапазон
        if 'temperature_max' in df.columns and 'temperature_min' in df.columns:
            df['temperature_range'] = df['temperature_max'] - df['temperature_min']

        # Экстремальные температуры
        df['is_extreme_cold'] = (df['temperature_mean'] < -20).astype(int)
        df['is_extreme_heat'] = (df['temperature_mean'] > 30).astype(int)
        df['is_freezing'] = (df['temperature_mean'] < 0).astype(int)

        # Индекс комфорта (упрощенный)
        # Оптимальная температура 18-22°C
        df['comfort_index'] = (df['temperature_mean'] - 20).abs()

        # Если есть скорость ветра - wind chill
        if 'wind_speed_mean' in df.columns:
            # Упрощенный wind chill: холод усиливается ветром
            df['wind_chill'] = df['temperature_mean'] - (df['wind_speed_mean'] * 0.5)

        # Если есть осадки
        if 'precipitation_mean' in df.columns:
            df['has_precipitation'] = (df['precipitation_mean'] > 0).astype(int)
            # Суммарные недельные осадки
            df['precipitation_weekly_sum'] = df['precipitation_mean'] * 7

        # Если есть снежный покров
        if 'snow_cover_mean' in df.columns:
            df['has_snow'] = (df['snow_cover_mean'] > 0).astype(int)

        new_features = [c for c in df.columns if c not in weather_df.columns and c != 'week_start']
        print(f"  ✓ Добавлено {len(new_features)} новых признаков")

        return df


def main():
    """Основная функция"""

    print("="*80)
    print("ОБРАБОТКА РЕАЛЬНЫХ ПОГОДНЫХ ДАННЫХ")
    print("="*80)
    print(f"Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ========== ЭТАП 1: ПАРСИНГ ==========
    parser = RealWeatherParser()
    weather_df = parser.parse_all_weather()

    if weather_df is None or len(weather_df) == 0:
        print("\n❌ Не удалось загрузить погодные данные!")
        return

    print("\n" + "="*80)
    print("СТАТИСТИКА ЗАГРУЖЕННЫХ ДАННЫХ")
    print("="*80)
    print(f"Всего недель: {len(weather_df)}")
    print(f"Период: {weather_df['week_start'].min()} - {weather_df['week_start'].max()}")
    print(f"Признаков: {len(weather_df.columns) - 1}")

    print("\nПризнаки:")
    for col in sorted([c for c in weather_df.columns if c != 'week_start']):
        non_null = weather_df[col].notna().sum()
        print(f"  {col:30s}: {non_null:4d} недель ({non_null/len(weather_df)*100:.1f}%)")

    # ========== ЭТАП 2: ДОПОЛНИТЕЛЬНЫЕ ПРИЗНАКИ ==========
    print("\n" + "="*80)
    print("СОЗДАНИЕ ДОПОЛНИТЕЛЬНЫХ ПРИЗНАКОВ")
    print("="*80)

    weather_df = parser.create_additional_features(weather_df)

    # ========== ЭТАП 3: ОБЪЕДИНЕНИЕ С CRIME DATA ==========
    print("\n" + "="*80)
    print("ОБЪЕДИНЕНИЕ С CRIME DATA")
    print("="*80)

    # Загружаем существующие данные (БЕЗ погоды или со старыми погодными данными)
    # Попробуем найти файл с POI но без настоящей погоды
    print("\nПоиск файла с crime + POI данными...")

    crime_file = None
    for filename in ['with_poi_grid_data.csv', 'processed_crime_data_full.csv']:
        try:
            test_df = pd.read_csv(filename, nrows=1)
            crime_file = filename
            print(f"  ✓ Найден: {filename}")
            break
        except FileNotFoundError:
            continue

    if crime_file is None:
        print("  ❌ Не найден файл с crime данными!")
        print("  Сначала запустите data_preparation.py")
        return

    # Загружаем crime data
    print(f"\nЗагрузка {crime_file}...")
    crime_df = pd.read_csv(crime_file)
    print(f"  ✓ Загружено {len(crime_df):,} записей")

    crime_df['week_start'] = pd.to_datetime(crime_df['week_start'])

    # Удаляем старые погодные признаки (если есть)
    old_weather_cols = [c for c in crime_df.columns if any(
        keyword in c.lower() for keyword in
        ['temp', 'weather', 'wind', 'precip', 'snow', 'season', 'comfort', 'chill', 'dew', 'vapor', 'soil']
    )]

    if len(old_weather_cols) > 0:
        print(f"\n  Удаление {len(old_weather_cols)} старых погодных признаков...")
        crime_df = crime_df.drop(columns=old_weather_cols)

    # Объединяем с реальными погодными данными
    print("\nОбъединение crime + POI + REAL WEATHER...")
    final_df = crime_df.merge(
        weather_df,
        on='week_start',
        how='left'
    )

    # Проверяем пропуски
    weather_cols = [c for c in weather_df.columns if c != 'week_start']
    nan_counts = final_df[weather_cols].isna().sum()

    print(f"\n  ✓ Объединено! Размер: {len(final_df):,} записей")
    print(f"  Признаков: {len(final_df.columns)}")

    print("\nПропуски в погодных данных:")
    for col, nan_count in nan_counts.items():
        if nan_count > 0:
            print(f"  {col:30s}: {nan_count:6,} NaN ({nan_count/len(final_df)*100:.1f}%)")

    # Заполняем пропуски
    if nan_counts.sum() > 0:
        print("\nЗаполнение пропусков методом forward fill + среднее...")
        for col in weather_cols:
            # Сначала forward fill (распространение последнего известного значения)
            final_df[col] = final_df[col].fillna(method='ffill')
            # Потом backward fill
            final_df[col] = final_df[col].fillna(method='bfill')
            # Оставшиеся NaN заполняем средним
            final_df[col] = final_df[col].fillna(final_df[col].mean())

        print("  ✓ Пропуски заполнены")

    # ========== ЭТАП 4: СОХРАНЕНИЕ ==========
    print("\n" + "="*80)
    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    output_file = 'FINAL_data_with_all_features_REAL_WEATHER.csv'
    final_df.to_csv(output_file, index=False)

    print(f"\n✓ Сохранено: {output_file}")
    print(f"  Записей: {len(final_df):,}")
    print(f"  Признаков: {len(final_df.columns)}")

    # Статистика по группам признаков
    print("\n" + "="*80)
    print("ФИНАЛЬНАЯ СТАТИСТИКА ПРИЗНАКОВ")
    print("="*80)

    lag_features = [c for c in final_df.columns if any(x in c for x in ['lag_', 'rolling_', 'ema_'])]
    poi_features = [c for c in final_df.columns if 'poi_' in c]
    temporal_features = [c for c in final_df.columns if any(x in c for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter'])]
    weather_features = [c for c in final_df.columns if c in weather_cols]
    crime_type_features = [c for c in final_df.columns if c.startswith('crime_') and c != 'crime_count']

    print(f"\nГруппы признаков:")
    print(f"  Лаговые:        {len(lag_features)}")
    print(f"  POI:            {len(poi_features)}")
    print(f"  Временные:      {len(temporal_features)}")
    print(f"  Погодные (REAL):{len(weather_features)}")
    print(f"  Типы преступл.: {len(crime_type_features)}")
    print(f"  {'='*40}")
    print(f"  ВСЕГО:          {len(final_df.columns)}")

    print("\nРеальные погодные признаки:")
    for feat in sorted(weather_features)[:20]:
        mean_val = final_df[feat].mean()
        print(f"  {feat:30s}: среднее = {mean_val:8.2f}")

    print("\n" + "="*80)
    print("✓✓✓ ГОТОВО! РЕАЛЬНЫЕ ПОГОДНЫЕ ДАННЫЕ ДОБАВЛЕНЫ ✓✓✓")
    print("="*80)

    print(f"\nВремя окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\nСледующие шаги:")
    print("1. Пересоздать train/test split с новыми погодными данными:")
    print("   python create_final_dataset.py (используйте новый файл)")
    print("2. Пересоздать lag features:")
    print("   python add_lag_features.py (используйте новый файл)")
    print("3. Переобучить модель:")
    print("   python train_baseline_model.py")
    print("4. Сравнить PAI метрики - улучшилось ли качество?")


if __name__ == "__main__":
    main()
