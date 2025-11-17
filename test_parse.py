import pandas as pd

def parse_cell_id(cell_id):
    """Извлечь координаты из cell_id формата 'lon_lat'"""
    try:
        parts = str(cell_id).split('_')
        lon = float(parts[0])
        lat = float(parts[1])

        print(f"cell_id: {cell_id} -> lon={lon}, lat={lat}")

        # Проверка что координаты в разумных пределах для Астаны
        # Астана: lat ~51.16, lon ~71.47
        if 40 < lat < 60 and 60 < lon < 80:
            print(f"  ✓ Валидные координаты: lat={lat}, lon={lon}")
            return lat, lon
        else:
            print(f"  ✗ Невалидные координаты (вне диапазона)")
            return 0.0, 0.0
    except Exception as e:
        print(f"  ✗ Ошибка парсинга: {e}")
        return 0.0, 0.0


# Тест
df = pd.read_csv('FINAL_train_with_lags.csv')

print("Тестируем парсинг координат:\n")

# Берем 10 случайных cell_id
for cell_id in df['cell_id'].unique()[:10]:
    lat, lon = parse_cell_id(cell_id)
    print()
