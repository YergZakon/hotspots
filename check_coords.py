import pandas as pd

# Проверяем разные файлы
files = [
    'FINAL_data_with_all_features.csv',
    'with_poi_grid_data.csv',
    'FINAL_data_with_spatial_features.csv'
]

for fname in files:
    try:
        df = pd.read_csv(fname, nrows=1)
        cols = [c for c in df.columns if 'lat' in c.lower() or 'lon' in c.lower() or 'cell' in c.lower()]

        print(f"\n{fname}:")
        print(f"Колонки: {cols[:5]}")

        for c in cols[:3]:
            if c in df.columns:
                print(f"  {c}: {df[c].iloc[0]}")

        # Проверяем cell_id
        if 'cell_id' in df.columns:
            print(f"  cell_id: {df['cell_id'].iloc[0]}")

    except Exception as e:
        print(f"\n{fname}: Ошибка - {e}")
