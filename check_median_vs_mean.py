import pandas as pd

df = pd.read_csv('FINAL_train_with_lags.csv')
df['week_start'] = pd.to_datetime(df['week_start'])

nov = df[df['month_x'] == 11]

print('MEDIAN vs MEAN для ноября:')
print()

median_grouped = nov.groupby('cell_id')['crime_count'].median()
mean_grouped = nov.groupby('cell_id')['crime_count'].mean()

print(f'MEDIAN: макс={median_grouped.max():.4f}, ненулевых={(median_grouped > 0).sum()}/{len(median_grouped)}')
print(f'MEAN:   макс={mean_grouped.max():.4f}, ненулевых={(mean_grouped > 0).sum()}/{len(mean_grouped)}')

print()
print('Топ-5 ячеек по MEAN:')
top5 = mean_grouped.nlargest(5)
for cell_id, val in top5.items():
    print(f'  {cell_id}: {val:.4f}')
