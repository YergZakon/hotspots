"""
Обучение модели с SPATIAL FEATURES
Сравнение: Baseline vs Baseline+Spatial
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')


def calculate_pai(y_true, y_pred, k=0.2):
    """Prediction Accuracy Index"""
    df = pd.DataFrame({'true': y_true, 'pred': y_pred})
    df = df.sort_values('pred', ascending=False)
    n_cells = int(len(df) * k)
    crimes_in_top = df.head(n_cells)['true'].sum()
    total_crimes = df['true'].sum()
    if total_crimes == 0:
        return 0.0
    pai = (crimes_in_top / total_crimes) / k
    return pai


def train_and_evaluate(train_df, test_df, model_name="Model"):
    """Обучение и оценка модели"""

    exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]

    X_train = train_df[feature_cols].fillna(0).values
    y_train = train_df['crime_count'].values
    X_test = test_df[feature_cols].fillna(0).values
    y_test = test_df['crime_count'].values

    print(f"\n{model_name}:")
    print(f"  Train: {X_train.shape}")
    print(f"  Test:  {X_test.shape}")
    print(f"  Признаков: {len(feature_cols)}")

    # Обучение
    print(f"  Обучение...")
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=50,
        min_samples_leaf=20,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )

    model.fit(X_train, y_train)

    # Предсказания
    y_test_pred = model.predict(X_test)

    # Метрики
    results = {
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred)),
        'test_mae': mean_absolute_error(y_test, y_test_pred),
        'test_r2': r2_score(y_test, y_test_pred),
        'test_pai_10': calculate_pai(y_test, y_test_pred, 0.10),
        'test_pai_20': calculate_pai(y_test, y_test_pred, 0.20),
        'test_pai_30': calculate_pai(y_test, y_test_pred, 0.30)
    }

    # Feature importance
    importances = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    return results, importances


def main():
    print("="*80)
    print("СРАВНЕНИЕ: BASELINE vs BASELINE + SPATIAL FEATURES")
    print("="*80)

    # ========== BASELINE (БЕЗ SPATIAL) ==========
    print("\n" + "="*80)
    print("МОДЕЛЬ 1: BASELINE (БЕЗ SPATIAL FEATURES)")
    print("="*80)

    print("\nЗагрузка baseline данных...")
    train_baseline = pd.read_csv('FINAL_train_with_lags.csv')
    test_baseline = pd.read_csv('FINAL_test_with_lags.csv')

    results_baseline, importance_baseline = train_and_evaluate(
        train_baseline, test_baseline,
        model_name="BASELINE"
    )

    print("\nБазовые метрики:")
    print(f"  Test RMSE:     {results_baseline['test_rmse']:.4f}")
    print(f"  Test MAE:      {results_baseline['test_mae']:.4f}")
    print(f"  Test R²:       {results_baseline['test_r2']:.4f}")
    print(f"  Test PAI @10%: {results_baseline['test_pai_10']:.3f}")
    print(f"  Test PAI @20%: {results_baseline['test_pai_20']:.3f}")
    print(f"  Test PAI @30%: {results_baseline['test_pai_30']:.3f}")

    # ========== WITH SPATIAL ==========
    print("\n" + "="*80)
    print("МОДЕЛЬ 2: BASELINE + SPATIAL FEATURES")
    print("="*80)

    print("\nЗагрузка данных с spatial features...")
    train_spatial = pd.read_csv('FINAL_train_with_spatial.csv')
    test_spatial = pd.read_csv('FINAL_test_with_spatial.csv')

    results_spatial, importance_spatial = train_and_evaluate(
        train_spatial, test_spatial,
        model_name="BASELINE + SPATIAL"
    )

    print("\nМетрики с Spatial:")
    print(f"  Test RMSE:     {results_spatial['test_rmse']:.4f}")
    print(f"  Test MAE:      {results_spatial['test_mae']:.4f}")
    print(f"  Test R²:       {results_spatial['test_r2']:.4f}")
    print(f"  Test PAI @10%: {results_spatial['test_pai_10']:.3f}")
    print(f"  Test PAI @20%: {results_spatial['test_pai_20']:.3f}")
    print(f"  Test PAI @30%: {results_spatial['test_pai_30']:.3f}")

    # ========== СРАВНЕНИЕ ==========
    print("\n" + "="*80)
    print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    print("\n📊 ТАБЛИЦА СРАВНЕНИЯ:")
    print("-" * 80)
    print(f"{'Метрика':<20} {'Baseline':>15} {'+ Spatial':>15} {'Изменение':>15}")
    print("-" * 80)

    for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30']:
        baseline_val = results_baseline[metric]
        spatial_val = results_spatial[metric]

        # Для RMSE, MAE меньше = лучше
        if metric in ['test_rmse', 'test_mae']:
            change = ((spatial_val - baseline_val) / baseline_val) * 100
            better = spatial_val < baseline_val
        else:
            change = ((spatial_val - baseline_val) / baseline_val) * 100
            better = spatial_val > baseline_val

        change_str = f"{'↓' if change < 0 else '↑'} {abs(change):>6.2f}%"
        if better:
            change_str = f"✓ {change_str}"

        print(f"{metric:<20} {baseline_val:>15.4f} {spatial_val:>15.4f} {change_str:>15}")

    print("-" * 80)

    # Победитель
    print("\n🏆 ПОБЕДИТЕЛЬ ПО МЕТРИКАМ:")
    wins = {'Baseline': 0, '+ Spatial': 0}

    for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30']:
        baseline_val = results_baseline[metric]
        spatial_val = results_spatial[metric]

        if metric in ['test_rmse', 'test_mae']:
            winner = '+ Spatial' if spatial_val < baseline_val else 'Baseline'
        else:
            winner = '+ Spatial' if spatial_val > baseline_val else 'Baseline'

        wins[winner] += 1
        print(f"  {metric}: {winner}")

    print(f"\nОбщий счет:")
    print(f"  Baseline:  {wins['Baseline']} побед")
    print(f"  + Spatial: {wins['+ Spatial']} побед")

    overall_winner = '+ Spatial' if wins['+ Spatial'] > wins['Baseline'] else 'Baseline'
    print(f"\n🎯 Общий победитель: {overall_winner}")

    # ========== АНАЛИЗ SPATIAL FEATURES ==========
    print("\n" + "="*80)
    print("АНАЛИЗ ВАЖНОСТИ SPATIAL FEATURES")
    print("="*80)

    spatial_features = [f for f in importance_spatial['feature'].values
                       if any(x in f for x in ['spatial_lag_', 'spatial_decay_', 'hotspot'])]

    spatial_importance = importance_spatial[importance_spatial['feature'].isin(spatial_features)]

    if len(spatial_importance) > 0:
        total_importance = importance_spatial['importance'].sum()
        spatial_total = spatial_importance['importance'].sum()

        print(f"\nВклад spatial features:")
        print(f"  Суммарная важность: {spatial_total:.4f} ({spatial_total/total_importance*100:.1f}%)")
        print(f"\nТоп spatial признаков:")
        for idx, row in spatial_importance.head(7).iterrows():
            print(f"  {row['feature']:30s}: {row['importance']:.6f}")

        # Сравнение с другими группами
        print("\nСравнение с другими группами:")

        poi_imp = importance_spatial[importance_spatial['feature'].str.contains('poi_')]['importance'].sum()
        lag_imp = importance_spatial[importance_spatial['feature'].str.contains('lag_|rolling_|ema_') &
                                     ~importance_spatial['feature'].str.contains('spatial')]['importance'].sum()

        print(f"  POI:     {poi_imp:.4f} ({poi_imp/total_importance*100:.1f}%)")
        print(f"  Лаги:    {lag_imp:.4f} ({lag_imp/total_importance*100:.1f}%)")
        print(f"  Spatial: {spatial_total:.4f} ({spatial_total/total_importance*100:.1f}%)")

    # ========== СОХРАНЕНИЕ ==========
    print("\n" + "="*80)
    print("СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    with open('comparison_baseline_vs_spatial.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("СРАВНЕНИЕ: BASELINE vs BASELINE + SPATIAL\n")
        f.write("="*80 + "\n\n")

        f.write(f"{'Метрика':<20} {'Baseline':>15} {'+ Spatial':>15} {'Изменение':>15}\n")
        f.write("-" * 80 + "\n")

        for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30']:
            baseline_val = results_baseline[metric]
            spatial_val = results_spatial[metric]

            if metric in ['test_rmse', 'test_mae']:
                change = ((spatial_val - baseline_val) / baseline_val) * 100
            else:
                change = ((spatial_val - baseline_val) / baseline_val) * 100

            change_str = f"{change:+.2f}%"
            f.write(f"{metric:<20} {baseline_val:>15.4f} {spatial_val:>15.4f} {change_str:>15}\n")

        f.write("\n" + "="*80 + "\n")
        f.write(f"ПОБЕДИТЕЛЬ: {overall_winner}\n")

    print("\n✓ Отчет сохранен: comparison_baseline_vs_spatial.txt")

    importance_spatial.to_csv('feature_importance_with_spatial.csv', index=False)
    print("✓ Feature importance: feature_importance_with_spatial.csv")

    # ========== ФИНАЛ ==========
    print("\n" + "="*80)
    print("✓✓✓ СРАВНЕНИЕ ЗАВЕРШЕНО! ✓✓✓")
    print("="*80)

    print("\n🎯 КЛЮЧЕВЫЕ РЕЗУЛЬТАТЫ:")

    # PAI изменение
    pai_change = ((results_spatial['test_pai_20'] - results_baseline['test_pai_20']) /
                  results_baseline['test_pai_20']) * 100

    if pai_change > 0:
        print(f"\n✓ Spatial features улучшили PAI @20% на {pai_change:.1f}%")
        print(f"  Baseline PAI @20%: {results_baseline['test_pai_20']:.3f}")
        print(f"  + Spatial PAI @20%: {results_spatial['test_pai_20']:.3f}")
    else:
        print(f"\n  Spatial features не улучшили PAI @20%")
        print(f"  Возможно модель уже достигла потолка на этих данных")

    if len(spatial_importance) > 0:
        print(f"\n📊 Spatial features дают {spatial_total/total_importance*100:.1f}% важности")

    print("\n" + "="*80)
    print("СЛЕДУЮЩИЕ ШАГИ:")
    print("="*80)
    print("1. Если PAI улучшился → использовать spatial features")
    print("2. Если не улучшился → попробовать другие spatial признаки")
    print("3. Попробовать deep learning (ST-GCN) для сложных spatial паттернов")
    print("4. Провести ablation study для всех групп признаков")


if __name__ == "__main__":
    main()
