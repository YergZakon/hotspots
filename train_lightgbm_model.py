"""
Обучение LightGBM модели для прогнозирования преступности
Сравнение с Random Forest baseline
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import time

warnings.filterwarnings('ignore')

# Установка стиля для графиков
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def calculate_pai(y_true, y_pred, k=0.2):
    """Prediction Accuracy Index (PAI)"""
    df = pd.DataFrame({'true': y_true, 'pred': y_pred})
    df = df.sort_values('pred', ascending=False)
    n_cells = int(len(df) * k)
    crimes_in_top = df.head(n_cells)['true'].sum()
    total_crimes = df['true'].sum()
    if total_crimes == 0:
        return 0.0
    capture_rate = crimes_in_top / total_crimes
    pai = capture_rate / k
    return pai


def plot_comparison(results_rf, results_lgbm):
    """Сравнительная визуализация RF vs LightGBM"""

    # Метрики для сравнения
    metrics = ['RMSE', 'MAE', 'R²', 'PAI @10%', 'PAI @20%', 'PAI @30%']
    rf_values = [
        results_rf['test_rmse'],
        results_rf['test_mae'],
        results_rf['test_r2'],
        results_rf['test_pai_10'],
        results_rf['test_pai_20'],
        results_rf['test_pai_30']
    ]
    lgbm_values = [
        results_lgbm['test_rmse'],
        results_lgbm['test_mae'],
        results_lgbm['test_r2'],
        results_lgbm['test_pai_10'],
        results_lgbm['test_pai_20'],
        results_lgbm['test_pai_30']
    ]

    # Нормализуем для визуализации (для R² и PAI больше=лучше, для RMSE/MAE меньше=лучше)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Random Forest vs LightGBM - Сравнение метрик', fontsize=16, fontweight='bold')

    for idx, (metric, rf_val, lgbm_val) in enumerate(zip(metrics, rf_values, lgbm_values)):
        ax = axes[idx // 3, idx % 3]

        # Для RMSE и MAE меньше = лучше, инвертируем для визуализации
        if metric in ['RMSE', 'MAE']:
            # Показываем как есть, но лучший выделяем зеленым
            colors = ['green' if lgbm_val < rf_val else 'orange',
                     'green' if lgbm_val >= rf_val else 'orange']
        else:
            # Для R² и PAI больше = лучше
            colors = ['green' if rf_val > lgbm_val else 'orange',
                     'green' if lgbm_val > rf_val else 'orange']

        bars = ax.bar(['Random Forest', 'LightGBM'], [rf_val, lgbm_val], color=colors, alpha=0.7)
        ax.set_title(metric, fontweight='bold')
        ax.set_ylabel('Значение')

        # Добавляем значения на столбцы
        for bar, val in zip(bars, [rf_val, lgbm_val]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.4f}', ha='center', va='bottom')

        # Добавляем разницу в процентах
        if metric in ['RMSE', 'MAE']:
            pct_change = ((lgbm_val - rf_val) / rf_val) * 100
            improvement_text = f'{"↓" if pct_change < 0 else "↑"} {abs(pct_change):.1f}%'
        else:
            pct_change = ((lgbm_val - rf_val) / rf_val) * 100
            improvement_text = f'{"↑" if pct_change > 0 else "↓"} {abs(pct_change):.1f}%'

        ax.text(0.5, 0.95, improvement_text,
               transform=ax.transAxes, ha='center', va='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('comparison_rf_vs_lgbm.png', dpi=300, bbox_inches='tight')
    print("\n✓ График сравнения сохранен: comparison_rf_vs_lgbm.png")


def plot_feature_importance_comparison(importances_rf, importances_lgbm, top_n=20):
    """Сравнение важности признаков RF vs LightGBM"""

    # Топ-20 признаков для каждой модели
    top_rf = importances_rf.head(top_n).copy()
    top_lgbm = importances_lgbm.head(top_n).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle('Feature Importance: Random Forest vs LightGBM', fontsize=16, fontweight='bold')

    # Random Forest
    ax1.barh(range(len(top_rf)), top_rf['importance'].values, color='skyblue')
    ax1.set_yticks(range(len(top_rf)))
    ax1.set_yticklabels(top_rf['feature'].values, fontsize=8)
    ax1.set_xlabel('Importance')
    ax1.set_title('Random Forest Top-20')
    ax1.invert_yaxis()

    # LightGBM
    ax2.barh(range(len(top_lgbm)), top_lgbm['importance'].values, color='lightcoral')
    ax2.set_yticks(range(len(top_lgbm)))
    ax2.set_yticklabels(top_lgbm['feature'].values, fontsize=8)
    ax2.set_xlabel('Importance')
    ax2.set_title('LightGBM Top-20')
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig('feature_importance_rf_vs_lgbm.png', dpi=300, bbox_inches='tight')
    print("✓ График важности признаков сохранен: feature_importance_rf_vs_lgbm.png")


def main():
    """Основная функция"""

    print("="*80)
    print("СРАВНЕНИЕ: RANDOM FOREST vs LIGHTGBM")
    print("="*80)
    print(f"Время начала: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ========== ЭТАП 1: ЗАГРУЗКА ДАННЫХ ==========
    print("\n" + "="*80)
    print("ЭТАП 1: ЗАГРУЗКА ДАННЫХ")
    print("="*80)

    print("\nЗагрузка обучающей выборки...")
    train_df = pd.read_csv('FINAL_train_with_lags.csv')
    print(f"✓ Train: {len(train_df):,} записей")

    print("\nЗагрузка тестовой выборки...")
    test_df = pd.read_csv('FINAL_test_with_lags.csv')
    print(f"✓ Test: {len(test_df):,} записей")

    # Преобразуем даты
    train_df['week_start'] = pd.to_datetime(train_df['week_start'])
    test_df['week_start'] = pd.to_datetime(test_df['week_start'])

    print(f"\nПериод обучения: {train_df['week_start'].min()} - {train_df['week_start'].max()}")
    print(f"Период теста: {test_df['week_start'].min()} - {test_df['week_start'].max()}")

    # ========== ЭТАП 2: ПОДГОТОВКА ПРИЗНАКОВ ==========
    print("\n" + "="*80)
    print("ЭТАП 2: ПОДГОТОВКА ПРИЗНАКОВ")
    print("="*80)

    exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]

    print(f"\nВсего признаков: {len(feature_cols)}")

    # Подготовка данных
    X_train = train_df[feature_cols].fillna(0).values
    y_train = train_df['crime_count'].values
    X_test = test_df[feature_cols].fillna(0).values
    y_test = test_df['crime_count'].values

    print(f"\nФорма данных:")
    print(f"  X_train: {X_train.shape}")
    print(f"  X_test: {X_test.shape}")

    # ========== ЭТАП 3: ОБУЧЕНИЕ RANDOM FOREST ==========
    print("\n" + "="*80)
    print("ЭТАП 3: ОБУЧЕНИЕ RANDOM FOREST (BASELINE)")
    print("="*80)

    rf_config = {
        'n_estimators': 100,
        'max_depth': 15,
        'min_samples_split': 50,
        'min_samples_leaf': 20,
        'max_features': 'sqrt',
        'random_state': 42,
        'n_jobs': -1,
        'verbose': 0
    }

    print("\nКонфигурация Random Forest:")
    for key, value in rf_config.items():
        print(f"  {key}: {value}")

    print("\nОбучение Random Forest...")
    start_time = time.time()

    rf_model = RandomForestRegressor(**rf_config)
    rf_model.fit(X_train, y_train)

    rf_train_time = time.time() - start_time
    print(f"✓ Обучение завершено за {rf_train_time:.2f} секунд")

    # Предсказания RF
    print("\nПредсказания Random Forest...")
    y_test_pred_rf = rf_model.predict(X_test)

    # Метрики RF
    results_rf = {
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_rf)),
        'test_mae': mean_absolute_error(y_test, y_test_pred_rf),
        'test_r2': r2_score(y_test, y_test_pred_rf),
        'test_pai_10': calculate_pai(y_test, y_test_pred_rf, 0.10),
        'test_pai_20': calculate_pai(y_test, y_test_pred_rf, 0.20),
        'test_pai_30': calculate_pai(y_test, y_test_pred_rf, 0.30),
        'train_time': rf_train_time
    }

    print("\nРезультаты Random Forest:")
    print(f"  Test RMSE:    {results_rf['test_rmse']:.4f}")
    print(f"  Test MAE:     {results_rf['test_mae']:.4f}")
    print(f"  Test R²:      {results_rf['test_r2']:.4f}")
    print(f"  Test PAI @10%: {results_rf['test_pai_10']:.3f}")
    print(f"  Test PAI @20%: {results_rf['test_pai_20']:.3f}")
    print(f"  Test PAI @30%: {results_rf['test_pai_30']:.3f}")
    print(f"  Train time:   {results_rf['train_time']:.2f}s")

    # Feature importance RF
    importances_rf = pd.DataFrame({
        'feature': feature_cols,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    # ========== ЭТАП 4: ОБУЧЕНИЕ LIGHTGBM ==========
    print("\n" + "="*80)
    print("ЭТАП 4: ОБУЧЕНИЕ LIGHTGBM")
    print("="*80)

    lgbm_config = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'n_estimators': 1000,
        'max_depth': 15,
        'min_child_samples': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    print("\nКонфигурация LightGBM:")
    for key, value in lgbm_config.items():
        print(f"  {key}: {value}")

    print("\nОбучение LightGBM с early stopping...")
    start_time = time.time()

    lgbm_model = lgb.LGBMRegressor(**lgbm_config)
    lgbm_model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )

    lgbm_train_time = time.time() - start_time
    print(f"✓ Обучение завершено за {lgbm_train_time:.2f} секунд")
    print(f"  Best iteration: {lgbm_model.best_iteration_}")

    # Предсказания LightGBM
    print("\nПредсказания LightGBM...")
    y_test_pred_lgbm = lgbm_model.predict(X_test)

    # Метрики LightGBM
    results_lgbm = {
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_test_pred_lgbm)),
        'test_mae': mean_absolute_error(y_test, y_test_pred_lgbm),
        'test_r2': r2_score(y_test, y_test_pred_lgbm),
        'test_pai_10': calculate_pai(y_test, y_test_pred_lgbm, 0.10),
        'test_pai_20': calculate_pai(y_test, y_test_pred_lgbm, 0.20),
        'test_pai_30': calculate_pai(y_test, y_test_pred_lgbm, 0.30),
        'train_time': lgbm_train_time,
        'best_iteration': lgbm_model.best_iteration_
    }

    print("\nРезультаты LightGBM:")
    print(f"  Test RMSE:     {results_lgbm['test_rmse']:.4f}")
    print(f"  Test MAE:      {results_lgbm['test_mae']:.4f}")
    print(f"  Test R²:       {results_lgbm['test_r2']:.4f}")
    print(f"  Test PAI @10%: {results_lgbm['test_pai_10']:.3f}")
    print(f"  Test PAI @20%: {results_lgbm['test_pai_20']:.3f}")
    print(f"  Test PAI @30%: {results_lgbm['test_pai_30']:.3f}")
    print(f"  Train time:    {results_lgbm['train_time']:.2f}s")

    # Feature importance LightGBM
    importances_lgbm = pd.DataFrame({
        'feature': feature_cols,
        'importance': lgbm_model.feature_importances_
    }).sort_values('importance', ascending=False)

    # ========== ЭТАП 5: СРАВНЕНИЕ ==========
    print("\n" + "="*80)
    print("ЭТАП 5: СРАВНИТЕЛЬНЫЙ АНАЛИЗ")
    print("="*80)

    print("\n📊 ТАБЛИЦА СРАВНЕНИЯ:")
    print("-" * 80)
    print(f"{'Метрика':<20} {'Random Forest':>15} {'LightGBM':>15} {'Изменение':>15}")
    print("-" * 80)

    for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30', 'train_time']:
        rf_val = results_rf[metric]
        lgbm_val = results_lgbm[metric]

        # Для RMSE, MAE, train_time меньше = лучше
        if metric in ['test_rmse', 'test_mae', 'train_time']:
            change = ((lgbm_val - rf_val) / rf_val) * 100
            better = lgbm_val < rf_val
        else:
            change = ((lgbm_val - rf_val) / rf_val) * 100
            better = lgbm_val > rf_val

        change_str = f"{'↓' if change < 0 else '↑'} {abs(change):>6.2f}%"
        if better:
            change_str = f"✓ {change_str}"

        print(f"{metric:<20} {rf_val:>15.4f} {lgbm_val:>15.4f} {change_str:>15}")

    print("-" * 80)

    # Победитель
    print("\n🏆 ПОБЕДИТЕЛЬ ПО МЕТРИКАМ:")
    wins = {'Random Forest': 0, 'LightGBM': 0}

    for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30']:
        rf_val = results_rf[metric]
        lgbm_val = results_lgbm[metric]

        if metric in ['test_rmse', 'test_mae']:
            winner = 'LightGBM' if lgbm_val < rf_val else 'Random Forest'
        else:
            winner = 'LightGBM' if lgbm_val > rf_val else 'Random Forest'

        wins[winner] += 1
        print(f"  {metric}: {winner}")

    print(f"\nОбщий счет:")
    print(f"  Random Forest: {wins['Random Forest']} побед")
    print(f"  LightGBM:      {wins['LightGBM']} побед")

    overall_winner = 'LightGBM' if wins['LightGBM'] > wins['Random Forest'] else 'Random Forest'
    print(f"\n🎯 Общий победитель: {overall_winner}")

    # ========== ЭТАП 6: ВИЗУАЛИЗАЦИЯ ==========
    print("\n" + "="*80)
    print("ЭТАП 6: ВИЗУАЛИЗАЦИЯ")
    print("="*80)

    plot_comparison(results_rf, results_lgbm)
    plot_feature_importance_comparison(importances_rf, importances_lgbm)

    # ========== ЭТАП 7: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ==========
    print("\n" + "="*80)
    print("ЭТАП 7: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    # Сохраняем сравнительный отчет
    with open('comparison_rf_vs_lgbm.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("СРАВНЕНИЕ: RANDOM FOREST vs LIGHTGBM\n")
        f.write("="*80 + "\n\n")

        f.write("РЕЗУЛЬТАТЫ:\n\n")
        f.write(f"{'Метрика':<20} {'Random Forest':>15} {'LightGBM':>15} {'Изменение':>15}\n")
        f.write("-" * 80 + "\n")

        for metric in ['test_rmse', 'test_mae', 'test_r2', 'test_pai_10', 'test_pai_20', 'test_pai_30', 'train_time']:
            rf_val = results_rf[metric]
            lgbm_val = results_lgbm[metric]

            if metric in ['test_rmse', 'test_mae', 'train_time']:
                change = ((lgbm_val - rf_val) / rf_val) * 100
            else:
                change = ((lgbm_val - rf_val) / rf_val) * 100

            change_str = f"{change:+.2f}%"
            f.write(f"{metric:<20} {rf_val:>15.4f} {lgbm_val:>15.4f} {change_str:>15}\n")

        f.write("\n" + "="*80 + "\n")
        f.write("ПОБЕДИТЕЛЬ: " + overall_winner + "\n")
        f.write("="*80 + "\n")

        f.write("\nTOP-10 ПРИЗНАКОВ (Random Forest):\n")
        for idx, row in importances_rf.head(10).iterrows():
            f.write(f"  {row['feature']:40s}: {row['importance']:.6f}\n")

        f.write("\nTOP-10 ПРИЗНАКОВ (LightGBM):\n")
        for idx, row in importances_lgbm.head(10).iterrows():
            f.write(f"  {row['feature']:40s}: {row['importance']:.6f}\n")

    print("\n✓ Отчет сохранен: comparison_rf_vs_lgbm.txt")

    # Сохраняем важность признаков
    importances_lgbm.to_csv('feature_importance_lgbm.csv', index=False)
    print("✓ Feature importance (LightGBM): feature_importance_lgbm.csv")

    # ========== ФИНАЛ ==========
    print("\n" + "="*80)
    print("✓✓✓ СРАВНЕНИЕ ЗАВЕРШЕНО! ✓✓✓")
    print("="*80)

    print(f"\nВремя окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\nСозданные файлы:")
    print("  1. comparison_rf_vs_lgbm.txt       - текстовый отчет")
    print("  2. comparison_rf_vs_lgbm.png       - график сравнения метрик")
    print("  3. feature_importance_rf_vs_lgbm.png - сравнение важности признаков")
    print("  4. feature_importance_lgbm.csv     - полная таблица важности (LightGBM)")

    print("\n" + "="*80)
    print("РЕКОМЕНДАЦИЯ:")
    print("="*80)

    if overall_winner == 'LightGBM':
        print("\n✓ LightGBM показал лучшие результаты!")
        print("  Рекомендуется использовать LightGBM для дальнейших экспериментов")
        print("  Следующий шаг: Spatial features + LightGBM")
    else:
        print("\n✓ Random Forest показал лучшие результаты!")
        print("  Можно продолжить с Random Forest")
        print("  Или попробовать тюнинг гиперпараметров LightGBM")


if __name__ == "__main__":
    main()
