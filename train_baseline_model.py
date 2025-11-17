"""
Обучение Baseline Random Forest модели для прогнозирования преступности
Согласно рекомендациям из научной литературы
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Установка стиля для графиков
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10


def calculate_pai(y_true, y_pred, k=0.2):
    """
    Prediction Accuracy Index (PAI)

    PAI показывает во сколько раз модель лучше случайного прогноза.

    PAI = (доля преступлений в топ-k% ячеек) / k

    Интерпретация:
    - PAI = 1.0: случайное угадывание
    - PAI = 2.0: модель в 2 раза лучше случайного
    - PAI > 3.0: отличный результат для криминологии

    Источник: Chainey et al. (2008)
    """
    # Создаем датафрейм с истинными и предсказанными значениями
    df = pd.DataFrame({
        'true': y_true,
        'pred': y_pred
    })

    # Сортируем по предсказанному риску (от высокого к низкому)
    df = df.sort_values('pred', ascending=False)

    # Берем топ k% ячеек с наивысшим предсказанным риском
    n_cells = int(len(df) * k)
    crimes_in_top = df.head(n_cells)['true'].sum()
    total_crimes = df['true'].sum()

    # PAI = (доля пойманных преступлений) / k
    if total_crimes == 0:
        return 0.0

    capture_rate = crimes_in_top / total_crimes
    pai = capture_rate / k

    return pai


def plot_feature_importance(model, feature_names, top_n=20):
    """Визуализация важности признаков"""

    importances = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    # Топ N признаков
    top_features = importances.head(top_n)

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_features)), top_features['importance'].values)
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Важность признака')
    plt.title(f'Топ-{top_n} важных признаков (Random Forest)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("\n✓ График важности признаков сохранен: feature_importance.png")

    return importances


def plot_predictions_vs_actual(y_true, y_pred):
    """График предсказанных vs реальных значений"""

    plt.figure(figsize=(10, 10))
    plt.scatter(y_true, y_pred, alpha=0.3, s=10)

    # Линия идеального предсказания
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([0, max_val], [0, max_val], 'r--', lw=2, label='Идеальное предсказание')

    plt.xlabel('Реальное количество преступлений')
    plt.ylabel('Предсказанное количество преступлений')
    plt.title('Предсказания vs Реальные значения')
    plt.legend()
    plt.tight_layout()
    plt.savefig('predictions_vs_actual.png', dpi=300, bbox_inches='tight')
    print("✓ График предсказаний сохранен: predictions_vs_actual.png")


def plot_pai_curve(y_true, y_pred):
    """График PAI для разных процентилей"""

    percentiles = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    pai_values = [calculate_pai(y_true, y_pred, k=k) for k in percentiles]

    plt.figure(figsize=(10, 6))
    plt.plot([p*100 for p in percentiles], pai_values, 'o-', linewidth=2, markersize=8)
    plt.axhline(y=1.0, color='r', linestyle='--', label='Случайное угадывание (PAI=1.0)')
    plt.axhline(y=2.0, color='g', linestyle='--', label='Хороший результат (PAI=2.0)')
    plt.xlabel('Топ k% ячеек')
    plt.ylabel('PAI (Prediction Accuracy Index)')
    plt.title('PAI кривая для разных процентилей')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('pai_curve.png', dpi=300, bbox_inches='tight')
    print("✓ PAI кривая сохранена: pai_curve.png")


def analyze_feature_groups(importances, feature_cols):
    """Анализ важности групп признаков"""

    # Определяем группы
    lag_features = [f for f in feature_cols if any(x in f for x in ['lag_', 'rolling_', 'ema_'])]
    poi_features = [f for f in feature_cols if 'poi_' in f]
    temporal_features = [f for f in feature_cols if any(x in f for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter', 'season'])]
    weather_features = [f for f in feature_cols if any(x in f.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort'])]
    crime_type_features = [f for f in feature_cols if f.startswith('crime_') and f != 'crime_count']

    groups = {
        'Лаговые': lag_features,
        'POI': poi_features,
        'Временные': temporal_features,
        'Погодные': weather_features,
        'Типы преступлений': crime_type_features
    }

    print("\n" + "="*80)
    print("АНАЛИЗ ВАЖНОСТИ ГРУПП ПРИЗНАКОВ")
    print("="*80)

    group_importance = {}
    for group_name, features in groups.items():
        total_importance = importances[importances['feature'].isin(features)]['importance'].sum()
        group_importance[group_name] = total_importance
        print(f"\n{group_name}:")
        print(f"  Количество признаков: {len(features)}")
        print(f"  Суммарная важность: {total_importance:.4f}")
        print(f"  Средняя важность: {total_importance/len(features):.6f}" if len(features) > 0 else "")

        # Топ-3 признака в группе
        top_in_group = importances[importances['feature'].isin(features)].head(3)
        if len(top_in_group) > 0:
            print(f"  Топ признаки в группе:")
            for idx, row in top_in_group.iterrows():
                print(f"    - {row['feature']}: {row['importance']:.6f}")

    # Визуализация групп
    plt.figure(figsize=(10, 6))
    groups_sorted = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
    names, values = zip(*groups_sorted)
    plt.barh(range(len(names)), values)
    plt.yticks(range(len(names)), names)
    plt.xlabel('Суммарная важность')
    plt.title('Важность групп признаков')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('group_importance.png', dpi=300, bbox_inches='tight')
    print("\n✓ График важности групп сохранен: group_importance.png")


def main():
    """Основная функция обучения модели"""

    print("="*80)
    print("ОБУЧЕНИЕ BASELINE RANDOM FOREST МОДЕЛИ")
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

    # Признаки (исключаем технические колонки)
    exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
    feature_cols = [c for c in train_df.columns if c not in exclude_cols]

    print(f"\nВсего признаков: {len(feature_cols)}")

    # Проверяем наличие групп признаков
    lag_features = [f for f in feature_cols if any(x in f for x in ['lag_', 'rolling_', 'ema_'])]
    poi_features = [f for f in feature_cols if 'poi_' in f]
    temporal_features = [f for f in feature_cols if any(x in f for x in ['year', 'month', 'week', 'day', 'sin', 'cos', 'holiday', 'weekend', 'quarter', 'season'])]
    weather_features = [f for f in feature_cols if any(x in f.lower() for x in ['temp', 'wind', 'precip', 'snow', 'comfort'])]
    crime_type_features = [f for f in feature_cols if f.startswith('crime_') and f != 'crime_count']

    print(f"  Лаговые:        {len(lag_features)}")
    print(f"  POI:            {len(poi_features)}")
    print(f"  Временные:      {len(temporal_features)}")
    print(f"  Погодные:       {len(weather_features)}")
    print(f"  Типы преступл.: {len(crime_type_features)}")

    # Подготовка данных
    X_train = train_df[feature_cols].values
    y_train = train_df['crime_count'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['crime_count'].values

    print(f"\nФорма данных:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_test: {y_test.shape}")

    # Проверка NaN
    nan_count = np.isnan(X_train).sum()
    if nan_count > 0:
        print(f"\n⚠ Внимание: {nan_count} NaN значений в обучающей выборке")
        print("Заполняем нулями...")
        X_train = np.nan_to_num(X_train, 0)
        X_test = np.nan_to_num(X_test, 0)

    # ========== ЭТАП 3: ОБУЧЕНИЕ МОДЕЛИ ==========
    print("\n" + "="*80)
    print("ЭТАП 3: ОБУЧЕНИЕ RANDOM FOREST")
    print("="*80)

    print("\nКонфигурация модели:")
    model_config = {
        'n_estimators': 100,
        'max_depth': 15,
        'min_samples_split': 50,
        'min_samples_leaf': 20,
        'max_features': 'sqrt',
        'random_state': 42,
        'n_jobs': -1,
        'verbose': 1
    }

    for key, value in model_config.items():
        print(f"  {key}: {value}")

    print("\nОбучение модели...")
    print("Это может занять несколько минут...\n")

    model = RandomForestRegressor(**model_config)
    model.fit(X_train, y_train)

    print("\n✓ Модель обучена!")

    # ========== ЭТАП 4: ПРЕДСКАЗАНИЯ ==========
    print("\n" + "="*80)
    print("ЭТАП 4: ПРЕДСКАЗАНИЯ")
    print("="*80)

    print("\nПредсказания на обучающей выборке...")
    y_train_pred = model.predict(X_train)

    print("Предсказания на тестовой выборке...")
    y_test_pred = model.predict(X_test)

    # ========== ЭТАП 5: ОЦЕНКА КАЧЕСТВА ==========
    print("\n" + "="*80)
    print("ЭТАП 5: ОЦЕНКА КАЧЕСТВА МОДЕЛИ")
    print("="*80)

    # Стандартные метрики
    print("\nСтандартные метрики:")
    print(f"\nTrain:")
    print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")
    print(f"  MAE:  {mean_absolute_error(y_train, y_train_pred):.4f}")
    print(f"  R²:   {r2_score(y_train, y_train_pred):.4f}")

    print(f"\nTest:")
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    print(f"  RMSE: {test_rmse:.4f}")
    print(f"  MAE:  {test_mae:.4f}")
    print(f"  R²:   {test_r2:.4f}")

    # PAI метрика (основная для криминологии!)
    print("\n" + "-"*80)
    print("PAI МЕТРИКА (Prediction Accuracy Index)")
    print("-"*80)
    print("PAI показывает во сколько раз модель лучше случайного прогноза")
    print("PAI = 1.0 → случайное угадывание")
    print("PAI = 2.0 → в 2 раза лучше случайного")
    print("PAI > 3.0 → отличный результат\n")

    pai_10 = calculate_pai(y_test, y_test_pred, k=0.10)
    pai_20 = calculate_pai(y_test, y_test_pred, k=0.20)
    pai_30 = calculate_pai(y_test, y_test_pred, k=0.30)

    print(f"Test PAI @10%: {pai_10:.3f}")
    print(f"Test PAI @20%: {pai_20:.3f}")
    print(f"Test PAI @30%: {pai_30:.3f}")

    # Интерпретация
    print("\nИнтерпретация PAI @20%:")
    if pai_20 < 1.5:
        print("  ⚠ Слабая модель (хуже или незначительно лучше случайного)")
    elif pai_20 < 2.0:
        print("  ✓ Приемлемая модель")
    elif pai_20 < 2.5:
        print("  ✓✓ Хорошая модель")
    elif pai_20 < 3.0:
        print("  ✓✓✓ Очень хорошая модель")
    else:
        print("  ✓✓✓✓ Отличная модель!")

    print(f"\nЭто означает: Топ-20% ячеек с наивысшим предсказанным риском")
    print(f"содержат {pai_20*20:.1f}% всех преступлений")

    # ========== ЭТАП 6: АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ ==========
    print("\n" + "="*80)
    print("ЭТАП 6: АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
    print("="*80)

    importances = plot_feature_importance(model, feature_cols, top_n=20)

    print("\nТоп-10 важных признаков:")
    for idx, row in importances.head(10).iterrows():
        print(f"  {row['feature']:40s}: {row['importance']:.6f}")

    # Анализ групп признаков
    analyze_feature_groups(importances, feature_cols)

    # ========== ЭТАП 7: ВИЗУАЛИЗАЦИЯ ==========
    print("\n" + "="*80)
    print("ЭТАП 7: ВИЗУАЛИЗАЦИЯ")
    print("="*80)

    plot_predictions_vs_actual(y_test, y_test_pred)
    plot_pai_curve(y_test, y_test_pred)

    # ========== ЭТАП 8: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ ==========
    print("\n" + "="*80)
    print("ЭТАП 8: СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
    print("="*80)

    # Сохраняем результаты в файл
    results = {
        'model': 'Random Forest Baseline',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'train_size': len(train_df),
        'test_size': len(test_df),
        'n_features': len(feature_cols),
        'test_rmse': test_rmse,
        'test_mae': test_mae,
        'test_r2': test_r2,
        'test_pai_10': pai_10,
        'test_pai_20': pai_20,
        'test_pai_30': pai_30,
        'model_config': model_config
    }

    with open('model_results.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("РЕЗУЛЬТАТЫ ОБУЧЕНИЯ BASELINE RANDOM FOREST\n")
        f.write("="*80 + "\n\n")

        for key, value in results.items():
            if key != 'model_config':
                f.write(f"{key}: {value}\n")

        f.write("\nModel Configuration:\n")
        for key, value in results['model_config'].items():
            f.write(f"  {key}: {value}\n")

        f.write("\n" + "-"*80 + "\n")
        f.write("Top 20 Feature Importance:\n")
        f.write("-"*80 + "\n")
        for idx, row in importances.head(20).iterrows():
            f.write(f"{row['feature']:40s}: {row['importance']:.6f}\n")

    print("\n✓ Результаты сохранены в model_results.txt")

    # Сохраняем важность всех признаков
    importances.to_csv('feature_importance_full.csv', index=False)
    print("✓ Полная таблица важности признаков: feature_importance_full.csv")

    # ========== ФИНАЛ ==========
    print("\n" + "="*80)
    print("✓✓✓ ОБУЧЕНИЕ ЗАВЕРШЕНО! ✓✓✓")
    print("="*80)

    print(f"\nВремя окончания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\nСозданные файлы:")
    print("  1. model_results.txt           - текстовый отчет с метриками")
    print("  2. feature_importance.png      - график топ-20 признаков")
    print("  3. feature_importance_full.csv - полная таблица важности")
    print("  4. group_importance.png        - важность групп признаков")
    print("  5. predictions_vs_actual.png   - график предсказаний vs реальные")
    print("  6. pai_curve.png               - PAI кривая")

    print("\nКлючевые метрики:")
    print(f"  Test R²:       {test_r2:.4f}")
    print(f"  Test RMSE:     {test_rmse:.4f}")
    print(f"  Test PAI @20%: {pai_20:.3f}")

    print("\n" + "="*80)
    print("СЛЕДУЮЩИЕ ШАГИ:")
    print("="*80)
    print("1. Изучите feature_importance.png - какие признаки самые важные?")
    print("2. Изучите group_importance.png - какие группы дают больше точности?")
    print("3. Рассмотрите ablation study - модели без определенных групп признаков")
    print("4. Попробуйте LightGBM модель (быстрее, часто точнее RF)")
    print("5. Добавьте spatial lag features (Phase 3)")


if __name__ == "__main__":
    main()
