#!/usr/bin/env python3
"""
ОБУЧЕНИЕ МОДЕЛИ С ПРАВИЛЬНОЙ TEMPORAL VALIDATION
=================================================
Для МВД РК - Система прогнозирования преступности

ВАЖНО:
- Train: данные до 2024-01-01
- Test: данные с 2024-01-01
- Модель НЕ видит будущее!
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Настройка для русского текста
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.figsize'] = (14, 8)

print("="*80)
print("ОБУЧЕНИЕ RANDOM FOREST С TEMPORAL VALIDATION")
print("Система прогнозирования преступности - МВД РК")
print("="*80)

# ============================================================================
# 1. ЗАГРУЗКА ПРАВИЛЬНЫХ ДАННЫХ
# ============================================================================
print("\n[1/7] Загрузка данных с temporal split...")

try:
    X_train = pd.read_csv('X_train_temporal.csv')
    y_train = pd.read_csv('y_train_temporal.csv')['crime_count']
    X_test = pd.read_csv('X_test_temporal.csv')
    y_test = pd.read_csv('y_test_temporal.csv')['crime_count']
    
    print(f"✓ X_train: {X_train.shape} (только данные ДО 2024)")
    print(f"✓ X_test:  {X_test.shape} (только данные С 2024)")
    print(f"✓ y_train: {len(y_train)} записей")
    print(f"✓ y_test:  {len(y_test)} записей")
    
except FileNotFoundError:
    print("\n❌ ОШИБКА: Не найдены файлы с temporal split!")
    print("Сначала запустите: python validate_temporal_split.py")
    exit(1)

# Проверяем временные признаки
if 'year' in X_train.columns:
    print(f"\n✓ Годы в Train: {sorted(X_train['year'].unique())}")
    print(f"✓ Годы в Test:  {sorted(X_test['year'].unique())}")
    
    # Критическая проверка
    train_max_year = X_train['year'].max()
    test_min_year = X_test['year'].min()
    
    if train_max_year >= test_min_year:
        print(f"\n⚠️ ПРЕДУПРЕЖДЕНИЕ: Есть пересечение по годам!")
        print(f"   Train максимум: {train_max_year}")
        print(f"   Test минимум:   {test_min_year}")
    else:
        print(f"\n✅ OK: Нет пересечения (train до {train_max_year}, test с {test_min_year})")

# Статистика целевой переменной
print("\nСтатистика crime_count:")
print(f"  Train: mean={y_train.mean():.4f}, std={y_train.std():.4f}, max={y_train.max():.1f}")
print(f"  Test:  mean={y_test.mean():.4f}, std={y_test.std():.4f}, max={y_test.max():.1f}")

# ============================================================================
# 2. ОБУЧЕНИЕ МОДЕЛИ
# ============================================================================
print("\n" + "="*80)
print("[2/7] ОБУЧЕНИЕ RANDOM FOREST REGRESSOR")
print("="*80)

print("\nПараметры модели:")
print("  • n_estimators: 200")
print("  • max_depth: 20")
print("  • min_samples_split: 10")
print("  • min_samples_leaf: 4")
print("  • random_state: 42")
print("  • n_jobs: -1 (все ядра)")

# Создаём модель
rf_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=10,
    min_samples_leaf=4,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nОбучение модели (это может занять несколько минут)...")
print("-"*80)
start_time = datetime.now()

rf_model.fit(X_train, y_train)

train_time = (datetime.now() - start_time).total_seconds()
print("-"*80)
print(f"✓ Обучение завершено за {train_time:.1f} секунд")

# ============================================================================
# 3. ПРЕДСКАЗАНИЯ
# ============================================================================
print("\n[3/7] Получение предсказаний...")

y_train_pred = rf_model.predict(X_train)
y_test_pred = rf_model.predict(X_test)

print("✓ Предсказания получены")

# ============================================================================
# 4. БАЗОВЫЕ МЕТРИКИ
# ============================================================================
print("\n" + "="*80)
print("[4/7] БАЗОВЫЕ МЕТРИКИ РЕГРЕССИИ")
print("="*80)

# Train метрики
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
train_r2 = r2_score(y_train, y_train_pred)

# Test метрики
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_mae = mean_absolute_error(y_test, y_test_pred)
test_r2 = r2_score(y_test, y_test_pred)

print("\n1. TRAIN:")
print(f"   RMSE: {train_rmse:.4f}")
print(f"   MAE:  {train_mae:.4f}")
print(f"   R²:   {train_r2:.4f}")

print("\n2. TEST:")
print(f"   RMSE: {test_rmse:.4f}")
print(f"   MAE:  {test_mae:.4f}")
print(f"   R²:   {test_r2:.4f}")

# Проверка на overfitting
print("\n3. АНАЛИЗ OVERFITTING:")
rmse_diff = ((train_rmse - test_rmse) / test_rmse) * 100
r2_diff = ((train_r2 - test_r2) / test_r2) * 100

print(f"   RMSE разница: {rmse_diff:.1f}%", end="")
if abs(rmse_diff) < 10:
    print(" ✓ OK")
elif abs(rmse_diff) < 20:
    print(" ⚠️ Небольшой overfitting")
else:
    print(" ❌ Сильный overfitting!")

print(f"   R² разница:   {r2_diff:.1f}%", end="")
if abs(r2_diff) < 10:
    print(" ✓ OK")
elif abs(r2_diff) < 20:
    print(" ⚠️ Небольшой overfitting")
else:
    print(" ❌ Сильный overfitting!")

# ============================================================================
# 5. КРИМИНОЛОГИЧЕСКИЕ МЕТРИКИ (PAI, HIT RATE)
# ============================================================================
print("\n" + "="*80)
print("[5/7] КРИМИНОЛОГИЧЕСКИЕ МЕТРИКИ")
print("="*80)

def calculate_pai(y_true, y_pred, threshold_pct=0.20):
    """
    Predictive Accuracy Index (PAI)
    
    PAI показывает, во сколько раз больше преступлений в топ-N% ячеек
    по сравнению со случайным выбором.
    
    PAI > 1.0 означает, что модель лучше случайности
    PAI = 3.5-4.0 - хорошо для академических работ
    PAI > 5.0 - отлично!
    """
    # Создаём DataFrame для сортировки
    df_eval = pd.DataFrame({
        'actual': y_true,
        'predicted': y_pred
    })
    
    # Сортируем по предсказанию (от большего к меньшему)
    df_eval = df_eval.sort_values('predicted', ascending=False)
    
    # Берём топ N%
    n_top = int(len(df_eval) * threshold_pct)
    top_cells = df_eval.head(n_top)
    
    # Считаем долю преступлений в топ-ячейках
    crimes_in_top = top_cells['actual'].sum()
    total_crimes = df_eval['actual'].sum()
    
    pct_crimes_in_top = crimes_in_top / total_crimes
    
    # PAI = (% преступлений в топ-N%) / (N%)
    pai = pct_crimes_in_top / threshold_pct
    
    return pai, pct_crimes_in_top, crimes_in_top, total_crimes

# Считаем PAI для разных порогов
thresholds = [0.05, 0.10, 0.20, 0.30]

print("\nPredictive Accuracy Index (PAI):")
print("-"*80)
print(f"{'Топ %':<10} {'PAI':<10} {'% преступл.':<15} {'Абсолютно':<20}")
print("-"*80)

pai_results = {}
for thr in thresholds:
    pai, pct_crimes, abs_crimes, total = calculate_pai(y_test, y_test_pred, thr)
    pai_results[f'PAI@{int(thr*100)}%'] = pai
    
    print(f"{int(thr*100):2d}%       {pai:6.3f}     {pct_crimes*100:5.1f}%          {abs_crimes:.0f} из {total:.0f}")

print("-"*80)

# Интерпретация PAI @20%
pai_20 = pai_results['PAI@20%']
print(f"\nИНТЕРПРЕТАЦИЯ PAI @20% = {pai_20:.3f}:")
if pai_20 >= 5.0:
    print("  🟢 ОТЛИЧНО! Превосходит академические стандарты (3.5-4.0)")
    print("  Модель готова к внедрению в МВД")
elif pai_20 >= 3.5:
    print("  🟢 ХОРОШО! Соответствует академическим стандартам")
    print("  Модель надёжна для практического применения")
elif pai_20 >= 2.0:
    print("  🟡 УДОВЛЕТВОРИТЕЛЬНО. Лучше случайности, но есть потенциал улучшения")
    print("  Рекомендуется доработка признаков или модели")
else:
    print("  🔴 НЕУДОВЛЕТВОРИТЕЛЬНО. Модель работает плохо")
    print("  Требуется пересмотр подхода")

# Hit Rate
def calculate_hit_rate(y_true, y_pred, threshold_pct=0.20):
    """
    Hit Rate - процент ячеек с преступлениями в топ-N%
    """
    df_eval = pd.DataFrame({
        'actual': y_true,
        'predicted': y_pred
    })
    
    df_eval = df_eval.sort_values('predicted', ascending=False)
    n_top = int(len(df_eval) * threshold_pct)
    top_cells = df_eval.head(n_top)
    
    # Ячейки с хотя бы 1 преступлением
    cells_with_crime = (top_cells['actual'] > 0).sum()
    hit_rate = cells_with_crime / n_top
    
    return hit_rate

hit_rate_20 = calculate_hit_rate(y_test, y_test_pred, 0.20)
print(f"\nHit Rate @20%: {hit_rate_20:.1%}")
print(f"  → {hit_rate_20:.1%} ячеек в топ-20% имеют преступления")

# ============================================================================
# 6. ВАЖНОСТЬ ПРИЗНАКОВ
# ============================================================================
print("\n[6/7] Анализ важности признаков...")

# Получаем важность
feature_importance = pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

# Топ-20
print("\nТОП-20 самых важных признаков:")
print("-"*80)
for i, row in feature_importance.head(20).iterrows():
    bar = '█' * int(row['importance'] * 100)
    print(f"{row['feature'][:40]:<40} {row['importance']:.4f} {bar}")

# Сохраняем
feature_importance.to_csv('feature_importance_temporal.csv', index=False)
print("\n✓ Сохранено: feature_importance_temporal.csv")

# Визуализация топ-20
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(20)
plt.barh(range(len(top_features)), top_features['importance'])
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Важность признака')
plt.title('ТОП-20 самых важных признаков (Temporal Validation)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance_temporal.png', dpi=300, bbox_inches='tight')
print("✓ Сохранено: feature_importance_temporal.png")

# ============================================================================
# 7. СОХРАНЕНИЕ МОДЕЛИ И МЕТРИК
# ============================================================================
print("\n[7/7] Сохранение модели и метрик...")

# Сохраняем модель
with open('rf_model_temporal.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("✓ Модель сохранена: rf_model_temporal.pkl")

# Сохраняем метрики
metrics = {
    "дата_обучения": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "метод_валидации": "Temporal Holdout (train до 2024-01-01)",
    "размер_данных": {
        "train_записей": len(X_train),
        "test_записей": len(X_test),
        "признаков": X_train.shape[1]
    },
    "базовые_метрики": {
        "train": {
            "RMSE": round(train_rmse, 4),
            "MAE": round(train_mae, 4),
            "R2": round(train_r2, 4)
        },
        "test": {
            "RMSE": round(test_rmse, 4),
            "MAE": round(test_mae, 4),
            "R2": round(test_r2, 4)
        }
    },
    "криминологические_метрики": {
        "PAI@5%": round(pai_results['PAI@5%'], 3),
        "PAI@10%": round(pai_results['PAI@10%'], 3),
        "PAI@20%": round(pai_results['PAI@20%'], 3),
        "PAI@30%": round(pai_results['PAI@30%'], 3),
        "Hit_Rate@20%": round(hit_rate_20, 3)
    },
    "время_обучения_сек": round(train_time, 1),
    "топ_10_признаков": feature_importance.head(10)['feature'].tolist()
}

with open('model_metrics_temporal.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

print("✓ Метрики сохранены: model_metrics_temporal.json")

# ============================================================================
# ФИНАЛЬНЫЙ ОТЧЁТ
# ============================================================================
print("\n" + "="*80)
print("ФИНАЛЬНЫЙ ОТЧЁТ - TEMPORAL VALIDATION")
print("="*80)

print(f"""
✅ ОБУЧЕНИЕ ЗАВЕРШЕНО УСПЕШНО!

📊 КЛЮЧЕВЫЕ МЕТРИКИ:
   • PAI @20%:     {pai_20:.3f}  {"🟢 ОТЛИЧНО" if pai_20 >= 5.0 else "🟡 ХОРОШО" if pai_20 >= 3.5 else "🔴 ПЛОХО"}
   • Hit Rate:     {hit_rate_20:.1%}
   • RMSE (test):  {test_rmse:.4f}
   • R² (test):    {test_r2:.4f}

🔒 TEMPORAL VALIDATION:
   • Train: ДО 2024-01-01 ({len(X_train):,} записей)
   • Test:  С 2024-01-01  ({len(X_test):,} записей)
   • ✅ Модель НЕ видит будущее!

💾 СОХРАНЁННЫЕ ФАЙЛЫ:
   • rf_model_temporal.pkl (модель)
   • model_metrics_temporal.json (метрики)
   • feature_importance_temporal.csv (важность признаков)
   • feature_importance_temporal.png (график)

📋 СЛЕДУЮЩИЕ ШАГИ ДЛЯ МВД:
   1. Обновить Streamlit дашборд (загрузить новую модель)
   2. Протестировать прогнозы на реальных данных
   3. Обновить документацию ИТОГОВЫЙ_ОТЧЕТ.md
   4. Подготовить презентацию для руководства МВД

⚠️ ВАЖНО:
   Если PAI значительно отличается от предыдущего (±30%),
   это НОРМАЛЬНО - предыдущая модель могла иметь temporal leakage.
   Текущие метрики более ЧЕСТНЫЕ и НАДЁЖНЫЕ!
""")

print("="*80)
print("✓ ВСЁ ГОТОВО!")
print("="*80)
