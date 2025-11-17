#!/usr/bin/env python3
"""
ПРОВЕРКА ДОСТОВЕРНОСТИ ДАННЫХ ДЛЯ МВД РК
==========================================
Этот скрипт проверяет и исправляет temporal data leakage:
1. Проверяет, есть ли данные 2024-2025 в обучающей выборке
2. Создаёт ПРАВИЛЬНЫЙ temporal split (train до 2024, test с 2024)
3. Генерирует отчёт о достоверности данных
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("ПРОВЕРКА ДОСТОВЕРНОСТИ ДАННЫХ - TEMPORAL VALIDATION")
print("Система прогнозирования преступности для МВД РК")
print("="*80)

# ============================================================================
# 1. ЗАГРУЗКА И АНАЛИЗ ТЕКУЩИХ ДАННЫХ
# ============================================================================
print("\n[1/5] Анализ текущих данных...")

# Проверяем, какие файлы есть
import os
data_files = [
    'FINAL_train_with_lags.csv',
    'X_train_raw.csv',
    'X_test_raw.csv',
    'y_train.csv',
    'y_test.csv'
]

available_files = [f for f in data_files if os.path.exists(f)]
print(f"Найдено файлов: {len(available_files)}/{len(data_files)}")

if 'FINAL_train_with_lags.csv' in available_files:
    print("\n✓ Найден основной файл: FINAL_train_with_lags.csv")
    df = pd.read_csv('FINAL_train_with_lags.csv')
    
    # Преобразуем дату
    if 'week_start' in df.columns:
        df['week_start'] = pd.to_datetime(df['week_start'])
        date_col = 'week_start'
    elif 'дата' in df.columns:
        df['дата'] = pd.to_datetime(df['дата'])
        date_col = 'дата'
    else:
        print("⚠️ ОШИБКА: Не найдена колонка с датами!")
        exit(1)
    
    print(f"✓ Данные загружены: {df.shape[0]} записей")
    print(f"✓ Колонка с датой: '{date_col}'")
    
else:
    print("⚠️ ОШИБКА: Не найден файл FINAL_train_with_lags.csv")
    print("Убедитесь, что вы запускаете скрипт в правильной директории")
    exit(1)

# ============================================================================
# 2. АНАЛИЗ ВРЕМЕННОГО ДИАПАЗОНА
# ============================================================================
print("\n[2/5] Анализ временного диапазона данных...")

min_date = df[date_col].min()
max_date = df[date_col].max()
date_range = (max_date - min_date).days / 365.25

print(f"\nВременной диапазон:")
print(f"  Начало:     {min_date.strftime('%Y-%m-%d')}")
print(f"  Конец:      {max_date.strftime('%Y-%m-%d')}")
print(f"  Длительность: {date_range:.1f} лет")

# Анализ по годам
print("\nРаспределение по годам:")
year_counts = df[date_col].dt.year.value_counts().sort_index()
for year, count in year_counts.items():
    pct = (count / len(df)) * 100
    bar = '█' * int(pct / 2)
    
    # Выделяем проблемные годы
    if year >= 2024:
        marker = " ⚠️ ПРОБЛЕМА: данные должны быть в TEST!"
    else:
        marker = " ✓ OK"
    
    print(f"  {year}: {count:7,} ({pct:5.2f}%) {bar}{marker}")

# ============================================================================
# 3. ПРОВЕРКА СУЩЕСТВУЮЩИХ TRAIN/TEST
# ============================================================================
print("\n[3/5] Проверка существующих Train/Test файлов...")

if 'X_train_raw.csv' in available_files and 'y_train.csv' in available_files:
    X_train_old = pd.read_csv('X_train_raw.csv')
    y_train_old = pd.read_csv('y_train.csv')
    
    print(f"\n✓ Train: {X_train_old.shape[0]} записей")
    
    # Проверяем, есть ли временные признаки
    temporal_features = ['год', 'year', 'месяц', 'month']
    found_features = [f for f in temporal_features if f in X_train_old.columns]
    
    if found_features:
        time_col = found_features[0]
        print(f"✓ Найдена временная колонка: '{time_col}'")
        
        # Проверяем диапазон лет
        if time_col in ['год', 'year']:
            train_years = X_train_old[time_col].unique()
            print(f"\nГоды в TRAIN: {sorted(train_years)}")
            
            # ❌ КРИТИЧЕСКАЯ ПРОВЕРКА
            problematic_years = [y for y in train_years if y >= 2024]
            if problematic_years:
                print(f"\n❌ КРИТИЧЕСКАЯ ПРОБЛЕМА ОБНАРУЖЕНА!")
                print(f"В обучающей выборке есть данные за {problematic_years}!")
                print("Это означает TEMPORAL DATA LEAKAGE - модель видит будущее!")
                print("\nПОСЛЕДСТВИЯ:")
                print("  1. Завышенная точность на тесте (ложная)")
                print("  2. Плохие прогнозы в production")
                print("  3. МВД получит ненадёжную систему")
                has_leakage = True
            else:
                print("\n✓ OK: В TRAIN нет данных за 2024-2025")
                has_leakage = False
    else:
        print("⚠️ Не найдены временные признаки в Train")
        has_leakage = None
else:
    print("⚠️ Существующие Train/Test файлы не найдены")
    has_leakage = None

# ============================================================================
# 4. СОЗДАНИЕ ПРАВИЛЬНОГО TEMPORAL SPLIT
# ============================================================================
print("\n" + "="*80)
print("[4/5] СОЗДАНИЕ ПРАВИЛЬНОГО TEMPORAL SPLIT")
print("="*80)

# Определяем границу
CUTOFF_DATE = '2024-01-01'
cutoff = pd.to_datetime(CUTOFF_DATE)

print(f"\nГраница Train/Test: {CUTOFF_DATE}")
print("  Train: ВСЕ данные ДО 2024-01-01")
print("  Test:  ВСЕ данные С 2024-01-01 и позже")
print("\nПРИЧИНА: Временная валидация - модель НЕ должна видеть будущее!")

# Разделяем данные
train_mask = df[date_col] < cutoff
test_mask = df[date_col] >= cutoff

train_df = df[train_mask].copy()
test_df = df[test_mask].copy()

print(f"\nРезультат разделения:")
print(f"  Train: {len(train_df):,} записей ({len(train_df)/len(df)*100:.1f}%)")
print(f"    Период: {train_df[date_col].min().strftime('%Y-%m-%d')} → {train_df[date_col].max().strftime('%Y-%m-%d')}")
print(f"    Лет: {(train_df[date_col].max() - train_df[date_col].min()).days / 365.25:.1f}")

print(f"\n  Test:  {len(test_df):,} записей ({len(test_df)/len(df)*100:.1f}%)")
print(f"    Период: {test_df[date_col].min().strftime('%Y-%m-%d')} → {test_df[date_col].max().strftime('%Y-%m-%d')}")
print(f"    Лет: {(test_df[date_col].max() - test_df[date_col].min()).days / 365.25:.1f}")

# Проверяем пересечение (должно быть 0)
overlap = len(train_df[train_df[date_col] >= cutoff])
print(f"\n✓ Пересечение: {overlap} записей (должно быть 0)")

if overlap > 0:
    print("❌ ОШИБКА: Есть пересечение между train и test!")
    
# ============================================================================
# 5. СОХРАНЕНИЕ ПРАВИЛЬНЫХ ДАННЫХ
# ============================================================================
print("\n[5/5] Сохранение правильных данных...")

# Определяем признаки и целевую переменную
# Для пространственно-временного прогнозирования
if 'crime_count' in df.columns:
    target_col = 'crime_count'
    non_feature_cols = ['cell_id', date_col, target_col]
elif 'квалификация' in df.columns:
    target_col = 'квалификация'
    non_feature_cols = ['номер материала', 'дата', target_col, 'квалификация_код']
else:
    print("⚠️ Не найдена целевая переменная!")
    target_col = None
    non_feature_cols = ['cell_id', date_col]

if target_col:
    # Выделяем признаки
    feature_cols = [col for col in df.columns if col not in non_feature_cols]
    
    # Train
    X_train_new = train_df[feature_cols]
    y_train_new = train_df[target_col]
    
    # Test
    X_test_new = test_df[feature_cols]
    y_test_new = test_df[target_col]
    
    # Сохраняем
    X_train_new.to_csv('X_train_temporal.csv', index=False)
    y_train_new.to_csv('y_train_temporal.csv', index=False)
    X_test_new.to_csv('X_test_temporal.csv', index=False)
    y_test_new.to_csv('y_test_temporal.csv', index=False)
    
    print(f"\n✓ Сохранено:")
    print(f"  X_train_temporal.csv: {X_train_new.shape}")
    print(f"  y_train_temporal.csv: {len(y_train_new)} записей")
    print(f"  X_test_temporal.csv:  {X_test_new.shape}")
    print(f"  y_test_temporal.csv:  {len(y_test_new)} записей")
    
    # Сохраняем также полные данные (для анализа)
    train_df.to_csv('train_temporal_full.csv', index=False)
    test_df.to_csv('test_temporal_full.csv', index=False)
    print(f"\n✓ Полные данные:")
    print(f"  train_temporal_full.csv")
    print(f"  test_temporal_full.csv")

# ============================================================================
# 6. ОТЧЁТ О ДОСТОВЕРНОСТИ
# ============================================================================
print("\n" + "="*80)
print("ОТЧЁТ О ДОСТОВЕРНОСТИ ДАННЫХ")
print("="*80)

report = {
    "дата_проверки": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "общая_информация": {
        "всего_записей": len(df),
        "период_данных": {
            "начало": min_date.strftime("%Y-%m-%d"),
            "конец": max_date.strftime("%Y-%m-%d"),
            "лет": round(date_range, 2)
        }
    },
    "temporal_leakage": {
        "обнаружен": has_leakage if has_leakage is not None else "неизвестно",
        "описание": "Данные 2024-2025 в train" if has_leakage else "OK"
    },
    "новый_split": {
        "граница": CUTOFF_DATE,
        "train": {
            "записей": len(train_df),
            "процент": round(len(train_df)/len(df)*100, 1),
            "период": f"{train_df[date_col].min().strftime('%Y-%m-%d')} → {train_df[date_col].max().strftime('%Y-%m-%d')}"
        },
        "test": {
            "записей": len(test_df),
            "процент": round(len(test_df)/len(df)*100, 1),
            "период": f"{test_df[date_col].min().strftime('%Y-%m-%d')} → {test_df[date_col].max().strftime('%Y-%m-%d')}"
        }
    },
    "рекомендации": [
        "Использовать X_train_temporal.csv и y_train_temporal.csv для обучения",
        "Использовать X_test_temporal.csv и y_test_temporal.csv для валидации",
        "НЕ использовать старые файлы X_train_raw.csv (если там есть 2024-2025)",
        "Переобучить модель на правильных данных",
        "Пересчитать все метрики (PAI, Hit Rate и т.д.)"
    ]
}

# Сохраняем отчёт
with open('data_validation_report.json', 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\n✓ Отчёт сохранён: data_validation_report.json")

# Красивый вывод
print("\n" + "="*80)
print("ВЫВОДЫ И РЕКОМЕНДАЦИИ")
print("="*80)

if has_leakage:
    print("\n❌ КРИТИЧЕСКАЯ ПРОБЛЕМА ОБНАРУЖЕНА:")
    print("   В обучающей выборке есть данные за 2024-2025!")
    print("\n🔧 ОБЯЗАТЕЛЬНЫЕ ДЕЙСТВИЯ:")
    print("   1. Использовать новые файлы X_train_temporal.csv / y_train_temporal.csv")
    print("   2. Переобучить модель Random Forest")
    print("   3. Пересчитать ВСЕ метрики")
    print("   4. Обновить ИТОГОВЫЙ_ОТЧЕТ.md с новыми результатами")
elif has_leakage == False:
    print("\n✅ ХОРОШИЕ НОВОСТИ:")
    print("   В старой обучающей выборке НЕТ temporal leakage")
    print("\n💡 РЕКОМЕНДАЦИЯ:")
    print("   Всё равно используйте новый temporal split для:")
    print("   - Большей прозрачности для МВД")
    print("   - Соответствия научным стандартам")
    print("   - Уверенности в результатах")
else:
    print("\n⚠️ ПРЕДУПРЕЖДЕНИЕ:")
    print("   Не удалось проверить старые файлы")
    print("\n💡 РЕКОМЕНДАЦИЯ:")
    print("   Использовать новый temporal split для гарантии")

print("\n" + "="*80)
print("СЛЕДУЮЩИЕ ШАГИ ДЛЯ МВД:")
print("="*80)
print("""
1. Переобучение модели:
   python train_model_temporal.py  # Используйте новый скрипт

2. Проверка метрик:
   - PAI @20% должен быть немного НИЖЕ (это нормально!)
   - Если PAI сильно упал (>30%) → нужен анализ

3. Обновление дашборда:
   - Убедитесь, что Streamlit использует правильную модель
   - Проверьте прогнозы на тестовых данных

4. Документация для МВД:
   - Обновите ИТОГОВЫЙ_ОТЧЕТ.md
   - Укажите метод валидации: "Temporal Holdout (train до 2024)"
   - Это добавит доверия к системе!
""")

print("\n" + "="*80)
print("✓ ПРОВЕРКА ЗАВЕРШЕНА")
print("="*80)
