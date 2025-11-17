"""
Улучшенная Random Forest модель с правильной временной валидацией
для прогнозирования преступности в Астане

Основные улучшения:
1. Temporal validation (без data leakage)
2. Правильная обработка дисбаланса классов
3. Feature engineering для временных признаков
4. Специализированные метрики (PAI)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)
from datetime import timedelta
import warnings
warnings.filterwarnings('ignore')

class ImprovedCrimePredictionModel:
    """
    Улучшенная модель прогнозирования преступности
    """
    
    def __init__(self, task_type='classification', n_estimators=100):
        """
        Parameters:
        -----------
        task_type : str
            'classification' для бинарной классификации (преступление да/нет)
            'regression' для прогнозирования количества преступлений
        """
        self.task_type = task_type
        
        if task_type == 'classification':
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=15,  # Ограничение глубины для избежания overfitting
                min_samples_split=50,
                min_samples_leaf=20,
                max_features='sqrt',
                class_weight='balanced',  # Обработка дисбаланса
                random_state=42,
                n_jobs=-1
            )
        else:
            self.model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=15,
                min_samples_split=50,
                min_samples_leaf=20,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )
    
    def temporal_train_test_split(self, df, date_column='date', test_weeks=4):
        """
        Правильное разделение временных рядов без data leakage
        
        Parameters:
        -----------
        df : pd.DataFrame
            Датафрейм с данными
        date_column : str
            Название колонки с датой
        test_weeks : int
            Количество недель для тестовой выборки
            
        Returns:
        --------
        train_df, test_df : tuple
            Обучающая и тестовая выборки
        """
        # Убедимся, что дата в правильном формате
        df[date_column] = pd.to_datetime(df[date_column])
        
        # Определяем дату разделения
        max_date = df[date_column].max()
        cutoff_date = max_date - timedelta(weeks=test_weeks)
        
        # Разделяем данные
        train_df = df[df[date_column] < cutoff_date].copy()
        test_df = df[df[date_column] >= cutoff_date].copy()
        
        print(f"Обучающая выборка: {train_df[date_column].min()} до {train_df[date_column].max()}")
        print(f"Тестовая выборка: {test_df[date_column].min()} до {test_df[date_column].max()}")
        print(f"Размер обучающей выборки: {len(train_df)}")
        print(f"Размер тестовой выборки: {len(test_df)}")
        
        return train_df, test_df
    
    def calculate_pai(self, y_true, y_pred, k=0.2):
        """
        Prediction Accuracy Index (PAI) - специализированная метрика для криминологии
        
        PAI показывает, насколько лучше модель предсказывает "горячие точки"
        по сравнению со случайным выбором
        
        Parameters:
        -----------
        y_true : array-like
            Истинные значения
        y_pred : array-like
            Предсказанные значения
        k : float
            Процент ячеек, которые мы будем патрулировать (top k%)
            
        Returns:
        --------
        pai : float
            PAI метрика (>1.0 означает, что модель лучше случайного выбора)
        """
        # Сортируем ячейки по предсказанному риску
        df = pd.DataFrame({'true': y_true, 'pred': y_pred})
        df = df.sort_values('pred', ascending=False)
        
        # Выбираем top k% ячеек
        n_cells = int(len(df) * k)
        top_cells = df.head(n_cells)
        
        # Считаем долю преступлений в top k% ячеек
        crimes_in_top = top_cells['true'].sum()
        total_crimes = df['true'].sum()
        
        if total_crimes == 0:
            return 0.0
        
        # PAI = (доля преступлений в top k%) / k
        pai = (crimes_in_top / total_crimes) / k
        
        return pai
    
    def train_and_evaluate(self, train_df, test_df, 
                          feature_columns, target_column,
                          date_column='date'):
        """
        Обучение и оценка модели с правильными метриками
        """
        # Подготовка данных
        X_train = train_df[feature_columns]
        y_train = train_df[target_column]
        X_test = test_df[feature_columns]
        y_test = test_df[target_column]
        
        print("\n" + "="*50)
        print("Обучение модели...")
        print("="*50)
        
        # Обучение
        self.model.fit(X_train, y_train)
        
        # Предсказания
        y_pred_train = self.model.predict(X_train)
        y_pred_test = self.model.predict(X_test)
        
        # Оценка
        results = {}
        
        if self.task_type == 'classification':
            # Метрики классификации
            results['train_precision'] = precision_score(y_train, y_pred_train, zero_division=0)
            results['train_recall'] = recall_score(y_train, y_pred_train, zero_division=0)
            results['train_f1'] = f1_score(y_train, y_pred_train, zero_division=0)
            
            results['test_precision'] = precision_score(y_test, y_pred_test, zero_division=0)
            results['test_recall'] = recall_score(y_test, y_pred_test, zero_division=0)
            results['test_f1'] = f1_score(y_test, y_pred_test, zero_division=0)
            
            print("\nКлассификация:")
            print(classification_report(y_test, y_pred_test))
            
        else:
            # Метрики регрессии
            results['train_mae'] = mean_absolute_error(y_train, y_pred_train)
            results['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_pred_train))
            
            results['test_mae'] = mean_absolute_error(y_test, y_pred_test)
            results['test_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_test))
            
            # PAI метрика
            results['train_pai_10'] = self.calculate_pai(y_train, y_pred_train, k=0.1)
            results['train_pai_20'] = self.calculate_pai(y_train, y_pred_train, k=0.2)
            
            results['test_pai_10'] = self.calculate_pai(y_test, y_pred_test, k=0.1)
            results['test_pai_20'] = self.calculate_pai(y_test, y_pred_test, k=0.2)
            
            print("\nРегрессия:")
            print(f"Train MAE: {results['train_mae']:.4f}")
            print(f"Test MAE: {results['test_mae']:.4f}")
            print(f"Train RMSE: {results['train_rmse']:.4f}")
            print(f"Test RMSE: {results['test_rmse']:.4f}")
            print(f"\nPAI метрики (top 10% ячеек):")
            print(f"Train PAI: {results['train_pai_10']:.4f}")
            print(f"Test PAI: {results['test_pai_10']:.4f}")
            print(f"\nPAI метрики (top 20% ячеек):")
            print(f"Train PAI: {results['train_pai_20']:.4f}")
            print(f"Test PAI: {results['test_pai_20']:.4f}")
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': feature_columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        results['feature_importance'] = feature_importance
        
        print("\nTop 10 важных признаков:")
        print(feature_importance.head(10))
        
        # Проверка на overfitting
        if self.task_type == 'regression':
            train_test_gap = results['train_mae'] - results['test_mae']
            print(f"\n⚠️ Разница между train и test MAE: {train_test_gap:.4f}")
            if abs(train_test_gap) > results['test_mae'] * 0.3:
                print("⚠️ ВНИМАНИЕ: Возможен overfitting!")
        
        return results, y_pred_test
    
    def save_model(self, filepath):
        """Сохранение модели"""
        import joblib
        joblib.dump(self.model, filepath)
        print(f"Модель сохранена: {filepath}")


# Пример использования
if __name__ == "__main__":
    print("""
    ╔════════════════════════════════════════════════════════════════╗
    ║   Улучшенная Random Forest модель для прогнозирования         ║
    ║              преступности в Астане                            ║
    ╚════════════════════════════════════════════════════════════════╝
    
    Ключевые улучшения:
    1. ✅ Temporal validation (без data leakage)
    2. ✅ Обработка дисбаланса классов
    3. ✅ PAI метрика для криминологии
    4. ✅ Контроль overfitting
    5. ✅ Feature importance анализ
    
    Следующие шаги:
    - Добавить POI данные от 2GIS
    - Добавить погодные данные
    - Рассмотреть переход к LightGBM/XGBoost
    - Затем к гибридной модели (Informer + ST-GCN)
    """)
