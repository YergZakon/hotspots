# 🚀 Quick Start Guide
## Немедленные действия для улучшения вашей модели

---

## 📋 Что вам передано

В папке `crime-prediction-upgrade/` вы найдете:

1. **`improved_rf_model.py`** - Улучшенная Random Forest с:
   - Temporal validation (без data leakage)
   - PAI метрика для криминологии
   - Обработка overfitting
   - Feature importance анализ

2. **`poi_feature_engineering.py`** - Pipeline для интеграции POI от 2GIS:
   - 3 метода создания признаков из POI
   - Интеграция погодных данных
   - Готовые функции для обработки

3. **`ROADMAP.md`** - Детальный план на 6 месяцев до публикации

---

## ⚡ Запуск за 5 минут

### Шаг 1: Установка зависимостей

```bash
pip install pandas numpy scikit-learn geopandas shapely scipy joblib
```

### Шаг 2: Подготовка ваших данных

Убедитесь, что ваш CSV имеет следующие колонки:
- `date` - дата в формате YYYY-MM-DD
- `latitude`, `longitude` - координаты ячейки
- `crime_count` - количество преступлений (или бинарная метка)
- Все остальные признаки

### Шаг 3: Запуск улучшенной модели

```python
from improved_rf_model import ImprovedCrimePredictionModel

# Загрузка данных
import pandas as pd
data = pd.read_csv('your_crime_data.csv')

# Создание модели
model = ImprovedCrimePredictionModel(task_type='regression')

# Правильное разделение данных (temporal split)
train_df, test_df = model.temporal_train_test_split(
    data, 
    date_column='date',
    test_weeks=4
)

# Определение признаков
feature_columns = [col for col in data.columns 
                   if col not in ['date', 'crime_count', 'latitude', 'longitude']]

# Обучение и оценка
results, predictions = model.train_and_evaluate(
    train_df, 
    test_df,
    feature_columns=feature_columns,
    target_column='crime_count',
    date_column='date'
)

# Сохранение модели
model.save_model('improved_rf_model.pkl')
```

### Шаг 4: Анализ результатов

Модель выведет:
- ✅ MAE, RMSE метрики
- ✅ PAI @10% и PAI @20% (ключевая метрика для криминологии)
- ✅ Top-10 важных признаков
- ✅ Предупреждение об overfitting

**Ожидаемое улучшение:** PAI должен вырасти с ~1.5 до ~2.0+

---

## 🎯 Критические исправления (сделайте СЕЙЧАС)

### ❌ Проблема 1: Data Leakage

**Ваш текущий код (скорее всего):**
```python
# ❌ НЕПРАВИЛЬНО
X_train, X_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

**Правильный подход:**
```python
# ✅ ПРАВИЛЬНО
cutoff_date = data['date'].max() - pd.Timedelta(weeks=4)
train = data[data['date'] < cutoff_date]
test = data[data['date'] >= cutoff_date]
```

**Почему это важно:** Случайное разделение приводит к тому, что модель "видит будущее" через похожие паттерны в тестовой выборке.

### ❌ Проблема 2: Неправильные метрики

**Вместо accuracy используйте:**
```python
from improved_rf_model import ImprovedCrimePredictionModel

# PAI показывает эффективность для правоохранительных органов
pai_20 = model.calculate_pai(y_true, y_pred, k=0.2)
print(f"PAI @20%: {pai_20:.2f}")
# PAI > 2.0 означает, что модель в 2 раза лучше случайного выбора
```

### ❌ Проблема 3: Overfitting

**Добавьте ограничения:**
```python
from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,              # ← Ограничьте глубину!
    min_samples_split=50,      # ← Увеличьте минимум
    min_samples_leaf=20,       # ← Больше примеров в листьях
    max_features='sqrt',       # ← Не все признаки сразу
    random_state=42
)
```

---

## 📊 Интеграция POI от 2GIS

Когда получите данные от 2GIS:

```python
from poi_feature_engineering import POIFeatureEngineering

# Инициализация
poi_eng = POIFeatureEngineering(grid_size=300)

# Загрузка POI от 2GIS
# Ожидаемый формат CSV:
# id, name, category, latitude, longitude
poi_df = pd.read_csv('2gis_poi_data.csv')

# Создание всех POI признаков
crime_with_poi = poi_eng.create_all_poi_features(
    crime_df=your_crime_data,
    poi_df=poi_df
)

# Теперь у вас есть дополнительные колонки:
# - poi_bars_nightclubs_count
# - poi_bars_nightclubs_dist_1
# - poi_bars_nightclubs_weighted
# И так далее для каждой категории
```

**Ожидаемое улучшение:** +10-15% к PAI

---

## 📈 Измерение прогресса

### Baseline (ваша текущая модель):
```
PAI @20%: ~1.5-2.0 (с overfitting)
```

### После исправлений:
```
PAI @20%: ~2.0-2.2 (честная оценка)
Train/Test gap: < 10%
```

### После добавления POI:
```
PAI @20%: ~2.5-3.0
Feature importance: POI в top-5
```

### После добавления погоды:
```
PAI @20%: ~2.8-3.2
```

### Финальная гибридная модель:
```
PAI @20%: ~3.5-4.0 (публикационный уровень)
```

---

## 🔧 Частые ошибки и решения

### Ошибка 1: "KeyError: 'date'"
**Решение:** Убедитесь, что колонка даты называется именно 'date' или передайте правильное имя:
```python
model.temporal_train_test_split(data, date_column='ваша_колонка_даты')
```

### Ошибка 2: "POI файл не найден"
**Решение:** Сначала получите данные от 2GIS. Тем временем можете:
1. Использовать OpenStreetMap (бесплатно, но менее точно)
2. Сосредоточиться на исправлении текущей модели

### Ошибка 3: Низкий PAI (<1.5)
**Причины:**
- Недостаточно информативных признаков
- Неправильная предобработка
- Слишком сильная регуляризация

**Решение:** Проверьте feature importance, добавьте POI данные

---

## 📞 Следующие шаги

### Эта неделя:
- [ ] Запустить improved_rf_model.py на ваших данных
- [ ] Получить baseline PAI с temporal validation
- [ ] Начать процесс получения POI от 2GIS

### Через 2 недели:
- [ ] Интегрировать POI данные
- [ ] Достичь PAI > 2.5
- [ ] Подготовить погодные данные

### Через месяц:
- [ ] Начать экспериментировать с LightGBM
- [ ] Добавить spatial features
- [ ] Подготовить comparative analysis

---

## 💡 Важные заметки

1. **PAI - это главная метрика** для криминологических исследований. Она показывает, насколько эффективно модель помогает правоохранительным органам.

2. **Temporal validation обязателен** для временных рядов. Random split даст оптимистичные, но нереалистичные результаты.

3. **POI данные критически важны** согласно Routine Activity Theory. Без них модель будет неполной.

4. **Overfitting - враг №1**. Лучше более простая модель, которая обобщает, чем сложная, которая переобучилась.

5. **Документируйте всё**. Вам нужна публикация, а значит воспроизводимость результатов.

---

## 📚 Полезные команды

```bash
# Проверить версии библиотек
pip list | grep -E 'pandas|scikit-learn|numpy'

# Запустить тесты модели
python improved_rf_model.py

# Посмотреть структуру данных
python -c "import pandas as pd; df = pd.read_csv('data.csv'); print(df.info())"

# Проверить размер данных
python -c "import pandas as pd; print(pd.read_csv('data.csv').shape)"
```

---

## 🎓 Дополнительные ресурсы

В файле `ROADMAP.md` вы найдете:
- Детальный 6-месячный план
- Технический стек для каждой фазы
- Ссылки на статьи и код
- Целевые журналы для публикации

---

## ✅ Checklist первой недели

- [ ] Установлены все зависимости
- [ ] Запущен improved_rf_model.py
- [ ] Получен baseline PAI с temporal validation
- [ ] Идентифицированы top-10 важных признаков
- [ ] Начат процесс получения POI от 2GIS
- [ ] Изучена документация по PAI метрике
- [ ] Прочитан ROADMAP.md

---

**Помните:** Вы уже проделали большую работу! Теперь нужно:
1. Исправить методологические ошибки (temporal validation)
2. Добавить правильные метрики (PAI)
3. Интегрировать POI данные

И вы будете готовы к публикации! 🚀

**Удачи!**
