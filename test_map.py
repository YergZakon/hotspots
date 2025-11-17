import folium

# Тестовая карта
m = folium.Map(location=[51.1605, 71.4704], zoom_start=11)

# Добавляем тестовые точки
test_points = [
    {"lat": 51.1605, "lon": 71.4704, "name": "Центр Астаны"},
    {"lat": 51.1891, "lon": 71.2243, "name": "Тест 1"},
    {"lat": 51.2357, "lon": 71.1892, "name": "Тест 2"},
]

for point in test_points:
    folium.Circle(
        location=[point['lat'], point['lon']],
        radius=300,
        color='red',
        fill=True,
        fillColor='red',
        fillOpacity=0.6,
        popup=point['name']
    ).add_to(m)

# Сохраняем
m.save('test_map.html')
print("✓ Карта сохранена: test_map.html")
print("Откройте файл в браузере")
