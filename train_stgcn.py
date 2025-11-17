"""
ST-GCN (Spatio-Temporal Graph Convolutional Network) для прогнозирования преступности
Реализация на чистом PyTorch с GPU ускорением
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')

# GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")


def calculate_pai(y_true, y_pred, k=0.2):
    """PAI метрика"""
    df = pd.DataFrame({'true': y_true, 'pred': y_pred})
    df = df.sort_values('pred', ascending=False)
    n_cells = int(len(df) * k)
    crimes_in_top = df.head(n_cells)['true'].sum()
    total_crimes = df['true'].sum()
    if total_crimes == 0:
        return 0.0
    pai = (crimes_in_top / total_crimes) / k
    return pai


class GraphConvolution(nn.Module):
    """Graph Convolution Layer"""

    def __init__(self, in_features, out_features):
        super(GraphConvolution, self).__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj):
        """
        Args:
            x: (batch_size, num_nodes, in_features)
            adj: (num_nodes, num_nodes) adjacency matrix

        Returns:
            (batch_size, num_nodes, out_features)
        """
        # Линейное преобразование
        support = torch.matmul(x, self.weight)  # (batch, nodes, out_features)

        # Граф convolution: AXW
        # adj: (nodes, nodes), support: (batch, nodes, out_features)
        output = torch.matmul(adj, support)  # Broadcast: (nodes, nodes) @ (batch, nodes, out_feat)

        # Добавляем bias
        output = output + self.bias

        return output


class TemporalConvolution(nn.Module):
    """1D Temporal Convolution"""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super(TemporalConvolution, self).__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )

    def forward(self, x):
        """
        Args:
            x: (batch_size, time_steps, features)

        Returns:
            (batch_size, time_steps, out_features)
        """
        # Conv1d expects (batch, channels, time)
        x = x.transpose(1, 2)  # (batch, features, time)
        x = self.conv(x)
        x = x.transpose(1, 2)  # (batch, time, features)
        return x


class STGCN(nn.Module):
    """
    Spatio-Temporal Graph Convolutional Network

    Архитектура:
    1. Temporal Conv → Graph Conv → Temporal Conv (ST-Block)
    2. ST-Block → ST-Block
    3. Temporal Conv → Fully Connected → Output
    """

    def __init__(self, num_nodes, num_features, num_time_steps, hidden_dim=64):
        super(STGCN, self).__init__()

        self.num_nodes = num_nodes
        self.num_time_steps = num_time_steps

        # ST-Block 1
        self.temporal_conv1 = TemporalConvolution(num_features, hidden_dim, kernel_size=3)
        self.graph_conv1 = GraphConvolution(hidden_dim, hidden_dim)
        self.temporal_conv2 = TemporalConvolution(hidden_dim, hidden_dim, kernel_size=3)

        # ST-Block 2
        self.temporal_conv3 = TemporalConvolution(hidden_dim, hidden_dim, kernel_size=3)
        self.graph_conv2 = GraphConvolution(hidden_dim, hidden_dim)
        self.temporal_conv4 = TemporalConvolution(hidden_dim, hidden_dim, kernel_size=3)

        # Output layer
        self.temporal_conv_out = TemporalConvolution(hidden_dim, hidden_dim // 2, kernel_size=3)
        self.fc = nn.Linear(hidden_dim // 2, 1)

        self.dropout = nn.Dropout(0.3)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        """
        Args:
            x: (batch_size, num_nodes, num_time_steps, num_features)
            adj: (num_nodes, num_nodes)

        Returns:
            (batch_size, num_nodes) - predictions for next time step
        """
        batch_size = x.size(0)

        # Reshape для обработки: (batch * nodes, time_steps, features)
        x = x.view(batch_size * self.num_nodes, self.num_time_steps, -1)

        # ST-Block 1
        x = self.temporal_conv1(x)  # (batch*nodes, time, hidden)
        x = self.relu(x)

        # Reshape для graph conv: (batch, nodes, time, hidden)
        x = x.view(batch_size, self.num_nodes, self.num_time_steps, -1)

        # Для каждого time step применяем graph conv
        outputs = []
        for t in range(self.num_time_steps):
            xt = x[:, :, t, :]  # (batch, nodes, hidden)
            xt = self.graph_conv1(xt, adj)  # (batch, nodes, hidden)
            outputs.append(xt.unsqueeze(2))  # (batch, nodes, 1, hidden)

        x = torch.cat(outputs, dim=2)  # (batch, nodes, time, hidden)

        # Reshape обратно
        x = x.view(batch_size * self.num_nodes, self.num_time_steps, -1)
        x = self.temporal_conv2(x)
        x = self.relu(x)
        x = self.dropout(x)

        # ST-Block 2
        x = self.temporal_conv3(x)
        x = self.relu(x)

        x = x.view(batch_size, self.num_nodes, self.num_time_steps, -1)

        outputs = []
        for t in range(self.num_time_steps):
            xt = x[:, :, t, :]
            xt = self.graph_conv2(xt, adj)
            outputs.append(xt.unsqueeze(2))

        x = torch.cat(outputs, dim=2)

        x = x.view(batch_size * self.num_nodes, self.num_time_steps, -1)
        x = self.temporal_conv4(x)
        x = self.relu(x)
        x = self.dropout(x)

        # Output
        x = self.temporal_conv_out(x)  # (batch*nodes, time, hidden/2)
        x = self.relu(x)

        # Берем последний time step
        x = x[:, -1, :]  # (batch*nodes, hidden/2)

        # Final prediction
        x = self.fc(x)  # (batch*nodes, 1)
        x = x.view(batch_size, self.num_nodes)  # (batch, nodes)

        return x


class CrimeDataset(Dataset):
    """Dataset для ST-GCN"""

    def __init__(self, df, feature_cols, time_window=4):
        self.time_window = time_window

        # Сортируем
        df = df.sort_values(['cell_id', 'week_start'])

        # Уникальные ячейки
        self.cell_ids = sorted(df['cell_id'].unique())
        self.cell_id_to_idx = {cid: idx for idx, cid in enumerate(self.cell_ids)}
        self.num_cells = len(self.cell_ids)

        # Уникальные недели
        self.weeks = sorted(df['week_start'].unique())
        self.num_weeks = len(self.weeks)

        # Создаем тензор (num_weeks, num_cells, num_features)
        self.features = np.zeros((self.num_weeks, self.num_cells, len(feature_cols)), dtype=np.float32)
        self.targets = np.zeros((self.num_weeks, self.num_cells), dtype=np.float32)

        for week_idx, week in enumerate(self.weeks):
            week_data = df[df['week_start'] == week]

            for _, row in week_data.iterrows():
                cell_id = row['cell_id']
                cell_idx = self.cell_id_to_idx[cell_id]

                features = row[feature_cols].values.astype(np.float32)
                features = np.nan_to_num(features, 0)

                self.features[week_idx, cell_idx, :] = features
                self.targets[week_idx, cell_idx] = row['crime_count']

    def __len__(self):
        # Количество окон
        return self.num_weeks - self.time_window

    def __getitem__(self, idx):
        # Окно: time_window недель → предсказание на week idx + time_window
        x = self.features[idx:idx+self.time_window]  # (time_window, num_cells, features)
        y = self.targets[idx+self.time_window]  # (num_cells,)

        # Транспонируем для ST-GCN: (num_cells, time_window, features)
        x = x.transpose(1, 0, 2)

        return torch.FloatTensor(x), torch.FloatTensor(y)


def build_adjacency_matrix(cell_ids, cell_centers, k_neighbors=8):
    """Построение adjacency matrix на основе k ближайших соседей"""

    print("Построение adjacency matrix...")

    from scipy.spatial import cKDTree

    # Координаты
    coords = []
    for cell_id in cell_ids:
        row = cell_centers[cell_centers['cell_id'] == cell_id]
        if len(row) > 0:
            coords.append([row['cell_lat_center'].iloc[0], row['cell_lon_center'].iloc[0]])
        else:
            coords.append([0, 0])

    coords = np.array(coords)

    # KD-tree
    tree = cKDTree(coords)

    # Adjacency matrix
    num_cells = len(cell_ids)
    adj = np.zeros((num_cells, num_cells), dtype=np.float32)

    for i in range(num_cells):
        # k ближайших (включая себя)
        distances, indices = tree.query(coords[i], k=min(k_neighbors+1, num_cells))

        for dist, j in zip(distances[1:], indices[1:]):  # Исключаем саму ячейку
            # Вес = exp(-distance / scale)
            if dist > 0:
                weight = np.exp(-dist * 111000 / 300)  # 300м scale
                adj[i, j] = weight
                adj[j, i] = weight  # Симметричная

    # Нормализация: D^{-1/2} A D^{-1/2}
    rowsum = adj.sum(axis=1)
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)

    adj_normalized = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt

    # Добавляем self-loops
    adj_normalized = adj_normalized + np.eye(num_cells)

    print(f"  Adjacency matrix: {adj_normalized.shape}")
    print(f"  Non-zero edges: {(adj_normalized > 0).sum() - num_cells} (без self-loops)")

    return adj_normalized


def train_stgcn(model, train_loader, val_loader, adj, epochs=50, lr=0.001):
    """Обучение ST-GCN"""

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # На GPU
    model = model.to(device)
    adj = torch.FloatTensor(adj).to(device)

    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            pred = model(x_batch, adj)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                pred = model(x_batch, adj)
                loss = criterion(pred, y_batch)
                val_loss += loss.item()

        val_loss /= len(val_loader)

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            # Сохраняем лучшую модель
            torch.save(model.state_dict(), 'best_stgcn_model.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Загружаем лучшую модель
    model.load_state_dict(torch.load('best_stgcn_model.pth', weights_only=True))

    return model


def main():
    print("="*80)
    print("ST-GCN: SPATIO-TEMPORAL GRAPH CONVOLUTIONAL NETWORK")
    print("="*80)

    start_time = datetime.now()

    # Загрузка данных
    print("\nЗагрузка данных...")
    df = pd.read_csv('FINAL_full_with_lags.csv')
    df['week_start'] = pd.to_datetime(df['week_start'])

    print(f"Загружено: {len(df):,} записей")

    # Признаки
    exclude_cols = ['cell_id', 'week_start', 'crime_count', 'cell_lat_center', 'cell_lon_center']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    print(f"Признаков: {len(feature_cols)}")

    # Temporal split
    cutoff_date = df['week_start'].max() - pd.Timedelta(weeks=4)
    train_df = df[df['week_start'] < cutoff_date]
    test_df = df[df['week_start'] >= cutoff_date]

    print(f"\nTrain: {len(train_df):,}, Test: {len(test_df):,}")

    # Создаем datasets
    print("\nСоздание datasets...")
    time_window = 4  # 4 недели истории

    train_dataset = CrimeDataset(train_df, feature_cols, time_window=time_window)
    test_dataset = CrimeDataset(test_df, feature_cols, time_window=time_window)

    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    print(f"  Num cells: {train_dataset.num_cells}")

    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Adjacency matrix
    cell_centers = df[['cell_id', 'cell_lat_center', 'cell_lon_center']].drop_duplicates()
    adj = build_adjacency_matrix(train_dataset.cell_ids, cell_centers, k_neighbors=8)

    # Модель
    print("\nСоздание ST-GCN модели...")
    model = STGCN(
        num_nodes=train_dataset.num_cells,
        num_features=len(feature_cols),
        num_time_steps=time_window,
        hidden_dim=64
    )

    print(f"  Параметров: {sum(p.numel() for p in model.parameters()):,}")

    # Обучение
    print("\n" + "="*80)
    print("ОБУЧЕНИЕ ST-GCN")
    print("="*80)

    model = train_stgcn(model, train_loader, test_loader, adj, epochs=50, lr=0.001)

    # Тестирование
    print("\n" + "="*80)
    print("ТЕСТИРОВАНИЕ")
    print("="*80)

    model.eval()
    all_preds = []
    all_targets = []

    adj_tensor = torch.FloatTensor(adj).to(device)

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)

            pred = model(x_batch, adj_tensor)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y_batch.numpy())

    # Объединяем
    y_pred = np.concatenate([p.reshape(-1) for p in all_preds])
    y_true = np.concatenate([t.reshape(-1) for t in all_targets])

    # Метрики
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    pai_10 = calculate_pai(y_true, y_pred, 0.10)
    pai_20 = calculate_pai(y_true, y_pred, 0.20)
    pai_30 = calculate_pai(y_true, y_pred, 0.30)

    print("\nРезультаты ST-GCN:")
    print(f"  Test RMSE:     {rmse:.4f}")
    print(f"  Test MAE:      {mae:.4f}")
    print(f"  Test R²:       {r2:.4f}")
    print(f"  Test PAI @10%: {pai_10:.3f}")
    print(f"  Test PAI @20%: {pai_20:.3f}")
    print(f"  Test PAI @30%: {pai_30:.3f}")

    elapsed = (datetime.now() - start_time).total_seconds()

    print("\n" + "="*80)
    print("✓✓✓ ST-GCN ЗАВЕРШЕНО! ✓✓✓")
    print("="*80)
    print(f"\nВремя: {elapsed/60:.1f} минут")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # Сравнение с baseline
    print("\n" + "="*80)
    print("СРАВНЕНИЕ С BASELINE")
    print("="*80)

    print("\nBaseline Random Forest:")
    print("  PAI @20%: 5.000")
    print("  R²: 0.9685")

    print(f"\nST-GCN:")
    print(f"  PAI @20%: {pai_20:.3f}")
    print(f"  R²: {r2:.4f}")

    if pai_20 > 5.0:
        print(f"\n✓ ST-GCN улучшил PAI на {(pai_20 - 5.0) / 5.0 * 100:.1f}%!")
    else:
        print(f"\n  ST-GCN не превзошел baseline")
        print("  Возможные причины:")
        print("  - POI уже кодируют пространственные паттерны")
        print("  - Недостаточно данных для deep learning")
        print("  - Нужен тюнинг гиперпараметров")


if __name__ == "__main__":
    main()
