"""Jalankan dari folder proyek: python train.py"""

from pathlib import Path
from copy import deepcopy
import json
import platform
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
def display(value):
    print(value.to_string(index=False) if hasattr(value, "to_string") else value)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.mkldnn.enabled = False

RESULTS = Path('results')
RESULTS.mkdir(exist_ok=True)
print('Python:', platform.python_version())
print('PyTorch:', torch.__version__)
print('Perangkat: CPU')


local_data = Path('data/air_passengers.csv')
if local_data.exists():
    df = pd.read_csv(local_data, parse_dates=['month'])
else:
    url = 'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv'
    raw = pd.read_csv(url)
    df = pd.DataFrame({
        'month': pd.date_range('1949-01-01', periods=len(raw), freq='MS'),
        'passengers': raw['value'].to_numpy()
    })

df = df.sort_values('month').reset_index(drop=True)
assert len(df) == 144 and not df.isna().any().any()
assert df['month'].is_unique
assert df['month'].tolist() == list(pd.date_range('1949-01-01', '1960-12-01', freq='MS'))
assert (df['passengers'] > 0).all()
print('Jumlah data:', len(df))
print('Data kosong:', int(df.isna().sum().sum()))
display(df.head())

fig, ax = plt.subplots(figsize=(10, 3.5))
ax.plot(df['month'], df['passengers'], color='steelblue')
ax.set(title='Jumlah Penumpang Pesawat Bulanan', xlabel='Tahun', ylabel='Penumpang (ribu orang)')
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'data.png', dpi=160)
plt.close(fig)


LOOKBACK = 12
TRAIN_END = 96
VAL_END = 120
values = df['passengers'].to_numpy(dtype=np.float32)

train_min = float(values[:TRAIN_END].min())
train_max = float(values[:TRAIN_END].max())
scale = train_max - train_min
scaled = (values - train_min) / scale

target_index = np.arange(LOOKBACK, len(values))
X = np.array([scaled[t-LOOKBACK:t] for t in target_index], dtype=np.float32)[..., None]
y = scaled[target_index].reshape(-1, 1)

train_mask = target_index < TRAIN_END
val_mask = (target_index >= TRAIN_END) & (target_index < VAL_END)
test_mask = target_index >= VAL_END

X_train, y_train = torch.tensor(X[train_mask]), torch.tensor(y[train_mask])
X_val, y_val = torch.tensor(X[val_mask]), torch.tensor(y[val_mask])
X_test = torch.tensor(X[test_mask])

assert train_mask.sum() == 84 and val_mask.sum() == test_mask.sum() == 24
assert target_index[test_mask][0] == VAL_END
print('Bentuk input train:', tuple(X_train.shape))
print('Jumlah sampel validation:', len(X_val))
print('Jumlah sampel test:', len(X_test))
print('Min dan max train:', train_min, train_max)


class PassengerLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.output(sequence[:, -1, :])

model = PassengerLSTM()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
print(model)
print('Jumlah parameter:', sum(p.numel() for p in model.parameters()))


MAX_EPOCHS = 400
PATIENCE = 50
best_val = float('inf')
best_state = None
best_epoch = 0
wait = 0
history = []

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    train_loss = loss_fn(model(X_train), y_train)
    train_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        current_train_loss = loss_fn(model(X_train), y_train).item()
        val_loss = loss_fn(model(X_val), y_val).item()

    history.append({'epoch': epoch, 'train_loss': current_train_loss, 'val_loss': val_loss})
    if val_loss < best_val:
        best_val = val_loss
        best_state = deepcopy(model.state_dict())
        best_epoch = epoch
        wait = 0
    else:
        wait += 1

    if epoch == 1 or epoch % 50 == 0:
        print(f'Epoch {epoch:3d} | train: {current_train_loss:.5f} | validation: {val_loss:.5f}')
    if wait >= PATIENCE:
        print('Early stopping pada epoch', epoch)
        break

model.load_state_dict(best_state)
history_df = pd.DataFrame(history)
history_df.to_csv(RESULTS / 'training_history.csv', index=False)
print('Epoch terbaik:', best_epoch)

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(history_df['epoch'], history_df['train_loss'], label='Train')
ax.plot(history_df['epoch'], history_df['val_loss'], label='Validation')
ax.axvline(best_epoch, color='gray', linestyle='--', label='Epoch terbaik')
ax.set(title='Kurva Pelatihan', xlabel='Epoch', ylabel='MSE (skala normalisasi)')
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(RESULTS / 'training_loss.png', dpi=160)
plt.close(fig)


model.eval()
with torch.no_grad():
    prediction = model(X_test).numpy().ravel() * scale + train_min

test_index = target_index[test_mask]
actual = values[test_index]
seasonal_naive = values[test_index - 12]

def calculate_metrics(actual, predicted):
    error = actual.astype(float) - predicted.astype(float)
    return {
        'MAE': float(np.mean(np.abs(error))),
        'RMSE': float(np.sqrt(np.mean(error**2))),
        'MAPE (%)': float(np.mean(np.abs(error / actual)) * 100)
    }

metrics = pd.DataFrame([
    {'Model': 'LSTM', **calculate_metrics(actual, prediction)},
    {'Model': 'Seasonal naive', **calculate_metrics(actual, seasonal_naive)}
])
display(metrics.round(2))

predictions = pd.DataFrame({
    'month': df.loc[test_index, 'month'].to_numpy(),
    'actual': actual,
    'lstm': prediction,
    'seasonal_naive': seasonal_naive
})
metrics.to_csv(RESULTS / 'metrics.csv', index=False)
predictions.to_csv(RESULTS / 'predictions.csv', index=False)
display(predictions.head().round(2))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(predictions['month'], actual, marker='o', label='Aktual')
ax.plot(predictions['month'], prediction, marker='o', label='LSTM')
ax.plot(predictions['month'], seasonal_naive, linestyle='--', label='Seasonal naive')
ax.set(title='Prediksi pada Data Test (1959-1960)', xlabel='Bulan', ylabel='Penumpang (ribu orang)')
ax.legend()
ax.grid(alpha=0.25)
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(RESULTS / 'predictions.png', dpi=160)
plt.close(fig)


lstm_metrics = metrics.iloc[0]
baseline_metrics = metrics.iloc[1]
comparison = 'lebih rendah' if lstm_metrics['MAE'] < baseline_metrics['MAE'] else 'lebih tinggi atau sama'
print(f"MAE LSTM: {lstm_metrics['MAE']:.2f} ribu penumpang")
print(f"RMSE LSTM: {lstm_metrics['RMSE']:.2f} ribu penumpang")
print(f"MAPE LSTM: {lstm_metrics['MAPE (%)']:.2f}%")
print(f'MAE LSTM {comparison} dibanding baseline seasonal naive.')
print('Kesimpulan berlaku untuk evaluasi satu bulan ke depan pada data test 1959-1960.')

summary = {
    'seed': SEED,
    'lookback': LOOKBACK,
    'best_epoch': best_epoch,
    'epochs_run': len(history),
    'best_validation_loss': best_val,
    'train_min': train_min,
    'train_max': train_max,
    'evaluation': 'rolling one-step-ahead, observed past, fixed model',
    'versions': {
        'python': platform.python_version(), 'torch': torch.__version__,
        'numpy': np.__version__, 'pandas': pd.__version__
    },
    'metrics': metrics.to_dict(orient='records')
}
(RESULTS / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
torch.save({
    'state_dict': model.state_dict(), 'lookback': LOOKBACK,
    'train_min': train_min, 'train_max': train_max, 'hidden_size': 32
}, RESULTS / 'lstm_model.pt')
print('Grafik, metrik, prediksi, dan model tersimpan di folder results/.')
