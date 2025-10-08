import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib  # ✅ Novo import

class TimeSeriesDataset(Dataset):
    def __init__(self, data_features, data_target, seq_length):
        self.data_features = data_features
        self.data_target = data_target
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data_features) - self.seq_length

    def __getitem__(self, idx):
        return (self.data_features[idx:idx+self.seq_length], self.data_target[idx+self.seq_length])

class LSTMModel(nn.Module):
    def __init__(self, input_size=16, hidden_size=200, num_layers=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        return self.fc(h_n[-1])

def prepare_data(df, seq_length=60, batch_size=64):
    feature_cols = ['open', 'high', 'low', 'price', 'volume', 'vwap', 'transactions',
                    'price_lag1', 'price_lag3', 'volume_lag1', 'price_ma7',
                    'price_pct_change', 'rsi', 'price_ma20', 'bollinger_upper', 'bollinger_lower']
    target_col = 'price'
    
    df = df.copy()
    df['price_lag1'] = df['price'].shift(1)
    df['price_lag3'] = df['price'].shift(3)
    df['volume_lag1'] = df['volume'].shift(1)
    df['price_ma7'] = df['price'].rolling(window=7).mean()
    df['price_pct_change'] = df['price'].pct_change()
    delta = df['price'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    df['price_ma20'] = df['price'].rolling(window=20).mean()
    df['price_std20'] = df['price'].rolling(window=20).std()
    df['bollinger_upper'] = df['price_ma20'] + 2 * df['price_std20']
    df['bollinger_lower'] = df['price_ma20'] - 2 * df['price_std20']
    
    required_cols = list(set(feature_cols + [target_col]))
    df[required_cols] = df[required_cols].fillna(0)
    df[feature_cols] = np.log1p(df[feature_cols].clip(lower=0))
    df[target_col] = np.log1p(df[target_col].clip(lower=0))
    
    scaler_features = MinMaxScaler()
    data_features = scaler_features.fit_transform(df[feature_cols])
    scaler_target = MinMaxScaler()
    data_target = scaler_target.fit_transform(df[[target_col]])
    
    dataset = TimeSeriesDataset(data_features, data_target, seq_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    return loader, scaler_features, scaler_target, dataset

def predict_sequence(model, scaler_target, data_features, seq_length):
    model.eval()
    predictions = []
    with torch.no_grad():
        for i in range(len(data_features) - seq_length):
            seq = data_features[i:i+seq_length]
            input_tensor = torch.tensor(seq).unsqueeze(0).float()
            pred = model(input_tensor)
            predictions.append(pred.item())
    return scaler_target.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

def train_model(train_df, val_df=None, seq_length=60, epochs=50, batch_size=64):
    train_loader, scaler_features, scaler_target, _ = prepare_data(train_df, seq_length, batch_size)
    model = LSTMModel(input_size=len(['open', 'high', 'low', 'price', 'volume', 'vwap', 'transactions',
                                     'price_lag1', 'price_lag3', 'volume_lag1', 'price_ma7',
                                     'price_pct_change', 'rsi', 'price_ma20', 'bollinger_upper', 'bollinger_lower']))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    patience = 10
    best_val_loss = float('inf')
    counter = 0
    
    for epoch in range(epochs):
        model.train()
        for seq, labels in train_loader:
            optimizer.zero_grad()
            output = model(seq.float())
            loss = criterion(output, labels.float())
            loss.backward()
            optimizer.step()
        
        if val_df is not None and len(val_df) > seq_length:
            model.eval()
            val_loader, _, _, _ = prepare_data(val_df, seq_length, batch_size=1)
            val_loss = 0
            with torch.no_grad():
                for seq, labels in val_loader:
                    output = model(seq.float())
                    val_loss += criterion(output, labels.float()).item()
            val_loss /= len(val_loader)
            scheduler.step(val_loss)
            print(f'Epoch {epoch}: Train Loss {loss.item()}, Val Loss {val_loss}')
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                counter = 0
                torch.save(model.state_dict(), 'lstm_model_best.pth')
            else:
                counter += 1
                if counter >= patience:
                    print("Early stopping")
                    break
        else:
            print(f'Epoch {epoch}: Train Loss {loss.item()}')
    
    torch.save(model.state_dict(), 'lstm_model.pth')

    # ✅ Corrigido: salvar com joblib
    joblib.dump(scaler_features, 'scaler_features.pkl')
    joblib.dump(scaler_target, 'scaler_target.pkl')

    return model, scaler_features, scaler_target

def evaluate_model(model, scaler_features, scaler_target, test_df, seq_length=60):
    if len(test_df) <= seq_length:
        print(f'Avaliação ignorada: conjunto de teste com {len(test_df)} registros é menor que seq_length={seq_length}')
        return {
            'mse': float('nan'), 'rmse': float('nan'), 'mae': float('nan'),
            'mape': float('nan'), 'directional_accuracy': float('nan')
        }
    
    _, _, _, test_dataset = prepare_data(test_df, seq_length, batch_size=1)
    test_features = test_dataset.data_features
    test_target = test_dataset.data_target
    
    actuals_scaled = test_target[seq_length:]
    actuals = scaler_target.inverse_transform(actuals_scaled.reshape(-1, 1)).flatten()
    actuals = np.expm1(actuals)
    predictions = predict_sequence(model, scaler_target, test_features, seq_length)
    predictions = np.expm1(predictions)
    
    mse = mean_squared_error(actuals, predictions)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actuals, predictions)
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100 if np.all(actuals != 0) else float('nan')
    r2 = r2_score(actuals, predictions)
    directional_accuracy = np.mean(np.sign(np.diff(actuals)) == np.sign(np.diff(predictions))) * 100
    
    print("\nMétricas de Sucesso no Conjunto de Teste (USD):")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"MAPE: {mape}%")
    print(f"Acurácia Direcional: {directional_accuracy}%")
    
    return {
        'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape,
        'directional_accuracy': directional_accuracy
    }

def predict(model_path='lstm_model.pth', scaler_features_path='scaler_features.pkl', scaler_target_path='scaler_target.pkl', recent_data=None):
    model = LSTMModel()
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # ✅ Corrigido: carregar com joblib
    scaler_features = joblib.load(scaler_features_path)
    scaler_target = joblib.load(scaler_target_path)
    
    input_data = scaler_features.transform(recent_data)
    input_tensor = torch.tensor(input_data).unsqueeze(0).float()
    with torch.no_grad():
        pred_scaled = model(input_tensor)
    return np.expm1(scaler_target.inverse_transform([[pred_scaled.item()]])[0][0])

if __name__ == "__main__":
    df = pd.read_parquet(r'dados\historical_data.parquet').sort_values('timestamp')
    split_train = int(len(df) * 0.8)
    split_val = int(len(df) * 0.9)
    train_df = df.iloc[:split_train]
    val_df = df.iloc[split_train:split_val]
    test_df = df.iloc[split_val:]
    
    print(f"Tamanho do Treino: {len(train_df)}, Validação: {len(val_df)}, Teste: {len(test_df)}")
    model, scaler_features, scaler_target = train_model(train_df, val_df)
    evaluate_model(model, scaler_features, scaler_target, test_df)
