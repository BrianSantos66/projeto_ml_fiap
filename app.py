from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, List
import pandas as pd
import numpy as np
import torch
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import joblib  # ✅ Import necessário
from sklearn.preprocessing import MinMaxScaler

# Importar suas funções existentes
from train_model import LSTMModel, predict, evaluate_model
from colect_data import get_real_time_data, get_historical_data

app = FastAPI(
    title="Crypto Prediction API",
    description="API para previsão de preços de criptomoedas usando LSTM",
    version="1.0.0"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos Pydantic
class PredictionResponse(BaseModel):
    timestamp: str
    predicted_price: float
    current_price: float
    change_percentage: float

class ModelMetrics(BaseModel):
    mse: float
    rmse: float
    mae: float
    mape: float
    directional_accuracy: float
    last_updated: str

# Variáveis globais
model_cache = None
scaler_features_cache = None
scaler_target_cache = None
metrics_cache = None
last_model_load = None


# =========================
# 🔹 Função de carregamento
# =========================
def load_model():
    """Carrega o modelo e scalers"""
    global model_cache, scaler_features_cache, scaler_target_cache, last_model_load
    
    try:
        if not os.path.exists('lstm_model.pth'):
            raise FileNotFoundError("Modelo não encontrado. Execute train_model.py primeiro.")
        
        model_cache = LSTMModel()
        model_cache.load_state_dict(torch.load('lstm_model.pth'))
        model_cache.eval()
        
        # ✅ Corrigido: carregar com joblib
        scaler_features_cache = joblib.load('scaler_features.pkl')
        scaler_target_cache = joblib.load('scaler_target.pkl')
        
        last_model_load = datetime.now()
        return True
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        return False


def load_metrics():
    """Carrega métricas salvas ou calcula novas"""
    global metrics_cache
    
    metrics_file = 'model_metrics.json'
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics_cache = json.load(f)
    else:
        try:
            df = pd.read_parquet('dados/historical_data.parquet').sort_values('timestamp')
            split_val = int(len(df) * 0.9)
            test_df = df.iloc[split_val:]
            
            if model_cache is None or scaler_features_cache is None or scaler_target_cache is None:
                if not load_model():
                    raise Exception("Falha ao carregar modelo para métricas")
            
            metrics = evaluate_model(model_cache, scaler_features_cache, scaler_target_cache, test_df)
            metrics['last_updated'] = datetime.now().isoformat()
            
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f)
            
            metrics_cache = metrics
        except Exception as e:
            print(f"Erro ao calcular métricas: {e}")
            metrics_cache = None


@app.on_event("startup")
async def startup_event():
    print("Iniciando API...")
    load_model()
    load_metrics()
    print("API pronta!")


# =========================
# 🔹 Endpoints da API
# =========================

@app.get("/health")
async def health_check():
    return {"status": "API is running"}


@app.get("/api/v1/predict")
async def predict_prices():
    """Faz previsões para os próximos 4 dias"""
    try:
        if model_cache is None or scaler_features_cache is None or scaler_target_cache is None:
            if not load_model():
                raise HTTPException(status_code=503, detail="Modelo não disponível")
        
        df = pd.read_parquet('dados/historical_data.parquet').sort_values('timestamp')
        if len(df) < 60:
            raise HTTPException(status_code=400, detail="Dados insuficientes para previsão")
        
        # Calcular indicadores técnicos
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
        
        feature_cols = [
            'open', 'high', 'low', 'price', 'volume', 'vwap', 'transactions',
            'price_lag1', 'price_lag3', 'volume_lag1', 'price_ma7',
            'price_pct_change', 'rsi', 'price_ma20',
            'bollinger_upper', 'bollinger_lower'
        ]
        
        df[feature_cols] = df[feature_cols].fillna(0)
        df[feature_cols] = np.log1p(df[feature_cols].clip(lower=0))
        
        recent_data = df[feature_cols].iloc[-60:]
        input_data = scaler_features_cache.transform(recent_data)  # ✅ Corrigido (joblib scaler)
        input_tensor = torch.tensor(input_data).unsqueeze(0).float()
        
        predictions = []
        current_data = input_data.copy()
        current_date = df['timestamp'].iloc[-1]
        
        with torch.no_grad():
            for _ in range(4):
                pred_scaled = model_cache(input_tensor)
                pred_price = scaler_target_cache.inverse_transform([[pred_scaled.item()]])[0][0]
                pred_price = np.expm1(pred_price)
                
                current_date += timedelta(days=1)
                predictions.append({"data": current_date.strftime('%Y-%m-%d'), "preco": float(pred_price)})
                
                new_row = current_data[-1].copy()
                new_row[3] = pred_scaled.item()
                current_data = np.vstack([current_data[1:], new_row])
                input_tensor = torch.tensor(current_data).unsqueeze(0).float()
        
        return {"previsoes": predictions}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na previsão: {str(e)}")


@app.get("/api/v1/model/info")
async def get_model_info():
    """Retorna informações sobre o modelo"""
    if model_cache is None:
        if not load_model():
            raise HTTPException(status_code=503, detail="Modelo não disponível")
    
    return {
        "model_type": "LSTM",
        "architecture": {
            "input_size": 16,
            "hidden_size": 200,
            "num_layers": 3,
            "dropout": 0.2
        },
        "sequence_length": 60,
        "last_loaded": last_model_load.isoformat() if last_model_load else None,
        "model_file": "lstm_model.pth"
    }


@app.post("/api/v1/model/reload")
async def reload_model():
    """Recarrega o modelo e métricas"""
    try:
        success = load_model()
        load_metrics()
        return {
            "success": success,
            "message": "Modelo recarregado com sucesso" if success else "Falha ao recarregar modelo",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao recarregar: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
