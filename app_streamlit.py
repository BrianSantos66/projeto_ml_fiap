import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import requests
from colect_data import get_historical_data, get_real_time_data
from sklearn.preprocessing import MinMaxScaler

# Configuração da página
st.set_page_config(page_title="Análise de Preços do Bitcoin", layout="wide")
st.title("Análise de Preços do Bitcoin")

# Base URL da API
API_BASE_URL = "http://localhost:8000/api/v1"

# Função para calcular indicadores técnicos (reutilizando lógica de train_model.py)
def calculate_technical_indicators(df):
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
    df['ema12'] = df['price'].ewm(span=12, adjust=False).mean()
    df['ema26'] = df['price'].ewm(span=26, adjust=False).mean()
    df['macd'] = df['ema12'] - df['ema26']
    df['signal_line'] = df['macd'].ewm(span=9, adjust=False).mean()
    return df

# Carregar dados históricos
@st.cache_data
def load_historical_data(start_date):
    df = get_historical_data(start=start_date)
    if df.empty:
        st.error("Falha ao carregar dados históricos.")
        return pd.DataFrame()
    df = calculate_technical_indicators(df)
    return df

# Carregar dados em tempo real
def load_real_time_data():
    df = get_real_time_data()
    if df.empty:
        st.warning("Falha ao carregar dados em tempo real.")
        return pd.DataFrame()
    return df

# Obter previsões do endpoint /api/v1/predict
def get_predictions():
    try:
        response = requests.get(f"{API_BASE_URL}/predict")
        response.raise_for_status()
        predictions = response.json()["previsoes"]
        df = pd.DataFrame(predictions).rename(columns={"data": "timestamp", "preco": "price"})
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception as e:
        st.error(f"Erro ao obter previsões: {str(e)}")
        return pd.DataFrame()

# Verificar status do modelo
def check_model_status():
    try:
        response = requests.get(f"{API_BASE_URL}/model/info")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.warning(f"Erro ao verificar status do modelo: {str(e)}")
        return None

# Sidebar para filtros
st.sidebar.header("Filtros")
default_start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
start_date = st.sidebar.text_input("Data de Início (YYYY-MM-DD)", default_start)
try:
    start_date = datetime.strptime(start_date, '%Y-%m-%d').strftime('%Y-%m-%d')
except ValueError:
    st.sidebar.error("Formato de data inválido. Use YYYY-MM-DD.")
    start_date = default_start

# Carregar dados
historical_df = load_historical_data(start_date)
real_time_df = load_real_time_data()
predictions_df = get_predictions()

# Gráfico de variação de preço histórico
if not historical_df.empty:
    st.header("Variação de Preço Histórico")
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['price'],
        mode='lines',
        name='Preço (USD)',
        line=dict(color='blue')
    ))
    fig_price.update_layout(
        title="Preço do Bitcoin ao Longo do Tempo",
        xaxis_title="Data",
        yaxis_title="Preço (USD)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # Gráfico de Candlestick
    st.header("Gráfico de Candlestick")
    fig_candlestick = go.Figure(data=[go.Candlestick(
        x=historical_df['timestamp'],
        open=historical_df['open'],
        high=historical_df['high'],
        low=historical_df['low'],
        close=historical_df['price'],
        name='Candlestick'
    )])
    fig_candlestick.update_layout(
        title="Gráfico de Candlestick do Bitcoin",
        xaxis_title="Data",
        yaxis_title="Preço (USD)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_candlestick, use_container_width=True)

    # Gráfico de Volume
    st.header("Volume de Negociações")
    fig_volume = go.Figure()
    fig_volume.add_trace(go.Bar(
        x=historical_df['timestamp'],
        y=historical_df['volume'],
        name='Volume',
        marker_color='green'
    ))
    fig_volume.update_layout(
        title="Volume de Negociações do Bitcoin",
        xaxis_title="Data",
        yaxis_title="Volume",
        template="plotly_dark"
    )
    st.plotly_chart(fig_volume, use_container_width=True)

    # Gráfico de RSI
    st.header("Índice de Força Relativa (RSI)")
    fig_rsi = go.Figure()
    fig_rsi.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['rsi'],
        mode='lines',
        name='RSI',
        line=dict(color='orange')
    ))
    fig_rsi.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Sobrecomprado")
    fig_rsi.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Sobrevendido")
    fig_rsi.update_layout(
        title="RSI do Bitcoin",
        xaxis_title="Data",
        yaxis_title="RSI",
        template="plotly_dark"
    )
    st.plotly_chart(fig_rsi, use_container_width=True)

    # Gráfico de Bollinger Bands
    st.header("Bandas de Bollinger")
    fig_bollinger = go.Figure()
    fig_bollinger.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['price'],
        mode='lines',
        name='Preço (USD)',
        line=dict(color='blue')
    ))
    fig_bollinger.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['bollinger_upper'],
        mode='lines',
        name='Banda Superior',
        line=dict(color='red', dash='dash')
    ))
    fig_bollinger.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['bollinger_lower'],
        mode='lines',
        name='Banda Inferior',
        line=dict(color='green', dash='dash')
    ))
    fig_bollinger.add_trace(go.Scatter(
        x=historical_df['timestamp'],
        y=historical_df['price_ma20'],
        mode='lines',
        name='Média Móvel (20 dias)',
        line=dict(color='purple')
    ))
    fig_bollinger.update_layout(
        title="Bandas de Bollinger do Bitcoin",
        xaxis_title="Data",
        yaxis_title="Preço (USD)",
        template="plotly_dark"
    )
    st.plotly_chart(fig_bollinger, use_container_width=True)

# Exibir previsões
if not predictions_df.empty:
    st.header("Previsões de Preço (Próximos 4 Dias)")
    st.dataframe(predictions_df.rename(columns={"timestamp": "Data", "price": "Preço Previsto (USD)"}))

# Exibir métricas do modelo
st.header("Métricas do Modelo")
model_status = check_model_status()
if model_status:
    st.write("Status do Modelo:")
    st.json(model_status)
else:
    st.warning("Não foi possível verificar o status do modelo. Verifique se a API está rodando.")