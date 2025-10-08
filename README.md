# Projeto API de Previsão de Criptomoedas

## Visão Geral
O projeto **Crypto Prediction API** é uma aplicação completa para coletar, armazenar, analisar e prever preços de criptomoedas, com foco em Bitcoin (BTC) em relação ao USD. A aplicação integra coleta de dados de APIs externas, armazenamento no Google Cloud Platform (GCP), treinamento de um modelo de machine learning (ML) para previsão de preços e visualização de dados por meio de uma interface web construída com Streamlit. O objetivo é fornecer uma solução robusta para análise e previsão de dados de criptomoedas em tempo real e históricos.

## Estrutura do Projeto
O projeto é composto por quatro scripts principais em Python, cada um com uma função específica na pipeline de dados:

1. **colect_data.py**: Responsável por coletar dados históricos e em tempo real do Bitcoin utilizando as APIs Polygon.io e CoinGecko. Os dados históricos são salvos em formato Parquet para eficiência no armazenamento e processamento.
2. **store_data.py**: Gerencia o armazenamento dos dados brutos no Google Cloud Storage (GCS) e os carrega no BigQuery para análise estruturada.
3. **train_model.py**: Treina um modelo de rede neural LSTM (Long Short-Term Memory) para prever preços futuros do Bitcoin com base em dados históricos e indicadores técnicos.
4. **app.py**: Implementa uma API REST com FastAPI que fornece endpoints para previsão de preços, informações do modelo e recarga de modelos.
5. **app_streamlit.py**: Fornece uma interface web interativa com Streamlit para visualização de dados históricos, indicadores técnicos (como RSI e Bandas de Bollinger) e previsões de preços.

## Funcionalidades
- **Coleta de Dados**: Obtém dados históricos (a partir de 2023) e em tempo real do Bitcoin via APIs públicas.
- **Armazenamento**: Salva dados brutos no GCS e carrega dados estruturados no BigQuery.
- **Previsão**: Utiliza um modelo LSTM treinado para prever preços do Bitcoin para os próximos 4 dias.
- **Visualização**: Exibe gráficos interativos (preço, candlestick, volume, RSI, Bandas de Bollinger) e previsões em uma interface Streamlit.
- **API**: Oferece endpoints para verificar o status do modelo, obter previsões e recarregar o modelo.

## Pré-requisitos
- Conta no Google Cloud Platform com acesso ao GCS e BigQuery configurados.
- Chave de API do Polygon.io para coleta de dados históricos.
- Chave de API do CoinGecko (opcional, para dados em tempo real).
- Python 3.8+ instalado.
- Dependências listadas no arquivo `requirements.txt`.

## Instalação
1. Clone o repositório:
   ```bash
   git clone <URL_DO_REPOSITORIO>
   cd <NOME_DO_REPOSITORIO>
   ```
2. Crie e ative um ambiente virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   venv\Scripts\activate  # Windows
   ```
3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
4. Configure as variáveis de ambiente:
   - Crie um arquivo `.env` com a chave da API do Polygon.io:
     ```plaintext
     POLYGON_API_KEY=sua_chave_aqui
     ```
   - Configure as credenciais do GCP no arquivo `chave_gcp.json`.
5. Execute os scripts na seguinte ordem:
   - `colect_data.py` para coletar dados.
   - `store_data.py` para armazenar no GCS e BigQuery.
   - `train_model.py` para treinar o modelo LSTM.
   - `app.py` para iniciar a API FastAPI.
   - `app_streamlit.py` para lançar a interface web.

## Uso
1. **Coletar Dados**:
   ```bash
   python colect_data.py
   ```
   Isso gera arquivos Parquet em `dados/historical_data.parquet` e `dados/real_time_data.parquet`.

2. **Armazenar Dados**:
   ```bash
   python store_data.py
   ```
   Os dados são enviados ao GCS e BigQuery.

3. **Treinar o Modelo**:
   ```bash
   python train_model.py
   ```
   Gera os arquivos `lstm_model.pth`, `scaler_features.pkl` e `scaler_target.pkl`.

4. **Iniciar a API**:
   ```bash
   python app.py
   ```
   A API estará disponível em `http://localhost:8000`. Endpoints:
   - `/health`: Verifica o status da API.
   - `/api/v1/predict`: Retorna previsões para os próximos 4 dias.
   - `/api/v1/model/info`: Exibe informações do modelo.
   - `/api/v1/model/reload`: Recarrega o modelo e métricas.

5. **Iniciar a Interface Streamlit**:
   ```bash
   streamlit run app_streamlit.py
   ```
   Acesse a interface em `http://localhost:8501` para visualizar gráficos e previsões.

## Estrutura de Diretórios
```
├── dados/
│   ├── historical_data.parquet
│   ├── real_time_data.parquet
├── chave_gcp.json
├── .env
├── colect_data.py
├── store_data.py
├── train_model.py
├── app.py
├── app_streamlit.py
├── lstm_model.pth
├── scaler_features.pkl
├── scaler_target.pkl
├── model_metrics.json
├── requirements.txt
├── README.md
```

## Tecnologias Utilizadas
- **Python**: Linguagem principal.
- **FastAPI**: Para a API REST.
- **Streamlit**: Para a interface web.
- **PyTorch**: Para o modelo LSTM.
- **Google Cloud Storage e BigQuery**: Para armazenamento de dados.
- **Polygon.io e CoinGecko**: Fontes de dados de criptomoedas.
- **Pandas e NumPy**: Para manipulação de dados.
- **Plotly**: Para visualização interativa.
- **Scikit-learn**: Para pré-processamento de dados.

## Limitações
- A API Polygon.io possui limites de chamadas; configure o `time.sleep` em `colect_data.py` para evitar bloqueios.
- O modelo LSTM requer dados históricos suficientes (mínimo de 60 dias) para previsões precisas.
- A integração com o BigQuery depende de credenciais válidas do GCP.

