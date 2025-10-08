import pandas as pd
from datetime import datetime, timedelta
from polygon import RESTClient
import requests
import time
import os
from dotenv import load_dotenv
import backoff

load_dotenv()

# Polygon client (use sua chave)
polygon_client = RESTClient(api_key=os.getenv('POLYGON_API_KEY'))

TICKER = 'X:BTCUSD'  # Para Bitcoin vs USD

@backoff.on_exception(backoff.expo, requests.exceptions.RequestException, max_tries=3)
def fetch_aggs_with_retry(client, ticker, multiplier, timespan, from_date, to_date, limit=50000):
    """Função auxiliar com retry para chamadas à API"""
    return client.get_aggs(ticker=ticker, multiplier=multiplier, timespan=timespan, from_=from_date, to=to_date, limit=limit)

def get_coingecko_historical():
    url = 'https://api.coingecko.com/api/v3/coins/bitcoin/market_chart?vs_currency=usd&days=max'
    try:
        response = requests.get(url)
        response.raise_for_status()
        data = response.json()
        prices = pd.DataFrame(data['prices'], columns=['timestamp_ms', 'price_cg'])
        market_caps = pd.DataFrame(data['market_caps'], columns=['timestamp_ms', 'market_cap'])
        total_volumes = pd.DataFrame(data['total_volumes'], columns=['timestamp_ms', 'total_volume'])
        df = prices.merge(market_caps, on='timestamp_ms').merge(total_volumes, on='timestamp_ms')
        df['timestamp'] = pd.to_datetime(df['timestamp_ms'], unit='ms')
        df.drop('timestamp_ms', axis=1, inplace=True)
        return df
    except Exception as e:
        print(f'Erro no CoinGecko: {e}')
        return None

def get_historical_data(start='2010-01-01', end=None):
    if end is None:
        end = datetime.now().strftime('%Y-%m-%d')
    start_date = datetime.strptime(start, '%Y-%m-%d')
    end_date = datetime.strptime(end, '%Y-%m-%d')
    all_dfs = []
    current_start = start_date
    while current_start < end_date:
        current_end = min(current_start + timedelta(days=1095), end_date)
        print(f"Coletando dados de {current_start.strftime('%Y-%m-%d')} a {current_end.strftime('%Y-%m-%d')}...")
        try:
            aggs = polygon_client.get_aggs(TICKER, 1, 'day', current_start.strftime('%Y-%m-%d'), current_end.strftime('%Y-%m-%d'), limit=50000)
            df_period = pd.DataFrame([{
                'timestamp': pd.to_datetime(agg.timestamp, unit='ms'),
                'open': agg.open,
                'high': agg.high,
                'low': agg.low,
                'price': agg.close,
                'volume': agg.volume,
                'vwap': agg.vwap,
                'transactions': agg.transactions
            } for agg in aggs])
            all_dfs.append(df_period)
            current_start = current_end + timedelta(days=1)
            time.sleep(12)
        except Exception as e:
            print(f"Erro: {e}")
            current_start = current_end + timedelta(days=1)
            continue
    if all_dfs:
        df = pd.concat(all_dfs, ignore_index=True).drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
        return df
    return pd.DataFrame()

def get_real_time_data():
    # Use CoinGecko para dados em tempo real (gratuito, com muitos campos)
    cg_url = 'https://api.coingecko.com/api/v3/coins/bitcoin?localization=false&tickers=false&market_data=true&community_data=false&developer_data=false&sparkline=false'
    try:
        response = requests.get(cg_url)
        response.raise_for_status()
        data = response.json()['market_data']
        
        current_time = datetime.now()
        df = pd.DataFrame([{
            'timestamp': current_time,
            'price': data.get('current_price', {}).get('usd'),
            'market_cap': data.get('market_cap', {}).get('usd'),
            'fully_diluted_valuation': data.get('fully_diluted_valuation', {}).get('usd'),
            'total_volume_24h': data.get('total_volume', {}).get('usd'),
            'high_24h': data.get('high_24h', {}).get('usd'),
            'low_24h': data.get('low_24h', {}).get('usd'),
            'price_change_24h': data.get('price_change_24h'),
            'price_change_percentage_24h': data.get('price_change_percentage_24h'),
            'market_cap_change_24h': data.get('market_cap_change_24h'),
            'market_cap_change_percentage_24h': data.get('market_cap_change_percentage_24h'),
            'circulating_supply': data.get('circulating_supply'),
            'total_supply': data.get('total_supply'),
            'max_supply': data.get('max_supply'),
            'ath': data.get('ath', {}).get('usd'),
            'ath_change_percentage': data.get('ath_change_percentage', {}).get('usd'),
            'ath_date': data.get('ath_date', {}).get('usd'),
            'atl': data.get('atl', {}).get('usd'),
            'atl_change_percentage': data.get('atl_change_percentage', {}).get('usd'),
            'atl_date': data.get('atl_date', {}).get('usd'),
            'last_updated': data.get('last_updated')
        }])
        return df
    except Exception as e:
        print(f'Erro no CoinGecko real-time: {e}')
        return None

# Exemplo de uso
if __name__ == "__main__":
    historical_df = get_historical_data(start='2023-01-01')
    print(f"Número de registros coletados: {len(historical_df)}")
    historical_df.to_parquet(r'dados\historical_data.parquet', index=False)
    print("Últimas linhas do DataFrame:")
    print(historical_df.tail())
    
    real_time_df = get_real_time_data()
    if real_time_df is not None:
        real_time_df.to_parquet(r'dados\real_time_data.parquet', index=False)
        print("Dados em tempo real:")
        print(real_time_df)
    else:
        print("Falha ao coletar dados em tempo real.")