from google.cloud import storage, bigquery
import pandas as pd
from datetime import datetime
import os

os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'chave_gcp.json'
# Configuração (assumindo credentials setadas)
storage_client = storage.Client()
bq_client = bigquery.Client()

BUCKET_NAME = 'bucket-crypto-fiap'  # Crie no GCP
DATASET_ID = 'dadoscryptofiap'  # Crie no BigQuery
TABLE_ID = 'crypto_table'

def upload_to_cloud_storage(df, file_name):
    # Upload para Data Lake (bruto em Parquet)
    os.makedirs(os.path.dirname(f'/tmp/{file_name}'), exist_ok=True)

    bucket = storage_client.bucket(BUCKET_NAME)
    blob = bucket.blob(file_name)
    df.to_parquet(f'/tmp/{file_name}')  # Temp local
    blob.upload_from_filename(f'/tmp/{file_name}')
    print(f'Upload para Cloud Storage: {file_name}')

def load_to_bigquery(df, table_id=TABLE_ID):
    job_config = bigquery.LoadJobConfig(
        source_format=bigquery.SourceFormat.PARQUET,
        autodetect=True,
        write_disposition=bigquery.WriteDisposition.WRITE_APPEND
    )

    df.to_parquet('/tmp/temp.parquet')
    uri = f'gs://{BUCKET_NAME}/temp.parquet'
    storage_client.bucket(BUCKET_NAME).blob('temp.parquet').upload_from_filename('/tmp/temp.parquet')
    table_ref = f'{bq_client.project}.{DATASET_ID}.{table_id}'
    job = bq_client.load_table_from_uri(uri, table_ref, job_config=job_config)
    job.result()
    print(f'Carregado {len(df)} linhas para BigQuery.')

# Exemplo: Integre com coleta
if __name__ == "__main__":
    df = pd.read_parquet(r'dados\historical_data.parquet')  # De collect_data.py
    file_name = f'historical/{datetime.now().strftime("%Y-%m-%d")}.parquet'
    upload_to_cloud_storage(df, file_name)
    #load_to_bigquery(df)