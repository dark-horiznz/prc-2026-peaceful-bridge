import os
from minio import Minio

client = Minio('s3.opensky-network.org', 
               access_key=os.environ['S3_ACCESS_KEY'], 
               secret_key=os.environ['S3_SECRET_KEY'], 
               secure=True)
bucket = 'prc-2026-peaceful-bridge'
file_path = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/v1/submitting.parquet'
test_keys = ['submitting.parquet', 'submissions/submitting.parquet', 'submission/submitting.parquet', 'upload/submitting.parquet', 'out/submitting.parquet', 'output/submitting.parquet']

for k in test_keys:
    try:
        client.fput_object(bucket, k, file_path)
        print(f'Success: {k}')
        break
    except Exception as e:
        print(f'Failed {k}: {e}')
