import boto3
from botocore.client import Config
import os
import sys

def main():
    access_key = os.environ.get('S3_ACCESS_KEY')
    secret_key = os.environ.get('S3_SECRET_KEY')
    
    if not access_key or not secret_key:
        print("Error: S3_ACCESS_KEY or S3_SECRET_KEY environment variables are missing.")
        sys.exit(1)
        
    s3 = boto3.client(
        's3',
        endpoint_url='https://s3.opensky-network.org',
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version='s3v4')
    )
    
    bucket_name = 'prc-2026-peaceful-bridge'
    file_path = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v2/peaceful-bridge_v2.parquet'
    object_name = 'submitting.parquet'
    
    print(f"Uploading {file_path} to s3://{bucket_name}/{object_name}...")
    try:
        s3.upload_file(file_path, bucket_name, object_name)
        print("Upload successful!")
    except Exception as e:
        print(f"Upload failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
