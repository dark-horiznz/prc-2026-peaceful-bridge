import os
import sys
from minio import Minio

def main():
    access_key = os.environ.get('S3_ACCESS_KEY')
    secret_key = os.environ.get('S3_SECRET_KEY')
    
    if not access_key or not secret_key:
        print("Error: S3_ACCESS_KEY or S3_SECRET_KEY missing.")
        sys.exit(1)
        
    client = Minio(
        "s3.opensky-network.org",
        access_key=access_key,
        secret_key=secret_key,
        secure=True
    )
    
    bucket_name = "prc-2026-peaceful-bridge"
    file_path = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/v1/submitting.parquet'
    object_name = 'submitting.parquet'
    
    print(f"Uploading {file_path} to {bucket_name}/{object_name}...")
    try:
        client.fput_object(bucket_name, object_name, file_path)
        print("Upload successful!")
    except Exception as e:
        print(f"Upload failed: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
