"""Submit V4 predictions to the PRC 2026 competition."""
import boto3
import os

S3_ACCESS_KEY = os.environ.get('S3_ACCESS_KEY')
S3_SECRET_KEY = os.environ.get('S3_SECRET_KEY')

if not S3_ACCESS_KEY or not S3_SECRET_KEY:
    print("ERROR: Set S3_ACCESS_KEY and S3_SECRET_KEY environment variables")
    exit(1)

s3 = boto3.client(
    's3',
    endpoint_url='https://s3.opensky-network.org',
    aws_access_key_id=S3_ACCESS_KEY,
    aws_secret_access_key=S3_SECRET_KEY,
    config=boto3.session.Config(signature_version='s3v4'),
)

local_path = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v4/peaceful-bridge_v4.parquet'
bucket = 'prc-2026-peaceful-bridge'
key = 'submitting.parquet'

print(f"Uploading {local_path} to s3://{bucket}/{key}...")
s3.upload_file(local_path, bucket, key)
print("Upload complete!")
