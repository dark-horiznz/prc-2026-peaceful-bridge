import os
import boto3
from botocore.client import Config

def main():
    s3 = boto3.client(
        's3',
        endpoint_url='https://s3.opensky-network.org',
        aws_access_key_id=os.environ['S3_ACCESS_KEY'],
        aws_secret_access_key=os.environ['S3_SECRET_KEY'],
        config=Config(signature_version='s3v4')
    )
    
    print("Buckets:")
    try:
        response = s3.list_buckets()
        for b in response.get('Buckets', []):
            print(b['Name'])
    except Exception as e:
        print(f"Error connecting to s3.opensky-network.org: {e}")
        
    # Also try the console domain if the first one fails
    s3_console = boto3.client(
        's3',
        endpoint_url='https://s3-console.opensky-network.org',
        aws_access_key_id=os.environ['S3_ACCESS_KEY'],
        aws_secret_access_key=os.environ['S3_SECRET_KEY'],
        config=Config(signature_version='s3v4')
    )
    print("\nBuckets (Console URL):")
    try:
        response = s3_console.list_buckets()
        for b in response.get('Buckets', []):
            print(b['Name'])
    except Exception as e:
        print(f"Error connecting to s3-console.opensky-network.org: {e}")

if __name__ == '__main__':
    main()
