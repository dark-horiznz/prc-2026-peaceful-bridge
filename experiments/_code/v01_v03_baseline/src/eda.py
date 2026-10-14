import pandas as pd
import sys

def main():
    train_path = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-01-01_2025-02-01.parquet'
    ranking_path = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/ranking.parquet'
    submitting_path = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/submitting.parquet'
    
    print("--- Training Data Info ---")
    df_train = pd.read_parquet(train_path)
    print(df_train.info())
    print("\n--- Training Data Head ---")
    print(df_train.head())
    
    print("\n--- Ranking Data Info ---")
    df_rank = pd.read_parquet(ranking_path)
    print(df_rank.info())
    print("\n--- Ranking Data Head ---")
    print(df_rank.head())

    print("\n--- Submitting Data Info ---")
    df_submit = pd.read_parquet(submitting_path)
    print(df_submit.info())
    print("\n--- Submitting Data Head ---")
    print(df_submit.head())

if __name__ == '__main__':
    main()
