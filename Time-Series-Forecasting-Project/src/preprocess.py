import pandas as pd

def clean_data(df):
    df = df.copy()
    df = df.sort_index()
    df = df.fillna(method='ffill')
    return df

def feature_engineering(df):
    df = df.copy()
    df['Return'] = df['Close'].pct_change()
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df = df.dropna()
    return df
