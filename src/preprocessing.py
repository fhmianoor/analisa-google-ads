import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(path):
    df = pd.read_csv(path)


    df.columns = (
        df.columns
        .str.lower()
        .str.replace(" ", "_")
    )


    df['cost'] = (
        df['cost']
        .astype(str)
        .replace(r'[\$,]', '', regex=True)
    )


    df['conversion_rate'] = (
        df['conversion_rate']
        .astype(str)
        .replace('%', '', regex=True)
    )

    numeric_cols = [
        'clicks', 'impressions', 'cost',
        'leads', 'conversions', 'conversion_rate'
    ]


    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')


    df[numeric_cols] = df[numeric_cols].replace(
        [np.inf, -np.inf], np.nan
    )


    df[numeric_cols] = df[numeric_cols].fillna(
        df[numeric_cols].median()
    )


    encoder = LabelEncoder()
    df['location'] = encoder.fit_transform(df['location'].astype(str))
    df['device'] = encoder.fit_transform(df['device'].astype(str))

    assert not df[numeric_cols + ['location', 'device']].isna().any().any(), \
        "Masih ada NaN setelah preprocessing!"

    return df
