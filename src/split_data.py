from sklearn.model_selection import train_test_split

def split_data(df):
    X = df[
        ['clicks', 'impressions', 'cost',
         'leads', 'conversion_rate',
         'location', 'device']
    ]
    y = df['conversions']

    return train_test_split(
        X, y, test_size=0.2, random_state=42
    )
