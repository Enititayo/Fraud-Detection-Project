def streamline_features(dir):
    #Import Pandas Library
    import pandas as pd

    #Load Dataset
    df = pd.read_csv(dir)

    #Feature Engineering
    df = pd.get_dummies(df, columns=["source", "browser"])
    df["transfer_time_interval"] = (pd.to_datetime(df["purchase_time"]) - pd.to_datetime(df["signup_time"])).dt.total_seconds() / 3600
    df["sex"] = df["sex"].map({"M": 1, "F": 0})
    df["is_young"] = (df["age"] < df["age"].quantile(0.9)).astype(int)
    df["is_great_risk"] = (df["transfer_time_interval"] < (1/360)).astype(int)

    #Aggregation Features
    df["accounts_per_devices"] = df.groupby("device_id")["device_id"].transform("count")
    df["accounts_per_location"] = df.groupby("ip_address")["ip_address"].transform("count")
    df["multiple_accounts_per_device_and_location"] = ((df["accounts_per_devices"] > 1) & (df["accounts_per_location"] > 1)).astype(int)

    #Data Separation
    X = df.drop(columns=["user_id", "signup_time", "purchase_time", "device_id", "ip_address", "is_fraud"])
    Y = df["is_fraud"]

    #Return Output
    return X, Y