import pandas as pd


def engineer_features(df_clean):
    """
    Create new features and encode categorical variables.
    """

    df_ml = df_clean.copy()

    df_ml["family_size"] = df_ml["sibsp"] + df_ml["parch"] + 1

    df_ml["age_group"] = pd.cut(
        df_ml["age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
    )

    df_ml["fare_group"] = pd.qcut(
        df_ml["fare"],
        q=4,
        labels=["Low", "Medium", "High", "Very High"]
    )

    df_ml["is_alone"] = (df_ml["family_size"] == 1).astype(int)

    if "alone" in df_ml.columns:
        df_ml = df_ml.drop(columns=["alone"])

    categorical_columns = ["sex", "embarked", "age_group", "fare_group"]

    df_ml = pd.get_dummies(
        df_ml,
        columns=categorical_columns,
        drop_first=True
    )

    bool_columns = df_ml.select_dtypes(include=["bool"]).columns
    df_ml[bool_columns] = df_ml[bool_columns].astype(int)

    return df_ml