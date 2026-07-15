import pandas as pd


def clean_data(df):
    """
    Clean the Titanic dataset by removing unnecessary columns
    and handling missing values.
    """

    df_clean = df.copy()

    columns_to_drop = [
        "alive",
        "class",
        "who",
        "adult_male",
        "deck",
        "embark_town"
    ]

    df_clean = df_clean.drop(columns=columns_to_drop)

    median_age = df_clean["age"].median()
    df_clean["age"] = df_clean["age"].fillna(median_age)

    most_common_embarked = df_clean["embarked"].mode()[0]
    df_clean["embarked"] = df_clean["embarked"].fillna(most_common_embarked)

    return df_clean