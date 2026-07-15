import pandas as pd

from Aksa_SDS_Tasks.MachineLearningTask02.src.data_cleaning import clean_data
from Aksa_SDS_Tasks.MachineLearningTask02.src.feature_engineering import engineer_features
from Aksa_SDS_Tasks.MachineLearningTask02.src.model_training import train_models


def main():
    data_path = "data/titanic.csv"
    output_path = "outputs/model_comparison.csv"

    df = pd.read_csv(data_path)

    df_clean = clean_data(df)
    df_ml = engineer_features(df_clean)

    model_comparison = train_models(df_ml)

    model_comparison.to_csv(output_path, index=False)

    print("Machine learning pipeline completed successfully.")
    print(model_comparison)


if __name__ == "__main__":
    main()