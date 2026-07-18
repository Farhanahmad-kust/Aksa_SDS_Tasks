from src.regression_pipeline import run_regression_pipeline
from src.classification_pipeline import run_classification_pipeline


def main():
    print("=" * 60)
    print("SUPERVISED MACHINE LEARNING MODEL COMPARISON")
    print("=" * 60)

    print("\nRunning regression pipeline...")
    run_regression_pipeline()

    print("\nRunning classification pipeline...")
    run_classification_pipeline()

    print("\n" + "=" * 60)
    print("All pipelines completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()