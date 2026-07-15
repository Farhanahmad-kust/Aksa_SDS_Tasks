import matplotlib.pyplot as plt
import seaborn as sns


def plot_survival_count(df_clean, output_path):
    """
    Create and save survival count plot.
    """

    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df_clean,
        x="survived"
    )

    plt.title("Survival Count")
    plt.xlabel("Survived")
    plt.ylabel("Number of Passengers")
    plt.xticks([0, 1], ["Did Not Survive", "Survived"])

    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_survival_by_sex(df_clean, output_path):
    """
    Create and save survival rate by sex plot.
    """

    plt.figure(figsize=(7, 5))

    sns.barplot(
        data=df_clean,
        x="sex",
        y="survived"
    )

    plt.title("Survival Rate by Sex")
    plt.xlabel("Sex")
    plt.ylabel("Survival Rate")

    plt.savefig(output_path, bbox_inches="tight")
    plt.close()