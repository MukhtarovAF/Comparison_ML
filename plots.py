import matplotlib.pyplot as plt


def plot_mae_comparison(model_names, mae_values, output_path):
    plt.figure(figsize=(12, 6))
    bars = plt.bar(model_names, mae_values)

    plt.title("Сравнение моделей по MAE")
    plt.xlabel("Модели")
    plt.ylabel("MAE")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    for bar, mae in zip(bars, mae_values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            f"{mae:.3f}",
            ha="center",
            va="bottom"
        )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()