import matplotlib.pyplot as plt

models = [
    "ANN (10,7)",
    "ANN (64,32)",
    "Logistic",
    "PCA Logistic",
    "RF",
    "Reduced ANN"
]

recall = [
    0.262,
    0.129,
    0.547,
    0.535,
    0.624,
    0.505
]

plt.figure(figsize=(8,5))

plt.bar(models, recall)

plt.ylabel("Recall")

plt.title(
    "Recall Comparison"
)

plt.xticks(
    rotation=30
)

plt.tight_layout()

plt.savefig(
    "outputs/model_comparison_recall.png",
    dpi=300
)

plt.show()

print(
    "\nChart saved to outputs/model_comparison_recall.png"
)