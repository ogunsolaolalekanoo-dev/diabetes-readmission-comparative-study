import matplotlib.pyplot as plt

models = [
    "ANN (10,7)",
    "ANN (64,32)",
    "Logistic",
    "PCA Logistic",
    "RF",
    "Reduced ANN"
]

auc = [
    0.566,
    0.571,
    0.634,
    0.633,
    0.653,
    0.632
]

plt.figure(figsize=(8,5))

plt.bar(models, auc)

plt.ylabel("ROC-AUC")

plt.title(
    "Model Comparison"
)

plt.xticks(
    rotation=30
)

plt.tight_layout()

plt.savefig(
    "outputs/model_comparison_auc.png",
    dpi=300
)

plt.show()

print(
    "\nChart saved to outputs/model_comparison_auc.png"
)