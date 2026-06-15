import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "outputs/rf_feature_importance.csv"
)

top20 = df.head(20)

plt.figure(figsize=(10,8))

plt.barh(
    top20["Feature"][::-1],
    top20["Importance"][::-1]
)

plt.xlabel(
    "Importance"
)

plt.title(
    "Top 20 Random Forest Features"
)

plt.tight_layout()

plt.savefig(
    "outputs/rf_feature_importance.png",
    dpi=300
)

plt.show()