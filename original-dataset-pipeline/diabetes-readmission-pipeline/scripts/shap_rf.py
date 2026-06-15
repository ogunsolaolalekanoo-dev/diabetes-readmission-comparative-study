import shap
import joblib
import matplotlib.pyplot as plt

from scripts.extract import extract_data
from scripts.transform import transform_data


# Load trained Random Forest Pipeline
model = joblib.load(
    "models/original_rf_pipeline.pkl"
)

# Extract components
rf = model.named_steps["classifier"]

preprocessor = model.named_steps[
    "preprocessor"
]

# Load data
diabetes_df, ids_df = extract_data()

X, y = transform_data(
    diabetes_df
)

# Apply preprocessing
print(
    "\nTransforming dataset..."
)

X_processed = (
    preprocessor.transform(X)
)

# Convert sparse matrix to dense
X_processed = X_processed.toarray()

# Convert to numeric float type
X_processed = X_processed.astype(
    float
)

# Feature names
feature_names = (
    preprocessor
    .get_feature_names_out()
)

# Use small sample for SHAP
sample = X_processed[:50]

print(
    f"\nSample Shape: {sample.shape}"
)

print(
    "\nCreating SHAP Explainer..."
)

# Create explainer
explainer = shap.TreeExplainer(
    rf
)

print(
    "Calculating SHAP Values..."
)

# Calculate SHAP values
shap_values = (
    explainer.shap_values(
        sample
    )
)

print(
    "\nGenerating SHAP Summary Plot..."
)

# Binary Classification Handling
if isinstance(
    shap_values,
    list
):

    shap.summary_plot(
        shap_values[1],
        sample,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

else:

    shap.summary_plot(
        shap_values,
        sample,
        feature_names=feature_names,
        max_display=20,
        show=False
    )

plt.tight_layout()

plt.savefig(
    "outputs/shap_summary.png",
    bbox_inches="tight",
    dpi=300
)

plt.close()

print(
    "\nSHAP Summary Plot Saved:"
)

print(
    "outputs/shap_summary.png"
)

print(
    "\n===== SHAP ANALYSIS COMPLETE ====="
)