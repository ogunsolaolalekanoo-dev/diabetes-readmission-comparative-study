import pandas as pd
import joblib


def rf_feature_importance():

    model = joblib.load(
        "models/original_rf_pipeline.pkl"
    )

    preprocessor = (
        model.named_steps["preprocessor"]
    )

    rf = model.named_steps["classifier"]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": rf.feature_importances_
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "Importance",
            ascending=False
        )
    )

    print(
        "\n===== TOP 20 FEATURES ====="
    )

    print(
        importance_df.head(20)
    )

    importance_df.to_csv(
        "outputs/rf_feature_importance.csv",
        index=False
    )