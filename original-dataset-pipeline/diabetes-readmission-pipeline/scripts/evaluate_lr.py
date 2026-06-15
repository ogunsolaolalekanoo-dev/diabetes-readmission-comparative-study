import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def evaluate_lr_model(
    model,
    X_test,
    y_test
):

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy":
            accuracy_score(y_test, y_pred),

        "Precision":
            precision_score(y_test, y_pred),

        "Recall":
            recall_score(y_test, y_pred),

        "F1":
            f1_score(y_test, y_pred),

        "ROC_AUC":
            roc_auc_score(y_test, y_prob)
    }

    results = pd.DataFrame(
        metrics.items(),
        columns=["Metric", "Score"]
    )

    print("\n===== LOGISTIC REGRESSION RESULTS =====")
    print(results)

    results.to_csv(
        "outputs/lr_metrics.csv",
        index=False
    )

    # Threshold Tuning

    threshold_results = []

    thresholds = [
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50
    ]

    for threshold in thresholds:

        preds = (
            y_prob >= threshold
        ).astype(int)

        threshold_results.append(
            {
                "Threshold": threshold,
                "Precision":
                    precision_score(
                        y_test,
                        preds,
                        zero_division=0
                    ),
                "Recall":
                    recall_score(
                        y_test,
                        preds
                    ),
                "F1":
                    f1_score(
                        y_test,
                        preds
                    )
            }
        )

    threshold_df = pd.DataFrame(
        threshold_results
    )

    print(
        "\n===== LR THRESHOLD TUNING ====="
    )

    print(
        threshold_df
    )

    threshold_df.to_csv(
        "outputs/lr_thresholds.csv",
        index=False
    )