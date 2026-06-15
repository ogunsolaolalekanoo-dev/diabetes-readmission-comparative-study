import logging

from scripts.extract import extract_data
from scripts.transform import transform_data

from scripts.train_pca_lr import (
    train_pca_lr_model
)

from scripts.evaluate_lr import (
    evaluate_lr_model
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def main():

    logging.info(
        "Starting PCA + Logistic Regression Pipeline"
    )

    diabetes_df, ids_df = (
        extract_data()
    )

    X, y = transform_data(
        diabetes_df
    )

    model, X_test, y_test = (
        train_pca_lr_model(
            X,
            y
        )
    )

    evaluate_lr_model(
        model,
        X_test,
        y_test
    )

    logging.info(
        "PCA + Logistic Regression Complete"
    )


if __name__ == "__main__":
    main()