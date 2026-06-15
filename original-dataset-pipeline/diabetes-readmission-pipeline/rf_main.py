import logging

from scripts.extract import extract_data
from scripts.transform import transform_data

from scripts.train_rf import (
    train_rf_model
)

from scripts.evaluate_rf import (
    evaluate_rf_model
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def main():

    logging.info(
        "Starting Random Forest Pipeline"
    )

    diabetes_df, ids_df = (
        extract_data()
    )

    X, y = transform_data(
        diabetes_df
    )

    model, X_test, y_test = (
        train_rf_model(
            X,
            y
        )
    )

    evaluate_rf_model(
        model,
        X_test,
        y_test
    )

    logging.info(
        "Random Forest Complete"
    )


if __name__ == "__main__":
    main()