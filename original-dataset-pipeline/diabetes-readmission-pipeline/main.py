import logging

from scripts.extract import extract_data
from scripts.transform import transform_data
from scripts.train import train_model
from scripts.evaluate import evaluate_model


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def main():

    logging.info("Starting Pipeline")

    diabetes_df, ids_df = extract_data()

    X, y = transform_data(diabetes_df)

    model, X_test, y_test = train_model(X, y)

    evaluate_model(
        model,
        X_test,
        y_test
    )

    logging.info("Pipeline Complete")


if __name__ == "__main__":
    main()