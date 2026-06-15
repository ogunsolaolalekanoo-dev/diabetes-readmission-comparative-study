import pandas as pd


def extract_data():

    diabetes_df = pd.read_csv(
        "data/diabetic_data.csv"
    )

    ids_df = pd.read_csv(
        "data/IDS_mapping.csv"
    )

    print(
        f"Diabetes Dataset Shape: {diabetes_df.shape}"
    )

    print(
        f"IDS Mapping Shape: {ids_df.shape}"
    )

    return diabetes_df, ids_df