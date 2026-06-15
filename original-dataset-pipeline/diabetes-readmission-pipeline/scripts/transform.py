def transform_data(df):

    df = df.copy()

    print(f"Original Shape: {df.shape}")

    # Replace ? with missing values
    df = df.replace("?", None)

    # Drop identifiers
    df = df.drop(
        columns=[
            "encounter_id",
            "patient_nbr"
        ],
        errors="ignore"
    )

    # Drop high-missing columns
    df = df.drop(
        columns=[
            "weight",
            "payer_code",
            "medical_specialty"
        ],
        errors="ignore"
    )

    # Binary Target
    df["readmitted"] = df["readmitted"].apply(
        lambda x: 1 if x == "<30" else 0
    )

    X = df.drop(
        columns=["readmitted"]
    )

    y = df["readmitted"]

    print(f"Final Shape: {X.shape}")

    return X, y