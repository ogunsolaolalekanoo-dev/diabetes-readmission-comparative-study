import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.decomposition import PCA

from sklearn.linear_model import (
    LogisticRegression
)

from imblearn.pipeline import (
    Pipeline as ImbPipeline
)

from imblearn.over_sampling import (
    SMOTE
)


def train_pca_lr_model(X, y):

    numeric_features = (
        X.select_dtypes(
            include=["int64", "float64"]
        ).columns
    )

    categorical_features = (
        X.select_dtypes(
            include=["object"]
        ).columns
    )

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                numeric_features
            ),
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        ]
    )

    pipeline = ImbPipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),

            (
                "pca",
                PCA(
                    n_components=162,
                    random_state=42
                )
            ),

            (
                "smote",
                SMOTE(
                    random_state=42
                )
            ),

            (
                "classifier",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.20,
            stratify=y,
            random_state=42
        )
    )

    print(
        "\nTraining PCA + Logistic Regression..."
    )

    pipeline.fit(
        X_train,
        y_train
    )

    joblib.dump(
        pipeline,
        "models/pca_lr_pipeline.pkl"
    )

    return (
        pipeline,
        X_test,
        y_test
    )