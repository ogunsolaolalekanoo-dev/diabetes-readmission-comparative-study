from scripts.extract import extract_data
from scripts.transform import transform_data

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA

diabetes_df, ids_df = extract_data()

X, y = transform_data(diabetes_df)

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

X_processed = preprocessor.fit_transform(X)

print("Processed Shape:")
print(X_processed.shape)

pca = PCA()

pca.fit(X_processed)

cum_var = pca.explained_variance_ratio_.cumsum()

for i, v in enumerate(cum_var):
    if v >= 0.95:
        print(
            f"\n95% variance reached at component {i+1}"
        )
        break