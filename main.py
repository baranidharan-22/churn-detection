import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading dataset...")

df = pd.read_csv("churn.csv")

print("Original Data Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ============================================================
# 2. DATA CLEANING
# ============================================================

print("\nCleaning data...")

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows where target is missing
df = df.dropna(subset=["EngagementLevel"])

# Fill numerical missing values with median
numeric_columns = df.select_dtypes(include=["number"]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill categorical missing values with mode
categorical_columns = df.select_dtypes(include=["object"]).columns

for column in categorical_columns:
    if df[column].isna().any():
        df[column] = df[column].fillna(df[column].mode()[0])

print("After Cleaning:", df.shape)


# ============================================================
# 3. FEATURE SELECTION
# ============================================================

# PlayerID is only an identifier.
# It should NOT be used by the machine-learning model.

features = [
    "Age",
    "Gender",
    "Location",
    "GameGenre",
    "PlayTimeHours",
    "InGamePurchases",
    "GameDifficulty",
    "SessionsPerWeek",
    "AvgSessionDurationMinutes",
    "PlayerLevel",
    "AchievementsUnlocked"
]

target = "EngagementLevel"

X = df[features]
y = df[target]


print("\nFeatures used:")
for feature in features:
    print("-", feature)

print("\nTarget:", target)

print("\nTarget Distribution:")
print(y.value_counts())


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# ============================================================
# 5. PREPROCESSING
# ============================================================

categorical_features = [
    "Gender",
    "Location",
    "GameGenre",
    "GameDifficulty"
]

numeric_features = [
    "Age",
    "PlayTimeHours",
    "InGamePurchases",
    "SessionsPerWeek",
    "AvgSessionDurationMinutes",
    "PlayerLevel",
    "AchievementsUnlocked"
]


preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)


# ============================================================
# 6. RANDOM FOREST MODEL
# ============================================================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)


# ============================================================
# 7. CREATE PIPELINE
# ============================================================

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

print("\nTraining Random Forest...")

pipeline.fit(X_train, y_train)

print("Training completed!")


# ============================================================
# 9. EVALUATION
# ============================================================

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========================================")
print("MODEL RESULTS")
print("========================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# ============================================================
# 10. SAVE MODEL
# ============================================================

model_data = {
    "pipeline": pipeline,
    "features": features,
    "target": target
}

joblib.dump(model_data, "churn_model.pkl")

print("\n========================================")
print("SUCCESS")
print("========================================")
print("churn_model.pkl created successfully!")