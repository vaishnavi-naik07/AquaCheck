import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data_path = os.path.join(os.path.dirname(__file__), "..", "data", "water_potability.csv")
data = pd.read_csv(data_path)

# Fill missing values with column medians
data = data.fillna(data.median(numeric_only=True))

# Split features and target
features = data.drop(columns=["Potability"])
target = data["Potability"]

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=2)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=2)
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Test Accuracy: {accuracy:.2%}")

# Example prediction on a new water sample
sample = pd.DataFrame([{
    "ph": 8.85,
    "Hardness": 188.92,
    "Solids": 32033.33,
    "Chloramines": 13.13,
    "Sulfate": 182.4,
    "Conductivity": 479.79,
    "Organic_carbon": 12.07,
    "Trihalomethanes": 77.67,
    "Turbidity": 4.01,
}])
sample_pred = model.predict(sample)[0]
print("Sample Prediction:", "Potable (Safe)" if sample_pred == 1 else "Not Potable (Unsafe)")
