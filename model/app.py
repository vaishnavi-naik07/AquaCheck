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
    "ph": 7.0,
    "Hardness": 200.0,
    "Solids": 20000.0,
    "Chloramines": 7.0,
    "Sulfate": 330.0,
    "Conductivity": 420.0,
    "Organic_carbon": 14.0,
    "Trihalomethanes": 66.0,
    "Turbidity": 3.5,
}])
sample_pred = model.predict(sample)[0]
print("Sample Prediction:", "Potable (Safe)" if sample_pred == 1 else "Not Potable (Unsafe)")
