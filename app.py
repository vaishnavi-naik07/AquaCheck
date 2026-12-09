import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "water_potability.csv")
HTML_PATH = os.path.join(BASE_DIR, "Frontend", "html_app", "code.html")


def train_model():
    data = pd.read_csv(DATA_PATH)
    data = data.fillna(data.median(numeric_only=True))

    features = data.drop(columns=["Potability"])
    target = data["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Model trained. Held-out test accuracy: {accuracy:.2%}")
    return model


MODEL = train_model()


class AquaCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(HTML_PATH, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))

            sample = pd.DataFrame([{
                "ph": float(payload["ph"]),
                "Hardness": float(payload["hardness"]),
                "Solids": float(payload["solids"]),
                "Chloramines": float(payload["chloramines"]),
                "Sulfate": float(payload["sulfate"]),
                "Conductivity": float(payload["conductivity"]),
                "Organic_carbon": float(payload["organic_carbon"]),
                "Trihalomethanes": float(payload["trihalomethanes"]),
                "Turbidity": float(payload["turbidity"]),
            }])

            pred = int(MODEL.predict(sample)[0])
            prob_safe = float(MODEL.predict_proba(sample)[0][1])

            result = json.dumps({
                "prediction": pred,
                "probability_safe": round(prob_safe, 4),
            }).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        else:
            self.send_error(404, "Not Found")


if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    print(f"AquaCheck running at http://{host}:{port}")
    HTTPServer((host, port), AquaCheckHandler).serve_forever()
