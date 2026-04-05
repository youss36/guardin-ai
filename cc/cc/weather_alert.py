"""Car Weather Alert System using a simple Random Forest Classifier.

This beginner-friendly script:
1. Builds a small weather dataset
2. Trains a Random Forest model
3. Predicts the current weather risk level
4. Prints a safety alert
5. Speaks the alert using pyttsx3

Risk levels:
0 = Safe
1 = Moderate
2 = High
"""

from __future__ import annotations

import pandas as pd
import pyttsx3
from sklearn.ensemble import RandomForestClassifier


def build_weather_dataset() -> pd.DataFrame:
    """Create a small sample dataset for weather-risk training."""
    data = {
        "Temperature": [30, 28, 35, 22, 18, 15, 40, 25, 20, 12, 32, 27, 19, 14, 23],
        "Humidity": [40, 55, 35, 80, 90, 95, 30, 65, 85, 98, 50, 70, 88, 96, 75],
        "Visibility": [10, 8, 9, 5, 3, 2, 10, 6, 4, 1, 9, 5, 3, 2, 6],
        "WindSpeed": [5, 10, 7, 20, 25, 30, 6, 15, 18, 35, 8, 22, 24, 33, 17],
        "Precipitation": [0, 1, 0, 5, 8, 10, 0, 3, 6, 12, 0, 4, 7, 11, 2],
        "RiskLevel": [0, 0, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 1],
    }
    return pd.DataFrame(data)


def train_model(dataset: pd.DataFrame) -> RandomForestClassifier:
    """Train the Random Forest classifier on the sample dataset."""
    feature_columns = [
        "Temperature",
        "Humidity",
        "Visibility",
        "WindSpeed",
        "Precipitation",
    ]
    x_train = dataset[feature_columns]
    y_train = dataset["RiskLevel"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model


def get_current_weather() -> pd.DataFrame:
    """Simulate current weather data for prediction.

    You can change these values later or replace them with API data.
    """
    current_weather = {
        "Temperature": 16,
        "Humidity": 92,
        "Visibility": 2,
        "WindSpeed": 28,
        "Precipitation": 9,
    }
    return pd.DataFrame([current_weather])


def build_alert_message(predicted_risk: int) -> str:
    """Convert the predicted risk level into a driver alert."""
    if predicted_risk == 0:
        return "Safe weather conditions. Drive normally."
    if predicted_risk == 1:
        return "Moderate weather risk. Please drive carefully."
    return "High weather risk detected. Slow down and stay alert."


def speak_alert(message: str) -> None:
    """Speak the alert message using text-to-speech."""
    engine = pyttsx3.init()
    engine.say(message)
    engine.runAndWait()


def main() -> None:
    """Run the full weather alert workflow."""
    dataset = build_weather_dataset()
    model = train_model(dataset)
    current_weather = get_current_weather()

    predicted_risk = int(model.predict(current_weather)[0])
    alert_message = build_alert_message(predicted_risk)

    print("Current Weather Data:")
    print(current_weather.to_string(index=False))
    print("\nPredicted Risk Level:", predicted_risk)
    print("Alert:", alert_message)

    speak_alert(alert_message)


if __name__ == "__main__":
    main()
