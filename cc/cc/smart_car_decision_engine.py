"""Smart Car Decision Engine.

This project focuses on one main idea:
the car does not only detect danger, it decides what action to take.

The system uses:
- Simulated vehicle and driver inputs
- A simple RandomForestClassifier for weather risk prediction
- A decision engine that selects the safest driving action
- Voice alerts using pyttsx3

Decision examples:
- Turn right and stop safely
- Pull over at the nearest safe place
- Slow down and increase safety distance
- Drive slowly to the nearest repair station
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import pandas as pd
import pyttsx3
from sklearn.ensemble import RandomForestClassifier


@dataclass
class DecisionResult:
    """Store the final smart-car decision in a clear structure."""

    priority: str
    decision: str
    reason: str


def get_sensor_data() -> dict:
    """Simulate car, driver, and weather sensor data.

    You can replace this later with real sensors or API values.
    """
    return {
        "engine_temperature": random.randint(85, 120),
        "tire_pressure": random.randint(24, 36),
        "driver_status": random.choice(["alert", "sleepy"]),
        "driver_distraction": random.choice(["focused", "phone_in_hand"]),
        "weather": {
            "Temperature": random.randint(8, 40),
            "Humidity": random.randint(35, 100),
            "Visibility": random.randint(1, 10),
            "WindSpeed": random.randint(0, 40),
            "Precipitation": random.randint(0, 12),
        },
    }


def train_model() -> RandomForestClassifier:
    """Train a simple Random Forest model on a small simulated weather dataset."""
    data = {
        "Temperature": [30, 28, 35, 22, 18, 15, 40, 25, 20, 12, 32, 27, 17, 14, 21, 16],
        "Humidity": [40, 55, 35, 80, 90, 95, 30, 65, 85, 98, 50, 70, 92, 96, 78, 88],
        "Visibility": [10, 8, 9, 5, 3, 2, 10, 6, 4, 1, 9, 5, 3, 2, 4, 3],
        "WindSpeed": [5, 10, 7, 20, 25, 30, 6, 15, 18, 35, 8, 22, 28, 32, 19, 27],
        "Precipitation": [0, 1, 0, 5, 8, 10, 0, 3, 6, 12, 0, 4, 9, 11, 5, 8],
        "RiskLevel": [0, 0, 0, 1, 2, 2, 0, 1, 2, 2, 0, 1, 2, 2, 1, 2],
    }

    dataset = pd.DataFrame(data)
    x_train = dataset[["Temperature", "Humidity", "Visibility", "WindSpeed", "Precipitation"]]
    y_train = dataset["RiskLevel"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model


def predict_weather_risk(model: RandomForestClassifier, weather_data: dict) -> int:
    """Predict weather-related driving risk.

    0 = Safe
    1 = Moderate Risk
    2 = High Risk
    """
    weather_df = pd.DataFrame([weather_data])
    return int(model.predict(weather_df)[0])


def decision_system(sensor_data: dict, weather_risk: int) -> list[DecisionResult]:
    """Convert detected risks into smart driving decisions.

    The most dangerous situations are handled first.
    """
    decisions: list[DecisionResult] = []

    engine_temperature = sensor_data["engine_temperature"]
    tire_pressure = sensor_data["tire_pressure"]
    driver_status = sensor_data["driver_status"]
    driver_distraction = sensor_data["driver_distraction"]

    # Critical combined scenario: sleepy driver with dangerous weather.
    if driver_status == "sleepy" and weather_risk == 2:
        decisions.append(
            DecisionResult(
                priority="Critical",
                decision="Turn right, slow down, and stop the car safely.",
                reason="The driver is sleepy and the weather risk is high.",
            )
        )

    # Critical driver fatigue scenario.
    elif driver_status == "sleepy":
        decisions.append(
            DecisionResult(
                priority="Critical",
                decision="Activate alarm, move to the right side, and stop safely.",
                reason="The driver appears sleepy and may lose focus.",
            )
        )

    # Engine overheating is a serious mechanical risk.
    if engine_temperature > 110:
        decisions.append(
            DecisionResult(
                priority="High",
                decision="Reduce speed immediately and stop at the nearest safe place.",
                reason="Engine temperature is critically high.",
            )
        )
    elif engine_temperature > 100:
        decisions.append(
            DecisionResult(
                priority="High",
                decision="Slow down and prepare to stop for engine cooling.",
                reason="Engine temperature is above the safe range.",
            )
        )

    # Tire pressure issue.
    if tire_pressure < 28:
        decisions.append(
            DecisionResult(
                priority="High",
                decision="Drive very slowly and go directly to the nearest repair station.",
                reason="Tire pressure is dangerously low.",
            )
        )
    elif tire_pressure < 30:
        decisions.append(
            DecisionResult(
                priority="Medium",
                decision="Avoid sharp turns and drive slowly to repair.",
                reason="Tire pressure is below normal.",
            )
        )

    # Phone / distraction scenario.
    if driver_distraction == "phone_in_hand":
        decisions.append(
            DecisionResult(
                priority="High",
                decision="Reduce speed and return both hands to the wheel.",
                reason="Driver distraction detected from phone usage.",
            )
        )

    # Weather-only scenarios.
    if weather_risk == 2:
        decisions.append(
            DecisionResult(
                priority="High",
                decision="Slow down, avoid overtaking, and increase safety distance.",
                reason="The road weather conditions are highly risky.",
            )
        )
    elif weather_risk == 1:
        decisions.append(
            DecisionResult(
                priority="Medium",
                decision="Drive carefully and keep a larger distance than usual.",
                reason="Weather conditions are moderately risky.",
            )
        )

    # If no special danger exists, keep a normal safe-driving decision.
    if not decisions:
        decisions.append(
            DecisionResult(
                priority="Low",
                decision="Continue driving normally while monitoring the surroundings.",
                reason="No major risk was detected.",
            )
        )

    return decisions


def alert_system(decisions: list[DecisionResult]) -> None:
    """Print all decisions and speak the most important ones."""
    print("\n=== SMART CAR DECISIONS ===")
    for index, item in enumerate(decisions, start=1):
        print(f"\nDecision {index}")
        print(f"Priority : {item.priority}")
        print(f"Action   : {item.decision}")
        print(f"Reason   : {item.reason}")

    engine = pyttsx3.init()
    for item in decisions[:2]:
        engine.say(item.decision)
    engine.runAndWait()


def print_inputs(sensor_data: dict, weather_risk: int) -> None:
    """Display current sensor values and predicted weather risk."""
    weather = sensor_data["weather"]
    risk_map = {0: "Safe", 1: "Moderate Risk", 2: "High Risk"}

    print("\n=== CURRENT INPUTS ===")
    print(f"Engine Temperature : {sensor_data['engine_temperature']} C")
    print(f"Tire Pressure      : {sensor_data['tire_pressure']} PSI")
    print(f"Driver Status      : {sensor_data['driver_status']}")
    print(f"Driver Distraction : {sensor_data['driver_distraction']}")
    print("Weather Data:")
    print(f"  Temperature   : {weather['Temperature']} C")
    print(f"  Humidity      : {weather['Humidity']} %")
    print(f"  Visibility    : {weather['Visibility']}")
    print(f"  WindSpeed     : {weather['WindSpeed']}")
    print(f"  Precipitation : {weather['Precipitation']}")
    print(f"Predicted Weather Risk : {risk_map[weather_risk]}")


def main() -> None:
    """Run the Smart Car Decision Engine in a simple monitoring loop."""
    model = train_model()

    # Set to False if you want one run only.
    run_continuously = True

    while True:
        sensor_data = get_sensor_data()
        weather_risk = predict_weather_risk(model, sensor_data["weather"])
        decisions = decision_system(sensor_data, weather_risk)

        print_inputs(sensor_data, weather_risk)
        alert_system(decisions)

        if not run_continuously:
            break

        print("\nWaiting 5 seconds before the next decision cycle...\n")
        time.sleep(5)


if __name__ == "__main__":
    main()
