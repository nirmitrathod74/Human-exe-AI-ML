"""CLI entry point to run a single example or custom JSON prediction locally."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.inference.predictor import RiskChoicePredictor
from src.inference.schemas import RiskChoiceRequest


def main() -> int:
    parser = argparse.ArgumentParser(description="HUMAN.EXE local risk-choice inference CLI")
    parser.add_argument("--example", action="store_true", help="Run a built-in example prediction")
    parser.add_argument("--input-json", type=str, help="Path to a JSON file matching RiskChoiceRequest schema")
    args = parser.parse_args()

    if not args.example and not args.input_json:
        parser.print_help()
        return 1

    if args.example:
        payload = {
            "gamble_a": [
                {"probability": 0.5, "payoff": 100.0},
                {"probability": 0.5, "payoff": 0.0},
            ],
            "gamble_b": [
                {"probability": 1.0, "payoff": 40.0},
            ],
            "context": {
                "Feedback": 0,
                "Amb": 0,
                "Block": 1,
                "LotNumB": 1,
                "LotShapeB": "0",
                "Corr": 0.0,
            },
        }
    else:
        payload = json.loads(Path(args.input_json).read_text(encoding="utf-8"))

    req = RiskChoiceRequest(**payload)
    predictor = RiskChoicePredictor()
    result = predictor.predict_request(req)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
