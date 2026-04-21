import argparse
import json
from pathlib import Path

import requests


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test for Soil FastAPI service")
    parser.add_argument("--api", default="http://127.0.0.1:8000", help="Base API URL")
    parser.add_argument("--image", default=None, help="Optional image path to test /predict")
    args = parser.parse_args()

    health = requests.get(f"{args.api}/health", timeout=20)
    print("Health status:", health.status_code)
    print(json.dumps(health.json(), indent=2))

    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        with image_path.open("rb") as f:
            files = {"file": (image_path.name, f, "image/jpeg")}
            pred = requests.post(f"{args.api}/predict", files=files, timeout=60)

        print("Predict status:", pred.status_code)
        print(pred.text)


if __name__ == "__main__":
    main()
