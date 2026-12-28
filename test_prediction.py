import argparse
import json
import time
from PIL import Image
from predict import predict_image, load_model


def main():
    parser = argparse.ArgumentParser(
        description="Test GTSRB traffic sign prediction."
    )

    parser.add_argument(
        "image",
        help="Path to a traffic sign image"
    )

    args = parser.parse_args()

    print("Loading CNN model...")
    load_model()

    with Image.open(args.image) as image:
        start_time = time.perf_counter()

        result = predict_image(image)

        elapsed_time = time.perf_counter() - start_time

    print("\nPrediction results:")
    print(json.dumps(result, indent=4))

    print(
        f"\nPrediction time: "
        f"{elapsed_time * 1000:.2f} ms"
    )


if __name__ == "__main__":
    main()
