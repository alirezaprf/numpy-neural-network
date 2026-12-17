"""Reproduce the full-data experiment with a fresh, seeded network."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from minibatch import predict, train
from model import create_net, derivative, squared_error

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
DEFAULT = Path.home() / ".keras" / "datasets" / "mnist.npz"


def load(path, download=False):
    if not path.exists():
        if not download:
            raise SystemExit("Supply --data PATH or pass --download to fetch MNIST.")
        with urlopen(URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected MNIST download checksum")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the original Keras mnist.npz file")
    with np.load(path, allow_pickle=False) as dataset:
        def images(split):
            pixels = dataset["x_" + split]
            return pixels.reshape(-1, 784, 1).astype(np.float32) / 255

        targets = np.eye(10, dtype=np.float32)[dataset["y_train"]]
        return images("train"), targets[:, :, None], images("test"), dataset["y_test"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--download", action="store_true", help="Fetch the dataset if missing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--limit", type=int, default=60000, help="Training examples")
    args = parser.parse_args()
    if not 1 <= args.limit <= 60000 or args.epochs < 1:
        parser.error("Use 1–60000 training samples and at least one epoch")
    x, y, test_x, labels = load(args.data, args.download)
    np.random.seed(args.seed)
    network = create_net()
    train(network, squared_error, derivative, x[:args.limit], y[:args.limit],
          batch_size=10, epochs=args.epochs, learning_rate=1)
    predictions = np.array([predict(network, image).argmax() for image in test_x])
    correct = np.count_nonzero(predictions == labels)
    print(f"Test accuracy {correct}/{len(labels)} ({correct / len(labels):.2%})")


if __name__ == "__main__":
    main()
