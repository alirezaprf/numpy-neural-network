# A mini-batch neural network in NumPy

[![Tests](https://github.com/alirezaprf/numpy-neural-network/actions/workflows/test.yml/badge.svg)](https://github.com/alirezaprf/numpy-neural-network/actions/workflows/test.yml)
[![License](https://img.shields.io/badge/license-MIT-087f70)](LICENSE)

**9,237 of 10,000 handwritten digits classified correctly** in a five-epoch run on MNIST. The network has 13,002 trainable parameters. NumPy handles the matrix operations. The forward pass, backpropagation, gradient accumulation and parameter updates are explicit Python code.

I built the mini-batch trainer for my Computational Intelligence coursework at Amirkabir University of Technology in **December 2022 and January 2023**. The most instructive change between the two surviving notebooks is [one level of indentation](https://github.com/alirezaprf/numpy-neural-network/compare/bce8520...38ad9ef). Moving the update outside the example loop means every gradient in a batch comes from the same set of weights.

![Training loss over five epochs falls from 0.3048 to 0.1168](docs/loss.svg)

## Run the experiment

Use Python 3.10+ in a virtual environment. The full run uses 60,000 training images and scores all 10,000 test images. The first command below installs the only runtime dependency.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python mnist.py --download --seed 42
```

The runner uses the [Keras MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and checks its SHA-256 digest. It reuses `~/.keras/datasets/mnist.npz` when present. For an offline smoke test with a local copy, run `python mnist.py --data /path/to/mnist.npz --limit 1000 --epochs 1`. The unit tests need no dataset or network connection.

## Follow one digit

```mermaid
flowchart LR
    A["28 × 28 pixels"] --> B["784 × 1 column"]
    B --> C["16 units · sigmoid"]
    C --> D["16 units · sigmoid"]
    D --> E["10 sigmoid scores"]
    E --> F["Highest score → digit"]
```

1. [mnist.py](mnist.py) scales the pixels to the interval [0, 1] and converts each training label into a ten-element target.
2. [model.py](model.py) caches each layer's input or activation. The output consists of ten independent scores that need not sum to one.
3. [minibatch.py](minibatch.py) starts at the squared-error derivative and walks the layers backwards. Each dense layer stores its weight and bias gradients.
4. After ten examples, the trainer applies their mean gradient once. One epoch therefore takes 6,000 parameter updates.

## Results and provenance

| Run | Test accuracy | Where the number came from |
| --- | ---: | --- |
| January 25, 2023 | 91.97% | Saved notebook output, unseeded |
| December 17, 2026 | 92.37% | Original January training cells, fresh network, seed 42 |
| December 17, 2026 | 92.37% | Standalone NumPy runner, fresh network, seed 42 |

Both seeded runs used NumPy 2.3.5, batch size 10, five epochs and learning rate 1. Their displayed training losses matched at every epoch. The historical notebook also ran a separate 100-image experiment before creating its full-data network. The difference between the historical and seeded scores does not establish an accuracy improvement.

The first two commits recover my training code from the **December 26, 2022** submission and the **January 25, 2023** revision, using the original file dates. The course starter supplied the base network. This repository publishes my mini-batch work with a new standalone layer implementation, dataset loader and tests. The original course materials and dataset stay outside the repository.

[Backpropagation and verification notes](docs/design.md) · [Test suite](test_network.py) · [MIT license](LICENSE)
