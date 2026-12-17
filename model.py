"""Standalone NumPy layers for the original mini-batch loop."""

import numpy as np

from minibatch import GradientStorage


class Dense(GradientStorage):
    def __init__(self, inputs, outputs):
        self.weights = np.random.standard_normal((outputs, inputs))
        self.bias = np.random.standard_normal((outputs, 1))

    def forward(self, column):
        self.column = column
        return self.weights @ column + self.bias

    def backward(self, delta, learning_rate):
        # No parameters change until every example has passed this layer.
        return self.weights.T @ delta, delta @ self.column.T, delta


class Sigmoid:
    def forward(self, column):
        self.value = 1 / (1 + np.exp(-column))
        return self.value

    def backward(self, delta, learning_rate):
        slope = self.value * (1 - self.value)
        return delta * slope, None, None


def create_net():
    layers = []
    for inputs, outputs in ((784, 16), (16, 16), (16, 10)):
        layers.extend((Dense(inputs, outputs), Sigmoid()))
    return layers


def squared_error(target, scores):
    return np.square(scores - target).sum()


def derivative(target, scores):
    return (scores - target) * 2
