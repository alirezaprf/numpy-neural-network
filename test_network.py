import unittest

import numpy as np

from minibatch import predict, train
from model import Dense, Sigmoid, create_net, derivative, squared_error


class NetworkTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)

    def test_architecture(self):
        network = create_net()
        count = sum(layer.weights.size + layer.bias.size
                    for layer in network if isinstance(layer, Dense))
        self.assertEqual(count, 13002)
        self.assertEqual(predict(network, np.zeros((784, 1))).shape, (10, 1))

    def test_backprop_matches_central_differences(self):
        layers = [Dense(2, 3), Sigmoid(), Dense(3, 1), Sigmoid()]
        x, y = np.array([[0.3], [-0.5]]), np.array([[0.8]])
        grad = derivative(y, predict(layers, x))
        checks = []
        for layer in reversed(layers):
            grad, dw, db = layer.backward(grad, 1)
            if dw is not None:
                checks.extend([(layer.weights, dw), (layer.bias, db)])
        checks.append((x, grad))
        h = 1e-5
        for array, expected in checks:
            for index in np.ndindex(array.shape):
                old = array[index]
                array[index] = old + h
                plus = squared_error(y, predict(layers, x))
                array[index] = old - h
                minus = squared_error(y, predict(layers, x))
                array[index] = old
                self.assertAlmostEqual((plus - minus) / (2 * h), expected[index], places=7)

    def test_one_mean_update_per_batch(self):
        layer = Dense(1, 1)
        layer.weights.fill(0)
        layer.bias.fill(0)
        x = np.array([1., 3.]).reshape(2, 1, 1)
        y = np.ones_like(x)
        train([layer], squared_error, derivative, x, y, 2, 1, 0.1, False)
        np.testing.assert_allclose(layer.weights, [[0.4]])
        np.testing.assert_allclose(layer.bias, [[0.2]])

    def test_short_final_batch_uses_its_own_size(self):
        layer = Dense(1, 1)
        layer.bias.fill(0)
        x = np.zeros((3, 1, 1))
        train([layer], squared_error, derivative, x, x + 1, 2, 1, 0.25, False)
        np.testing.assert_allclose(layer.bias, [[0.75]])

    def test_invalid_input(self):
        x = np.ones((2, 1, 1))
        for inputs, targets, batch in [(x, x, 0), (x, x[:1], 1), (x[:0], x[:0], 1)]:
            with self.assertRaises(ValueError):
                train([], squared_error, derivative, inputs, targets, batch)

    def test_loss_falls(self):
        x = np.array([-1., 1.]).reshape(2, 1, 1)
        losses = train([Dense(1, 1), Sigmoid()], squared_error, derivative,
                       x, (x + 1) / 2, 2, 30, 1, False)
        self.assertLess(losses[-1], losses[0] / 4)
