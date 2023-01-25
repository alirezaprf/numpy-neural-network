import numpy as np


class GradientStorage:
    def resest_storage(self):
        self.Wgrads = 0
        self.Bgrads = 0

    def store_grad(self, wgrad , bgrad):
        self.Wgrads += wgrad
        self.Bgrads += bgrad

    def get_storage(self):
        return self.Wgrads , self.Bgrads

    def update(self,  w_grad, b_grad , learning_rate):
        self.weights -= learning_rate * w_grad
        self.bias -= learning_rate * b_grad


def reset_storage(network):
    for layer in network:
        try:
            layer.resest_storage()
        except:pass


def update(network , lr , batch_size):
    for layer in network:
        try:
            w , b = layer.get_storage()
            w /= batch_size
            b /= batch_size
            layer.update( w , b, lr)
        except:pass


def train(network, loss, loss_prime, x_train, y_train, batch_size=1 ,epochs=1000, learning_rate=0.01, verbose=True):
    indices = np.arange(len(x_train))
    np.random.shuffle(indices)
    x_train = x_train[indices]
    y_train = y_train[indices]
    hist = []
    for e in range(epochs):
        error = 0

        for bat in range(int(len(x_train) / batch_size)):
            start = bat * batch_size
            end = start + batch_size
            x_bat = x_train[start: end]
            y_bat = y_train[start: end]
            # print(start , end , 'ba -> ')

            reset_storage(network)
            for x, y in zip(x_bat, y_bat):
                # forward
                output = predict(network, x)

                # error
                error += loss(y, output)

                # backward
                grad = loss_prime(y, output)
                for layer in reversed(network):
                    grad, wg, bg = layer.backward(grad, learning_rate)
                    if wg is not None:
                        layer:Dense
                        layer.store_grad(wg, bg)

            update(network  , learning_rate , batch_size)

            

        error /= len(x_train)
        if verbose:
            print(f"{e + 1}/{epochs}, error={error:.4f}")

        hist.append(error)


    return hist
