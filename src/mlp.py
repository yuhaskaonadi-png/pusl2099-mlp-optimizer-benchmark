import numpy as np


class MLP:

    def __init__(self, layer_sizes, activation="relu", seed=42):
        if len(layer_sizes) < 3:
            raise ValueError("need at least 3 layers")
        if activation not in ("relu", "sigmoid"):
            raise ValueError("activation must be relu or sigmoid")

        self.layers = layer_sizes
        self.act = activation
        self.seed = seed
        self.n_layers = len(layer_sizes) - 1

        self.weights = {}
        self.biases = {}
        self.cache = {}
        self.grads = {}

        np.random.seed(seed)
        self._init_params()

    def _init_params(self):
        for i in range(1, self.n_layers + 1):
            n_in = self.layers[i - 1]
            n_out = self.layers[i]

            if self.act == "relu":
                scale = np.sqrt(2 / n_in)
            else:
                scale = np.sqrt(2 / (n_in + n_out))

            self.weights[i] = np.random.randn(n_in, n_out) * scale
            self.biases[i] = np.zeros((1, n_out))

    def _activation(self, z):
        if self.act == "relu":
            return np.maximum(0, z)
        else:
            return 1 / (1 + np.exp(-z))

    def _activation_deriv(self, z):
        if self.act == "relu":
            return (z > 0).astype(float)
        else:
            a = 1 / (1 + np.exp(-z))
            return a * (1 - a)

    def _softmax(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def forward(self, X):
        a = X
        self.cache["a0"] = X

        for i in range(1, self.n_layers + 1):
            z = a @ self.weights[i] + self.biases[i]
            if i == self.n_layers:
                a = self._softmax(z)
            else:
                a = self._activation(z)
            self.cache[f"z{i}"] = z
            self.cache[f"a{i}"] = a

        return a

    def loss(self, y_pred, y_true):
        if y_true.ndim == 1:
            y = np.zeros_like(y_pred)
            y[np.arange(len(y_true)), y_true] = 1
        else:
            y = y_true

        return -np.mean(np.sum(y * np.log(y_pred + 1e-15), axis=1))

    def backward(self, y_true):
        if y_true.ndim == 1:
            y = np.zeros_like(self.cache[f"a{self.n_layers}"])
            y[np.arange(len(y_true)), y_true] = 1
        else:
            y = y_true

        batch_size = y.shape[0]
        delta = self.cache[f"a{self.n_layers}"] - y

        for i in range(self.n_layers, 0, -1):
            a_prev = self.cache[f"a{i-1}"]
            self.grads[f"dW{i}"] = (a_prev.T @ delta) / batch_size
            self.grads[f"db{i}"] = np.sum(delta, axis=0, keepdims=True) / batch_size

            if i > 1:
                delta = (delta @ self.weights[i].T) * self._activation_deriv(self.cache[f"z{i-1}"])

        return self.grads

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def get_params(self):
        params = {}
        for i in range(1, self.n_layers + 1):
            params[f"W{i}"] = self.weights[i]
            params[f"b{i}"] = self.biases[i]
        return params

    def set_params(self, params):
        for i in range(1, self.n_layers + 1):
            self.weights[i] = params[f"W{i}"]
            self.biases[i] = params[f"b{i}"]

    @property
    def params(self):
        return self.get_params()

    @params.setter
    def params(self, new_params):
        self.set_params(new_params)

    def compute_loss(self, y_pred, y_true):
        return self.loss(y_pred, y_true)

    def clone_params(self):
        return {k: v.copy() for k, v in self.get_params().items()}
