import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer  # only to load the data

# 1. Load the data
data = load_breast_cancer()
X = data.data                      # X: (569, 30)  569 patients, 30 numbers each
y = data.target.reshape(569, 1)    # y: (569, 1)   turn the list of answers into one column

# 2. Split into train and test
np.random.seed(42)                  # same shuffle every run
order = np.random.permutation(569)  # the numbers 0 to 568 in random order
train_rows = order[:455]
test_rows = order[455:]
X_train = X[train_rows]             # X_train: (455, 30)
y_train = y[train_rows]             # y_train: (455, 1)
X_test = X[test_rows]               # X_test:  (114, 30)
y_test = y[test_rows]               # y_test:  (114, 1)

# 3. Scale the features
average = np.mean(X_train, axis=0)  # average: (30,)  one per column
spread = np.std(X_train, axis=0)    # spread:  (30,)
X_train = (X_train - average) / spread
X_test = (X_test - average) / spread

# 4. Sigmoid and loss
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_loss(y, p):
    tiny = 0.00000001
    return -np.mean(y * np.log(p + tiny) + (1 - y) * np.log(1 - p + tiny))

def accuracy(y, predictions):
    return np.mean(y == predictions) * 100  # percentage that match

# 5. The neural network
class NeuralNetwork:
    def __init__(self):
        # parameter initialisation
        np.random.seed(1)
        self.W1 = np.random.randn(30, 16) * 0.1  # W1: (30, 16) small random numbers
        self.b1 = np.zeros((1, 16))              # b1: (1, 16)
        self.W2 = np.random.randn(16, 1) * 0.1   # W2: (16, 1)
        self.b2 = np.zeros((1, 1))               # b2: (1, 1)

    def forward(self, X):
        # m = number of patients given in X
        self.Z1 = X @ self.W1 + self.b1          # Z1: (m, 16)
        self.A1 = sigmoid(self.Z1)               # A1: (m, 16)
        self.Z2 = self.A1 @ self.W2 + self.b2    # Z2: (m, 1)
        self.A2 = sigmoid(self.Z2)               # A2: (m, 1)  probability of benign
        return self.A2

    def backward(self, X, y, lr):
        m = len(X)
        # output layer
        error2 = self.A2 - y                     # (m, 1)
        dW2 = self.A1.T @ error2 / m             # (16, 1)   .T swaps rows and columns
        db2 = np.sum(error2, axis=0) / m         # (1,)
        # hidden layer: send the error backwards
        error1 = (error2 @ self.W2.T) * self.A1 * (1 - self.A1)  # (m, 16)
        dW1 = X.T @ error1 / m                                   # (30, 16)
        db1 = np.sum(error1, axis=0) / m                         # (16,)
        # gradient descent: take a small step
        self.W1 = self.W1 - lr * dW1
        self.b1 = self.b1 - lr * db1
        self.W2 = self.W2 - lr * dW2
        self.b2 = self.b2 - lr * db2

    def train(self, X, y, lr, epochs):
        losses = []
        for i in range(epochs):
            p = self.forward(X)
            losses.append(compute_loss(y, p))
            self.backward(X, y, lr)
        return losses

    def predict(self, X):
        p = self.forward(X)
        return p >= 0.5                          # True (1) or False (0)

# 6. Train and plot loss vs epochs
model = NeuralNetwork()
losses = model.train(X_train, y_train, lr=0.1, epochs=2000)
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.show()
print("Final loss:", losses[-1])
print("Test accuracy:", accuracy(y_test, model.predict(X_test)))

# 7. Learning-rate experiment
for lr in [0.001, 0.1, 10.0]:
    net = NeuralNetwork()
    history = net.train(X_train, y_train, lr, 2000)
    plt.plot(history, label="lr = " + str(lr))
    print("lr:", lr, " final loss:", history[-1], " highest loss:", max(history),
          " test accuracy:", accuracy(y_test, net.predict(X_test)))
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()

# 8. Bonus: compare with logistic regression (no hidden layer)
class LogisticRegression:
    def __init__(self):
        self.W = np.zeros((30, 1))  # W: (30, 1)
        self.b = 0

    def forward(self, X):
        return sigmoid(X @ self.W + self.b)  # (m, 1)

    def train(self, X, y, lr, epochs):
        m = len(X)
        for i in range(epochs):
            error = self.forward(X) - y      # (m, 1)
            self.W = self.W - lr * (X.T @ error / m)
            self.b = self.b - lr * np.sum(error) / m

    def predict(self, X):
        return self.forward(X) >= 0.5

simple = LogisticRegression()
simple.train(X_train, y_train, 0.1, 2000)
print("Logistic regression:", accuracy(y_test, simple.predict(X_test)))
print("Neural network:     ", accuracy(y_test, model.predict(X_test)))
