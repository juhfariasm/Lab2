import numpy as np

def relu(x):
    return np.maximum(0, x)

def feed_forward(X, W1, b1, W2, b2):
    camada1 = X @ W1 + b1
    ativacao = relu(camada1)
    saida = ativacao @ W2 + b2
    return saida