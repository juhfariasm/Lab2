import numpy as np

def layer_norm(X, epsilon=1e-6):
    media = np.mean(X, axis=-1, keepdims=True)
    variancia = np.var(X, axis=-1, keepdims=True)
    normalizado = (X - media) / np.sqrt(variancia + epsilon)
    return normalizado