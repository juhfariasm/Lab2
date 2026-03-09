import numpy as np

def softmax(x):
    exp = np.exp(x - np.max(x, axis=-1, keepdims=True))
    soma = np.sum(exp, axis=-1, keepdims=True)
    return exp / soma

def self_attention(X, WQ, WK, WV):
    Q = X @ WQ
    K = X @ WK
    V = X @ WV
    produto = Q @ K.transpose(0,2,1)
    dk = K.shape[-1]
    escala = produto / np.sqrt(dk)
    pesos = softmax(escala)
    saida = pesos @ V
    return saida