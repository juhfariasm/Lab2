import numpy as np

def inicializar_pesos(d_model, d_ff):
    WQ = np.random.randn(d_model, d_model)
    WK = np.random.randn(d_model, d_model)
    WV = np.random.randn(d_model, d_model)
    W1 = np.random.randn(d_model, d_ff)
    b1 = np.zeros((d_ff))
    W2 = np.random.randn(d_ff, d_model)
    b2 = np.zeros((d_model))
    return WQ, WK, WV, W1, b1, W2, b2