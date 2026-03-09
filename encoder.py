from atencao import self_attention
from normalizacao import layer_norm
from feed_forward import feed_forward
import numpy as np

def camada_encoder(X, pesos):
    WQ, WK, WV, W1, b1, W2, b2 = pesos
    X_att = self_attention(X, WQ, WK, WV)
    X_norm1 = layer_norm(X + X_att)
    X_ffn = feed_forward(X_norm1, W1, b1, W2, b2)
    X_out = layer_norm(X_norm1 + X_ffn)
    return X_out

def encoder_completo(X, lista_pesos):
    for pesos in lista_pesos:
        X = camada_encoder(X, pesos)
    return X