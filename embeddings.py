import numpy as np

def criar_tabela_embeddings(tamanho_vocabulario, d_model):
    tabela = np.random.randn(tamanho_vocabulario, d_model)
    return tabela

def gerar_tensor_entrada(ids_frase, tabela_embeddings):
    embeddings = tabela_embeddings[ids_frase]
    X = embeddings.reshape(1, len(ids_frase), embeddings.shape[1])
    return X