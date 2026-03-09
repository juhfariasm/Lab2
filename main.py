import numpy as np
from dados import criar_vocabulario, converter_frase_para_ids
from embeddings import criar_tabela_embeddings, gerar_tensor_entrada
from encoder import encoder_completo
from utils import inicializar_pesos

d_model = 64
d_ff = 128
num_camadas = 6
vocabulario, df_vocab = criar_vocabulario()
frase = "o banco bloqueou cartao"
ids = converter_frase_para_ids(frase, vocabulario)
tabela_embeddings = criar_tabela_embeddings(len(vocabulario), d_model)
X = gerar_tensor_entrada(ids, tabela_embeddings)
lista_pesos = []

for i in range(num_camadas):
    pesos = inicializar_pesos(d_model, d_ff)
    lista_pesos.append(pesos)

Z = encoder_completo(X, lista_pesos)
print("Saída final do encoder:")
print(Z.shape)