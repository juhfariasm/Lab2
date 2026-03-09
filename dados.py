import pandas as pd

def criar_vocabulario():
    vocabulario = {
        "o":0,
        "banco":1,
        "bloqueou":2,
        "cartao":3
    }  
    df_vocabulario = pd.DataFrame(
        list(vocabulario.items()),
        columns=["palavra","id"]
    )
    return vocabulario, df_vocabulario


def converter_frase_para_ids(frase, vocabulario):
    palavras = frase.split()
    ids = [vocabulario[p] for p in palavras]
    return ids