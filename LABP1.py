"""
Lab P1-01 - Implementação do Mecanismo de Self-Attention
Disciplina: Tópicos em Inteligência Artificial

Implementação do Scaled Dot-Product Attention descrito no paper:
"Attention Is All You Need"

Fórmula:

Attention(Q, K, V) = softmax((QK^T) / sqrt(dk)) V

Autor: Seu Nome
"""

import numpy as np


def softmax(x):
    """
    Aplica softmax linha por linha.
    """
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(Q, K, V):
    """
    Implementação do Scaled Dot-Product Attention.

    Parâmetros
    ----------
    Q : matriz Query
    K : matriz Key
    V : matriz Value

    Retorna
    -------
    output : resultado da atenção
    attention_weights : pesos de atenção
    """

    # dimensão das chaves
    dk = K.shape[-1]

    # produto escalar QK^T
    scores = np.matmul(Q, K.T)

    # scaling factor
    scaled_scores = scores / np.sqrt(dk)

    # aplicar softmax
    attention_weights = softmax(scaled_scores)

    # multiplicar pelos values
    output = np.matmul(attention_weights, V)

    return output, attention_weights


def run_test():
    """
    Executa um teste simples da implementação.
    """

    print("==== TESTE DO SELF-ATTENTION ====\n")

    # Exemplo de matrizes
    Q = np.array([[1, 0, 1]])

    K = np.array([
        [1, 0, 1],
        [0, 1, 0]
    ])

    V = np.array([
        [1, 2],
        [3, 4]
    ])

    print("Query (Q):")
    print(Q)

    print("\nKey (K):")
    print(K)

    print("\nValue (V):")
    print(V)

    output, weights = scaled_dot_product_attention(Q, K, V)

    print("\nPesos de Atenção:")
    print(weights)

    print("\nSaída Final:")
    print(output)


if __name__ == "__main__":
    run_test()
