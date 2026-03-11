# Implementação de Self-Attention (Scaled Dot-Product Attention)

## Disciplina

Tópicos em Inteligência Artificial

## Objetivo

Este projeto implementa o mecanismo **Scaled Dot-Product Attention**, apresentado no artigo:

**"Attention Is All You Need" (Vaswani et al., 2017)**

O objetivo é compreender como o mecanismo de atenção funciona utilizando as matrizes:

* **Query (Q)**
* **Key (K)**
* **Value (V)**

---

# Fórmula

O mecanismo de atenção é definido como:

Attention(Q, K, V) = softmax((QKᵀ) / √dk) V

Onde:

* Q = matriz de queries
* K = matriz de keys
* V = matriz de values
* dk = dimensão das chaves
* softmax = aplicado linha por linha

---

# Estrutura do Projeto

```
self-attention/
│
├── self_attention.py
└── README.md
```

---

# Requisitos

O projeto utiliza apenas:

* Python 3
* NumPy

Instalar dependência:

```bash
pip install numpy
```

---

# Como Executar

No terminal:

```bash
python self_attention.py
```

---

# Exemplo Utilizado no Teste

Matrizes utilizadas:

Query (Q)

```
[[1 0 1]]
```

Key (K)

```
[[1 0 1]
 [0 1 0]]
```

Value (V)

```
[[1 2]
 [3 4]]
```

---

# Saída Esperada

```
==== TESTE DO SELF-ATTENTION ====

Query (Q):
[[1 0 1]]

Key (K):
[[1 0 1]
 [0 1 0]]

Value (V):
[[1 2]
 [3 4]]

Pesos de Atenção:
[[0.73 0.27]]

Saída Final:
[[1.54 2.54]]
```

---

# Explicação

1. Calcula-se o produto escalar entre **Query e Key**:

```
QKᵀ
```

2. O resultado é dividido por **√dk** (scaling factor).

3. Aplica-se **softmax** para obter os **pesos de atenção**.

4. Esses pesos são multiplicados pela matriz **V** para gerar a saída final.

---

# Tecnologias Utilizadas

* Python
* NumPy
* Álgebra linear

---

