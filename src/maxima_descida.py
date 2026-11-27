import numpy as np
from busca_unidimensional import metodo_secao_aurea

# Função objetivo
def maxima_descida(
    f,
    gradf,
    x0,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None
):

    x = np.array(x0, dtype=float)

    # Contador de avaliações
    fx = f(*x)
    n_eval = 1

    # Histórico de iterações
    historico = [(0, *x, fx)]

    for k in range(iter_max):

        # Cálculo do gradiente
        gradiente = gradf(*x)

        # Critério de parada
        if np.linalg.norm(gradiente) < epsilon:
            print(f"Convergiu na iteração {k}")
            break

        # Direção de máxima descida
        direcao = -gradiente

        # Função unidimensional
        def phi(alpha):
            nonlocal n_eval
            n_eval += 1
            return f(*(x + alpha * direcao))

        # Busca unidimensional
        if parametros_busca is None:
          parametros_busca = {
              "a0": 0,
              "b0": 1,
              "n": 50,
              "tol": 1e-8
          }

        alpha, _, convergiu = metodo_busca(
            f=phi,
            **parametros_busca
        )

        if not convergiu:
          print("A busca unidimensional não convergiu!")

        # Atualização da solução
        x = x + alpha * direcao
        fx = f(*x)
        n_eval += 1

        historico.append((k+1, *x, fx))
        print(
            f"Iteração {k+1}: "
            f"X = {x}, "
            f"f(X) = {fx:.8f}"
        )

    return x, fx, n_eval, np.array(historico)