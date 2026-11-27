import numpy as np
from busca_unidimensional import metodo_secao_aurea

def direcoes_conjugadas(
    f,
    gradf,
    x0,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None
):

    x = np.array(x0, dtype=float)

    gradiente_anterior = None
    direcao_anterior= None

    # Contador de avaliações
    n_eval = 0
    fx = f(*x)
    n_eval += 1
    historico = [(0, *x, fx)]

    for k in range(iter_max):

        # Cálculo do gradiente
        gradiente_atual = gradf(*x)

        # Critério de parada
        if np.linalg.norm(gradiente_atual) < epsilon:
            print(f"Convergiu na iteração {k}")
            break

        # Máxima descida
        if k == 0:
            direcao_atual = -gradiente_atual

        else:
          # Direção das direções conjugadas
          beta = (
              (gradiente_atual.T @ gradiente_atual)/
              (gradiente_anterior.T @ gradiente_anterior)
          )

          direcao_atual = -gradiente_atual + beta * direcao_anterior

        # Função unidimensional
        def phi(alpha):
            nonlocal n_eval
            n_eval += 1
            return f(*(x + alpha * direcao_atual))

        # Busca unidimensional
        if parametros_busca is None:
          parametros_busca = {
              "a0": 0,
              "b0": 1,
              "n": 50,
              "tol": 1e-8
          }

        alpha, _ , convergiu = metodo_busca(
            f=phi,
            **parametros_busca
        )

        if not convergiu:
          print("A busca unidimensional não convergiu!")

        # Atualização da solução
        x = x + alpha * direcao_atual

        # Armazenamento das informações da iteração
        gradiente_anterior = gradiente_atual.copy()
        direcao_anterior = direcao_atual.copy()

        # Avaliação da função objetivo
        fx = f(*x)
        n_eval += 1

        historico.append((k+1, *x, fx))
        print(
            f"Iteração {k+1}: "
            f"X = {x}, "
            f"f(X) = {fx:.8f}"
        )

    return x, fx, n_eval, np.array(historico)