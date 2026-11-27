import numpy as np
from busca_unidimensional import metodo_secao_aurea

def metrica_variavel(
    f,
    gradf,
    x0,
    theta=1,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None
):

    x = np.array(x0, dtype=float)
    n = len(x)

    # Matriz pseudo-Hessiana inicial
    H = np.eye(n)

    # Contador de avaliações
    fx = f(*x)
    n_eval = 1

    # Histórico de iterações
    historico = [(0, *x, fx)]

    # Parâmetros da busca unidimensional
    if parametros_busca is None:
        parametros_busca = {
            "a0": 0,
            "b0": 1,
            "n": 50,
            "tol": 1e-8
        }

    for k in range(iter_max):

        # Cálculo do gradiente
        gradiente_atual = gradf(*x)

        # Critério de parada
        if np.linalg.norm(gradiente_atual) < epsilon:
            print(f"Convergiu na iteração {k}")
            break

        # Direção de busca
        direcao = -H @ gradiente_atual

        # Função unidimensional
        def phi(alpha):
            nonlocal n_eval
            n_eval += 1
            return f(*(x + alpha * direcao))

        # Busca unidimensional
        alpha, _ , convergiu = metodo_busca(
            f=phi,
            **parametros_busca
        )

        if not convergiu:
            print("A busca unidimensional não convergiu!")

        # Atualização da solução
        x_novo = x + alpha * direcao

        # Gradiente no novo ponto
        gradiente_novo = gradf(*x_novo)

        # Parâmetros da métrica variável
        p = x_novo - x
        y = gradiente_novo - gradiente_atual

        sigma = p @ y
        tau = y @ H @ y

        Hy = H @ y

        # Atualização da matriz pseudo-Hessiana
        if sigma > 0 and tau > 0:

            D = (
                ((sigma + theta * tau) / sigma**2)
                * np.outer(p, p)

                + ((theta - 1) / tau)
                * np.outer(Hy, Hy)

                - (theta / sigma)
                * (np.outer(Hy, p) + np.outer(p, Hy))
            )

            H = H + D

        # Atualização do ponto atual
        x = x_novo

        fx = f(*x)
        n_eval += 1

        historico.append((k+1, *x, fx))
        print(
            f"Iteração {k+1}: "
            f"X = {x}, "
            f"f(X) = {fx:.8f}"
        )

    return x, fx, n_eval, np.array(historico)