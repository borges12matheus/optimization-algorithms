import numpy as np
from busca_unidimensional import metodo_secao_aurea

def powell(
    f,
    x0,
    epsilon=1e-6,
    iter_max=100,
    metodo_busca=metodo_secao_aurea,
    parametros_busca=None
):

    x = np.array(x0, dtype=float)
    n = len(x)

    # Matriz inicial de direções
    u = np.eye(n)

    # Contador de avaliações
    fx = f(*x)
    n_eval = 1

    # Historico de iterações
    historico = [(0, *x, fx)]

    # Parâmetros da busca unidimensional
    if parametros_busca is None:
        parametros_busca = {
            "a0": -10,
            "b0": 10,
            "n": 50,
            "tol": 1e-8
        }

    for k in range(iter_max):

        x_anterior = x.copy()

        # Busca unidimensional em cada direção
        for i in range(n):

            direcao = u[i]

            def phi(alpha):
                nonlocal n_eval
                n_eval += 1
                return f(*(x + alpha * direcao))

            alpha, _ , convergiu = metodo_busca(
                f=phi,
                **parametros_busca
            )

            if not convergiu:
                print("A busca unidimensional não convergiu!")

            x = x + alpha * direcao

        # Deslocamento total
        deslocamento = x - x_anterior

        # Critério de parada
        if np.linalg.norm(deslocamento) < epsilon:
            fx = f(*x)
            n_eval += 1
            historico.append((k+1, *x, fx))
            print(f"Convergiu na iteração {k+1}")
            break

        # Atualização das direções
        u[:-1] = u[1:].copy()
        u[-1] = deslocamento / np.linalg.norm(deslocamento)

        # Busca na nova direção
        direcao = u[-1]

        def phi(alpha):
            nonlocal n_eval
            n_eval += 1
            return f(*(x + alpha * direcao))

        alpha, _ , convergiu = metodo_busca(
            f=phi,
            **parametros_busca
        )

        if not convergiu:
            print("A busca unidimensional não convergiu!")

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

def otimizador_powell(phi, x0):
    return powell(
        f=phi,
        x0=x0
    )