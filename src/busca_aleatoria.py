import numpy as np

def busca_aleatoria(
        f, 
        xL, 
        xU,
        dim,
        iter_max=10000, 
        seed=42,
        x0=None
):
    # Gerador de números aleatórios
    r = np.random.default_rng(seed)
    n_eval = 0

    # Inicialização
    xL, xU = (np.broadcast_to(np.asarray(v, dtype=float), (dim,)) for v in (xL, xU))
    if np.any(xL > xU):
        raise ValueError("O limite inferior deve ser menor ou igual ao superior.")
    x_min = xL + r.random(dim) * (xU - xL) if x0 is None else np.array(x0, dtype=float)
    if x_min.shape != (dim,) or np.any((x_min < xL) | (x_min > xU)):
        raise ValueError("O ponto inicial deve pertencer ao domínio de busca.")
    f_min = f(*x_min)
    n_eval += 1

    historico = [(0, *x_min, f_min)]

    # Processo iterativo
    for i in range(1, iter_max + 1):

        # Geração de uma solução aleatória
        x = xL + r.random(dim) * (xU - xL)

        # Avaliação da função
        fx = f(*x)
        n_eval += 1

        # Atualização da melhor solução
        if fx < f_min:
            f_min = fx
            x_min = x.copy()

        historico.append((i, *x_min, f_min))
        print(f"Iteração {i}: X = {x_min}, f(X) = {f_min:.8f}")

    return x_min, f_min, n_eval, np.array(historico)