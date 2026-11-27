"""Colônia Artificial de Abelhas (ABC) para minimização multidimensional."""
import numpy as np


def gerar_vizinho(populacao, i, Lm):
    N, dim = populacao.shape
    k = np.random.randint(N - 1)
    if k >= i:
        k += 1
    j = np.random.randint(dim)
    phi = np.random.uniform(-1, 1)
    x_novo = populacao[i].copy()
    x_novo[j] += phi * (populacao[i, j] - populacao[k, j])
    return np.clip(x_novo, Lm[0], Lm[1])


def calcular_aptidao(fx):
    return 1 / (1 + fx) if fx >= 0 else 1 + abs(fx)


def calcular_probabilidades(valores):
    aptidao = np.array([calcular_aptidao(fx) for fx in valores])
    aptidao /= np.max(aptidao)
    return aptidao / np.sum(aptidao)


def colonia_abelhas(
        f, 
        N, 
        Gmax, 
        Lm, 
        dim=2, 
        limite=50, 
        verbose=True, 
        seed = 42
):
    np.random.seed(seed)

    if N < 2 or dim < 1 or Gmax < 0 or limite < 1:
        raise ValueError('Requer N >= 2, dim >= 1, Gmax >= 0 e limite >= 1.')
    a, b = (np.broadcast_to(np.asarray(v, dtype=float), (dim,)) for v in Lm)
    if not np.all(np.isfinite(a) & np.isfinite(b) & (a < b)):
        raise ValueError('Os limites devem ser finitos e inferior < superior.')
    Lm = (a, b)
    populacao = np.random.uniform(a, b, size=(N, dim))
    n_eval = 0

    def avaliar(x):
        nonlocal n_eval
        n_eval += 1
        fx = float(f(*x))
        if not np.isfinite(fx):
            raise ValueError('A função objetivo deve retornar valores finitos.')
        return fx

    valores = np.array([avaliar(x) for x in populacao])
    tentativas = np.zeros(N, dtype=int)
    idx = np.argmin(valores)
    x_melhor = populacao[idx].copy()
    fx_melhor = valores[idx]
    historico = [(0, *x_melhor, fx_melhor)]

    def explorar(i):

        # Seleção gulosa da fonte de alimento.
        x_novo = gerar_vizinho(populacao, i, Lm)
        fx_novo = avaliar(x_novo)
        if fx_novo < valores[i]:
            populacao[i] = x_novo
            valores[i] = fx_novo
            tentativas[i] = 0
        else:
            tentativas[i] += 1

    for k in range(Gmax):
        # 1. Abelhas operárias
        for i in range(N):
            explorar(i)

        # 2. Abelhas observadoras: seleção por roleta
        probabilidades = calcular_probabilidades(valores)
        for _ in range(N):
            i = np.random.choice(N, p=probabilidades)
            explorar(i)

        # 3. Preserva a melhor solução antes dos abandonos
        idx = np.argmin(valores)
        if valores[idx] < fx_melhor:
            x_melhor = populacao[idx].copy()
            fx_melhor = valores[idx]

        # 4. Abelhas exploradoras: substitui fontes estagnadas
        for i in range(N):
            if tentativas[i] >= limite:
                populacao[i] = np.random.uniform(a, b, size=dim)
                valores[i] = avaliar(populacao[i])
                tentativas[i] = 0

        # 5. Atualiza a melhor solução global e o histórico
        idx = np.argmin(valores)
        if valores[idx] < fx_melhor:
            x_melhor = populacao[idx].copy()
            fx_melhor = valores[idx]
        historico.append((k + 1, *x_melhor, fx_melhor))
        if verbose:
            print(f'Ciclo: {k + 1} | X: {x_melhor} | '
                  f'FX: {fx_melhor:.8f} | Avaliações: {n_eval}')

    return x_melhor, fx_melhor, n_eval, np.array(historico)

