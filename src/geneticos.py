import numpy as np

def convert_to_bin(num,L):
  binary = np.zeros(L, dtype=int)
  for i in range(L):
    binary[i] = (num%2)
    num = num // 2
  return binary[::-1]

def convert_to_int(binary):
  num = 0
  n = len(binary) -1
  for i in range(len(binary)):
    num += binary[i]*2**n
    n -= 1
  return num

def decodificar(individuo, L, Lm):

    # Separa os cromossomos das duas variáveis
    bin_x1 = individuo[:L]
    bin_x2 = individuo[L:]

    # Conversão para decimal
    d1 = convert_to_int(bin_x1)
    d2 = convert_to_int(bin_x2)

    # Limites do domínio
    a, b = Lm

    # Conversão para o domínio contínuo
    x1 = a + (d1 / (2**L - 1)) * (b - a)
    x2 = a + (d2 / (2**L - 1)) * (b - a)

    return np.array([x1, x2])

def fitness(f, populacao, L, Lm):

    m = len(populacao)
    fit = np.zeros(m)

    for j in range(m):

        x = decodificar(populacao[j], L, Lm)
        fit[j] = f(*x)

    return fit

def fit_percentual(fit):

    # Transformação para minimização
    aptidao = 1 / (1 + fit - np.min(fit))

    # Probabilidade individual
    perc = aptidao / np.sum(aptidao)

    # Probabilidade acumulada
    acumulado = np.cumsum(perc)

    acumulado[-1] = 1.0

    return perc, acumulado


def rodar_roleta(per_rand, per_acum):
    indice = np.zeros(len(per_rand), dtype=int)

    for i in range(len(per_rand)):
        for j, item in enumerate(per_acum):
            if per_rand[i] <= item:
                indice[i] = j
                break

    return indice

def seleciona_individuos(indice, populacao):
  nova_populacao = []
  fitness = []
  for i in indice:
    nova_populacao.append(populacao[i])
  return np.array(nova_populacao)

def cruzamento(pai1, pai2):
    corte = np.random.randint(1, len(pai1))

    filho1 = pai1.copy()
    filho2 = pai2.copy()

    filho1[corte:] = pai2[corte:]
    filho2[corte:] = pai1[corte:]

    return filho1, filho2

def cruzamento_populacao(populacao, Pc):

    nova_populacao = populacao.copy()
    n = len(populacao)

    for i in range(0, n-1, 2):

        if np.random.ranf() < Pc:

            nova_populacao[i], nova_populacao[i+1] = cruzamento(
                populacao[i], populacao[i+1]
            )

    return nova_populacao

def mutacao(populacao, Pm):
    nova_populacao = populacao.copy()

    for i in range(len(populacao)):
        for j in range(len(populacao[i])):

            if np.random.ranf() < Pm:
                nova_populacao[i, j] = 1 - populacao[i, j]

    return nova_populacao

def genetico_min(
    f,       # Função objetivo
    N,       # Tamanho da população
    L,       # Número de bits por variável
    Gmax,    # Número máximo de gerações
    Pc,      # Probabilidade de cruzamento
    Pm,      # Probabilidade de mutação por gene
    Lm,       # Limites do domínio
    seed=42  # Semente gerador randômico
):

    np.random.seed(seed)

    # População inicial: duas variáveis
    populacao = np.random.randint(0, 2, size=(N, 2*L))

    # Avaliação inicial
    fit = fitness(f, populacao, L, Lm)
    n_eval = N

    # Melhor indivíduo inicial
    idx = np.argmin(fit)

    melhor_individuo = populacao[idx].copy()
    melhor_fit = fit[idx]

    # Decodificação da melhor solução
    x_melhor = decodificar(melhor_individuo, L, Lm)

    # Histórico: idx, x1, x2, fx
    historico = [(0, *x_melhor, melhor_fit)]

    for k in range(Gmax):

        # Probabilidades da roleta
        per, per_acum = fit_percentual(fit)

        # Geração dos números aleatórios
        per_rand = np.random.ranf(N)

        # Seleção pela roleta
        indices = rodar_roleta(per_rand, per_acum)

        # Seleção dos indivíduos
        populacao = seleciona_individuos(
            indices, populacao
        )

        # Cruzamento
        populacao = cruzamento_populacao(
            populacao, Pc
        )

        # Mutação
        populacao = mutacao(populacao, Pm)

        # Avaliação da nova geração
        fit = fitness(f, populacao, L, Lm)
        n_eval += N

        # Melhor indivíduo da geração
        idx = np.argmin(fit)

        # Atualização da melhor solução global
        if fit[idx] < melhor_fit:

            melhor_fit = fit[idx]
            melhor_individuo = populacao[idx].copy()

        # Decodificação
        x_melhor = decodificar(
            melhor_individuo, L, Lm
        )

        # Armazenamento do histórico
        historico.append(
            (k + 1, *x_melhor, melhor_fit)
        )

        print(
            f"Geração: {k + 1} | "
            f"X: {x_melhor} | "
            f"FX: {melhor_fit:.8f}"
        )

    return (
        x_melhor,
        melhor_fit,
        n_eval,
        np.array(historico)
    )