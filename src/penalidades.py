import numpy as np


def penalidade_exterior(x, g=(), h=()):
    return sum(max(0., gi(*x))**2 for gi in g) + sum(hj(*x)**2 for hj in h)


def penalidade_interior(x, g, tipo='inversa'):
    v = np.array([gi(*x) for gi in g], dtype=float)
    if tipo not in ('inversa', 'logaritmica'):
        raise ValueError('Barreira inválida')
    if np.any(v >= 0):
        return np.inf
    return float(np.sum(-1/v) if tipo == 'inversa' else -np.sum(np.log(-v)))


def penalidade_interior_estendida(x, g, rp_linha, C=1., a=.4):
    if not (C > 0 and 1/3 < a < 1/2 and rp_linha > 0):
        raise ValueError('Exige C>0, 1/3<a<1/2 e rp_linha>0')
    eps = -C * rp_linha**a
    return sum(-1/v if v <= eps else (v-2*eps)/eps**2
               for v in (gi(*x) for gi in g))


def _resolver(f, x0, otimizador, g, h, construir, atualizar, nit, tol,
              verificar_viabilidade, verbose, interior=False, residual_extra=None):
    # Contagem direta das chamadas reais de f, inclusive as feitas pelo otimizador.
    n_eval = 0
    def objetivo(*x):
        nonlocal n_eval
        n_eval += 1
        return f(*x)
    x = np.asarray(x0, dtype=float).copy()
    fx = objetivo(*x)
    historico = [(0, *x, fx)]
    phi = construir(objetivo)
    anterior = phi(*x)
    if not np.isfinite(anterior):
        raise ValueError('Pseudo-objetivo inicial não finito; verifique a viabilidade.')
    for q in range(1, nit+1):
        phi = construir(objetivo)
        novo, _, _, _ = otimizador(phi, x.copy())
        novo = np.asarray(novo, dtype=float)
        if novo.shape != x.shape or not np.all(np.isfinite(novo)):
            raise RuntimeError('Otimizador retornou solução inválida.')
        if interior and any(gi(*novo) >= 0 for gi in g):
            raise RuntimeError('MFPI requer iterados estritamente viáveis.')
        atual = phi(*novo)
        if not np.isfinite(atual):
            raise RuntimeError('Pseudo-objetivo não finito.')
        fx = objetivo(*novo)
        erro = abs(atual-anterior)
        violacao = np.sqrt(penalidade_exterior(novo, g, h))
        extra = 0. if residual_extra is None else residual_extra(novo)
        historico.append((q, *novo, fx))
        if verbose:
            print(f'Iteração {q} | X={novo} | F={fx:.8g} | phi={atual:.8g} | erro={erro:.2e} | violação={violacao:.2e}')
        x = novo.copy()
        # Pseudocódigo do material + verificação opcional de viabilidade.
        if erro < tol and (not verificar_viabilidade or max(violacao, extra) < tol):
            break
        atualizar(x)
        anterior = atual
    return x, fx, n_eval, np.asarray(historico)


def mfpe(f, x0, otimizador, g=(), h=(), rp=1., gamma=3., nit=30,
         tol=1e-6, verificar_viabilidade=True, verbose=False):
    """MFPE: equações 1–3 e algoritmo 1 (páginas 9–14)."""
    if not (rp > 0 and gamma > 1):
        raise ValueError('Exige rp>0 e gamma>1')
    def construir(obj):
        r = rp
        return lambda *x: obj(*x) + r*penalidade_exterior(x, g, h)
    def atualizar(x):
        nonlocal rp
        rp *= gamma
    return _resolver(f,x0,otimizador,g,h,construir,atualizar,nit,tol,verificar_viabilidade,verbose)


def mfpi(f, x0, otimizador, g=(), h=(), rp=1., rp_linha=1., gamma=3.,
         gamma_linha=.3, nit=40, tol=1e-6, tipo='inversa', C=1., a=.4,
         verificar_viabilidade=True, verbose=False):
    """MFPI: equações 4–7, algoritmo 2. tipo='estendida': MFPIE linear, eq. 8–9."""
    if not (rp > 0 and rp_linha > 0 and gamma > 1 and 0 < gamma_linha < 1):
        raise ValueError('Coeficientes de penalidade inválidos')
    if tipo not in ('inversa','logaritmica','estendida'):
        raise ValueError('Tipo inválido')
    def construir(obj):
        r, s = rp, rp_linha
        def phi(*x):
            p = (penalidade_interior_estendida(x,g,s,C,a) if tipo == 'estendida'
                 else penalidade_interior(x,g,tipo))
            if not np.isfinite(p):
                return np.inf
            return obj(*x) + s*p + r*sum(hj(*x)**2 for hj in h)
        return phi
    def atualizar(x):
        nonlocal rp, rp_linha
        rp *= gamma
        rp_linha *= gamma_linha
    return _resolver(f,x0,otimizador,g,h,construir,atualizar,nit,tol,verificar_viabilidade,verbose,
                     interior=tipo!='estendida', residual_extra=lambda x: rp_linha if g else 0.)


def mfpie(*args, **kwargs):
    """MFPIE linear (páginas 20–21)."""
    kwargs['tipo'] = 'estendida'
    return mfpi(*args, **kwargs)


def mmla(f, x0, otimizador, g=(), h=(), lambda0=None, rpmin=1., rpmax=100.,
         gamma=3., nit=40, tol=1e-6, verificar_viabilidade=True, verbose=False):
    """MMLA geral: equações 18, 20–22 e algoritmo 3 (páginas 27–29)."""
    if not (0 < rpmin <= rpmax and gamma > 1):
        raise ValueError('Coeficientes inválidos')
    rp = rpmin
    n = len(g)
    lam = np.zeros(n+len(h)) if lambda0 is None else np.asarray(lambda0,dtype=float).copy()
    if lam.shape != (n+len(h),) or np.any(lam[:n]<0):
        raise ValueError('lambda0 deve conter multiplicadores de g (não negativos) e h')
    def residuos(x, l, r):
        gv = np.array([gi(*x) for gi in g],dtype=float)
        hv = np.array([hj(*x) for hj in h],dtype=float)
        return np.concatenate((np.maximum(gv,-l[:n]/(2*r)),hv))
    def construir(obj):
        l, r = lam.copy(), rp
        def A(*x):
            v = residuos(x,l,r)
            return obj(*x) + l@v + r*(v@v)
        return A
    def atualizar(x):
        nonlocal lam, rp
        lam += 2*rp*residuos(x,lam,rp)
        lam[:n] = np.maximum(0,lam[:n])
        rp = min(rp*gamma,rpmax)
    return _resolver(f,x0,otimizador,g,h,construir,atualizar,nit,tol,verificar_viabilidade,verbose,
                     residual_extra=lambda x: np.linalg.norm(residuos(x,lam,rp)))
