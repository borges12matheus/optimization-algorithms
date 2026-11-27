"""Derivadas centrais de pseudo-objetivos escalares."""
import numpy as np


def gradiente_central(f, passo=1e-5):
    def gradiente(*x):
        x = np.asarray(x, dtype=float)
        deslocamentos = passo * np.eye(x.size)
        return np.array([
            (f(*(x + d)) - f(*(x - d))) / (2 * passo)
            for d in deslocamentos
        ])
    return gradiente


def hessiana_central(f, passo=1e-4):
    def hessiana(*x):
        x = np.asarray(x, dtype=float)
        deslocamentos = passo * np.eye(x.size)
        H = np.empty((x.size, x.size))
        fx = f(*x)
        for i, di in enumerate(deslocamentos):
            H[i, i] = (f(*(x + di)) - 2 * fx + f(*(x - di))) / passo**2
            for j, dj in enumerate(deslocamentos[:i]):
                H[i, j] = H[j, i] = (
                    f(*(x + di + dj)) - f(*(x + di - dj))
                    - f(*(x - di + dj)) + f(*(x - di - dj))
                ) / (4 * passo**2)
        return H
    return hessiana
