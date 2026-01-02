from collections import namedtuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as integrate
from scipy.differentiate import derivative

Ponto = namedtuple("Ponto", ["x", "y"])


def plot_function(f, a, b, num_points=100):
    """
    Plota uma função algébrica f em um intervalo [a, b].

    Args:
        f (callable): A função algébrica a ser plotada. Ex: lambda x: x**2
        a (float): O limite inferior do intervalo.
        b (float): O limite superior do intervalo.
        num_points (int): O número de pontos a serem usados para criar o gráfico.
                          Uma array de partição será gerada uniformemente entre a e b.
    """
    x_values = np.linspace(
        a, b, num_points
    )  # Gera num_points igualmente espaçados entre a e b
    y_values = np.array([f(x) for x in x_values])  # Calcula f(x) para cada valor de x

    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, label=f"Gráfico de f(x) em [{a}, {b}]")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Gráfico da Função")
    plt.grid(True)
    plt.legend()
    plt.show()


def comprimento_numpy(f, a, b, n):
    # calcula x | f(x)
    x = np.linspace(a, b, n)
    y = f(x)

    # Calcula as derivadas em cada ponto de x da partição
    dy_dx = np.gradient(y, x)

    # Calcula a os valores a serem integrados
    integrand_values = np.sqrt(1 + dy_dx**2)

    # calcula a integral usando a regra do trapézio
    arc_length = np.trapezoid(integrand_values, x)

    print(f"O comprimento do arco de {a} até {b} é: {arc_length}")


def comprimento_scipy(f, a, b, n):
    # calcula x | f(x)
    x = np.linspace(a, b, n)

    # Calcula as derivadas em cada ponto de x da partição
    dy_dx = derivative(f, x).df

    # Calcula a os valores a serem integrados
    integrand_values = np.sqrt(1 + dy_dx**2)

    # calcula a integral usando a regra do trapézio
    L = integrate.trapezoid(integrand_values, x)

    print(f"O comprimento do arco de {a} até {b} é: {L}")


def distancia_euclidiana(p1, p2):
    return np.sqrt((p2.x - p1.x) ** 2 + (p2.y - p1.y) ** 2)


def comprimento_distancia_pontos(f, a, b, n):
    # calcula x | f(x)
    x = np.linspace(a, b, n)
    y = f(x)

    pontos_list = []

    # Cria os n pontos (x_i,y_i) com x_i pertencente a x e y_i pertencente a y
    for x_i, y_i in zip(x, y):
        pontos_list.append(Ponto(x=x_i, y=y_i))

    distancia = 0

    # calcula a distância entre os pontos consecutivos e soma a distância total
    for i in range(1, len(pontos_list)):
        p1 = pontos_list[i - 1]
        p2 = pontos_list[i]
        segment_distance = distancia_euclidiana(p1, p2)
        distancia += segment_distance

    print(f"O comprimento do arco de {a} até {b} é: {distancia}")


def f(x):
    return np.sin(x)


def main():
    a = 5
    b = 15
    n = 100

    comprimento_numpy(f, a, b, n)
    comprimento_scipy(f, a, b, n)
    comprimento_distancia_pontos(f, a, b, n)


if __name__ == "__main__":
    main()
