from math import * 
import numpy as np
import random


A = [0,0]
B = [1/2, 3**0.5/2]
C = [1,0]

N = 10000000 #number of points and resolution of fractal
V = np.zeros((N, 2))

def init():
    x = np.random.uniform(0,1)
    if x <= 1/2:
        y = np.random.uniform(0, 3**0.5*x)
    if x > 1/2: 
        y = np.random.uniform(0, 3**0.5 - 3**0.5*x)
    return np.array([x, y])

def montecarlostep(xi):
    X = np.array(random.choice([A, B, C]))
    r = X - xi
    v = xi + 1/2 * r
    return v



def plot(V): 
    import matplotlib.pyplot as plt

    triangle = np.array([A, B, C, A])
    fig, ax = plt.subplots()
    ax.plot(triangle[:, 0], triangle[:, 1], color='black')
    ax.scatter(V[:, 0], V[:, 1], s=0.33, linewidths=0)
    ax.set_aspect('equal', adjustable='box')
    plt.show()


xi = init()
for i in range(N): 
    if i == 0:
        v = xi
    v = montecarlostep(v)
    V[i, :] = v 

#print(V)
plot(V)
