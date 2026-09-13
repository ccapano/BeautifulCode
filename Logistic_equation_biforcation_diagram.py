import matplotlib.pyplot as plt
import numpy as np


def logistic_dynamics(P0, r, n, m):
    """Generate and return the last m iterations of the logistic map.

    Args:
        P0 (float): initial value
        r (float): parameter
        n (int): number of iterations
        m (int): number of final iterations to return

    Returns:
        array or list of final m P values
    """
    # your code here
    # pre-allocation
    x = np.zeros(n)
    x[0] = P0

    for i in range(n - 1):
        x[i + 1] = r * x[i] * (1 - x[i])

    return x[(n - m):]


def plot_bifurcation(r_values, P0, n, m):
    """
    Plot the bifurcation diagram for the logistic map.

    Parameters:
        r_values (array-like): An array of r values to iterate over.
        P0 (float): The initial population size.
        n (int): The total number of iterations per r value.
        last (int): The number of iterations to plot to show long-term behavior.
    """
    # Initialize the array to hold the data points to plot
    r_points = []  # this be a list of r values corresponding to the P_points
    P_points = []  # this will be a list of P values corresponding to the r_points

    # Loop over the r values
    for r in r_values:
        # obtain the last m iterations of the logistic map for a given r
        P = logistic_dynamics(P0, r, n, m)

        r_points.extend([r] * m)  # add r to the r_points list "m" times
        P_points.extend(P)

    # Plot the bifurcation diagram
    plt.figure(figsize=(12, 9))
    plt.plot(r_points, P_points, ',k', alpha=0.25)
    plt.title("Bifurcation Diagram")
    plt.xlabel('r')
    plt.ylabel('Population')
    plt.show()

r_values = np.linspace(2.6, 4.1, 4000)
plot_bifurcation(r_values, P0=0.1, n=300, m=100)
