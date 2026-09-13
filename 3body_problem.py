import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.integrate import odeint

G = 1  # gravitational constant depends on the units remember
n = 3

rng = np.random.default_rng()  # Fresh randomness from the OS on each run.
r = rng.uniform(-1.0, 1.0, size=(n, 3))
v = rng.normal(0.0, 0.2, size=(n, 3))
m = np.ones(n)

#3B - stable figure 8 orbit validation
# Uncomment to use the supplied planar ICs (body order: center, left, right).

#r, v = np.array([[0, 0, 0], [-0.97000436, 0.24308753, 0], [0.97000436, -0.24308753, 0]]), np.array([[-0.93240737, -0.86473146, 0], [0.46620369, 0.43236573, 0], [0.46620369, 0.43236573, 0]])

#2d body stable orbit validation
#Uncheck

# m = np.array([1000, 1.0]) #set one mass larger
# r = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]) # main mass in origign
# # based on circular stability -> centripedal = gravity to set normal IC for perfect circular
# vperp = (G*m[0])**0.5
# v = np.array([[0.0, 0.0, 0.0], [0.0, vperp - 0.5*vperp, 0.0]]) 


# Start in the center-of-mass frame with zero total momentum so that system remains in place 
r -= np.average(r, axis=0, weights=m)
v -= np.average(v, axis=0, weights=m)

def f(i, j, positions):  # Force on body i due to body j; shape (3,).
    displacement = positions[j] - positions[i]
    return G * m[i] * m[j] * displacement / np.linalg.norm(displacement)**3


def sum_forces(i, positions):
    f_sum = np.zeros(3)
    for j in range(n):
        if j != i:
            f_sum += f(i, j, positions)
    return f_sum


def RHS(i, positions, velocities):
    return np.hstack((velocities[i], sum_forces(i, positions) / m[i]))


def stack_RHS(positions, velocities):  # Flat shape (18,) for odeint.
    RHS_values = np.zeros(6 * n)
    for i in range(n):
        RHS_values[6*i:6*i+6] = RHS(i, positions, velocities)
    return RHS_values


def func(x, t):
    state = x.reshape(n, 6)
    return stack_RHS(state[:, :3], state[:, 3:])



def animate_trajectories(positions, times):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.set(xlabel="x", ylabel="y", zlabel="z", title="Three-body trajectories")

    # Fixed, equally scaled axes keep the view steady throughout the animation.
    lower = positions.min(axis=(0, 1))
    upper = positions.max(axis=(0, 1))
    center = (lower + upper) / 2
    radius = max(float((upper - lower).max()) * 0.55, 0.1)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(center[2] - radius, center[2] + radius)
    ax.set_box_aspect((1, 1, 1))

    trails = []
    dots = []
    for i in range(positions.shape[1]):
        trail, = ax.plot([], [], [], lw=1.2, label=f"Body {i + 1}")
        dot, = ax.plot([], [], [], "o", color=trail.get_color(), markersize=6)
        trails.append(trail)
        dots.append(dot)
    ax.legend()
    time_label = ax.text2D(0.03, 0.95, "", transform=ax.transAxes)

    def update(frame):
        for i, (trail, dot) in enumerate(zip(trails, dots)):
            trail.set_data_3d(*positions[:frame + 1, i].T)
            dot.set_data_3d(*positions[frame:frame + 1, i].T)
        time_label.set_text(f"t = {times[frame]:.2f}")
        return [*trails, *dots, time_label]

    animation = FuncAnimation(
        fig, update, frames=len(times), interval=20, blit=False,
        repeat=True, repeat_delay=1000,
    )
    return fig, animation


# Each body's state is [rx, ry, rz, vx, vy, vz].
IC = np.hstack((r, v)).ravel()
t = np.linspace(0.0, 10.0, 1001)  # Dimensionless time, consistent with G = 1.

if __name__ == "__main__":
    sol = odeint(func, IC, t, rtol=1e-9, atol=1e-11, mxstep=5000)
    positions = sol.reshape(-1, n, 6)[:, :, :3]
    velocities = sol.reshape(-1, n, 6)[:, :, 3:]
    rx = positions[:, 0, 0]  # First body's trajectory.
    ry = positions[:, 0, 1]
    rz = positions[:, 0, 2]

    fig, animation = animate_trajectories(positions, t)
    plt.show()
