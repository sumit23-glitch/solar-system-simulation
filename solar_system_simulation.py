import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

plt.style.use("dark_background")

# ===============================
# CONSTANTS
# ===============================
G = 1.0
dt = 0.01
softening = 1e-2  # prevents singularity in close encounters

# ===============================
# BODY DATA
# mass, position, velocity, color, size
# ===============================
bodies = {
    "Sun":      [1000, np.array([0.,0.,0.]), np.array([0.,0.,0.]), "yellow", 16],
    "Mercury":  [0.055, np.array([8.,0.,0.]),  np.array([0.,3.5,0.]), "gray", 4],
    "Venus":    [0.815, np.array([12.,0.,0.]), np.array([0.,2.8,0.]), "orange", 5],
    "Earth":    [1.0,   np.array([16.,0.,0.]), np.array([0.,2.5,0.]), "blue", 6],
    "Mars":     [0.107, np.array([20.,0.,0.]), np.array([0.,2.2,0.]), "red", 5],
    "Jupiter":  [318.,  np.array([28.,0.,0.]), np.array([0.,1.6,0.]), "brown", 9],
    "Saturn":   [95.,   np.array([35.,0.,0.]), np.array([0.,1.3,0.]), "gold", 8],
    "Uranus":   [14.,   np.array([42.,0.,0.]), np.array([0.,1.1,0.]), "cyan", 7],
    "Neptune":  [17.,   np.array([48.,0.,0.]), np.array([0.,1.0,0.]), "blue", 7]
}

names = list(bodies.keys())

# ===============================
# FIGURE SETUP
# ===============================
fig = plt.figure(figsize=(13, 9))
ax = fig.add_subplot(111, projection='3d')

# Remove grid & outer box
ax.grid(False)
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
ax.xaxis.pane.set_visible(False)
ax.yaxis.pane.set_visible(False)
ax.zaxis.pane.set_visible(False)


# ===============================
# PROCEDURAL MILKY WAY
# ===============================
stars = 1500
ax.scatter(np.random.uniform(-120,120,stars),
           np.random.uniform(-120,120,stars),
           np.random.uniform(-120,120,stars),
           color='white',
           s=np.random.uniform(0.2,2.0,stars),
           alpha=0.8)

# ===============================
# VISUAL OBJECTS
# ===============================
points = {}
for name in names:
    mass, pos, vel, color, size = bodies[name]
    points[name], = ax.plot([], [], [], 'o',
                            color=color,
                            markersize=size)

# Center of Mass marker
com_point, = ax.plot([], [], [], 'o',
                     color='white',
                     markersize=5)

# Energy display
energy_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes)

follow_target = "Sun"

# ===============================
# FOLLOW BUTTON
# ===============================
ax_button = plt.axes([0.4, 0.02, 0.2, 0.04])
button = Button(ax_button, "Follow Earth")

def follow(event):
    global follow_target
    follow_target = "Earth"

button.on_clicked(follow)

# ===============================
# ACCELERATION FUNCTION
# ===============================
def compute_accelerations():
    acc = {name: np.zeros(3) for name in names}
    for i in names:
        for j in names:
            if i != j:
                r = bodies[j][1] - bodies[i][1]
                dist = np.linalg.norm(r) + softening
                acc[i] += G * bodies[j][0] * r / dist**3
    return acc

# ===============================
# ENERGY CALCULATION
# ===============================
def compute_energy():
    KE = 0
    PE = 0
    for i in names:
        m, pos, vel, _, _ = bodies[i]
        KE += 0.5 * m * np.dot(vel, vel)
        for j in names:
            if i != j:
                r = np.linalg.norm(bodies[j][1] - pos) + softening
                PE -= 0.5 * G * m * bodies[j][0] / r
    return KE + PE

# ===============================
# CENTER OF MASS
# ===============================
def compute_com():
    total_mass = sum(bodies[n][0] for n in names)
    com = sum(bodies[n][0] * bodies[n][1] for n in names) / total_mass
    return com

# ===============================
# COLLISION DETECTION
# ===============================
def detect_collisions():
    for i in names:
        for j in names:
            if i != j:
                dist = np.linalg.norm(bodies[i][1] - bodies[j][1])
                if dist < 1.0:
                    print(f"Collision detected between {i} and {j}")

# ===============================
# UPDATE LOOP
# ===============================
def update(frame):

    acc = compute_accelerations()

    for name in names:
        m, pos, vel, color, size = bodies[name]
        vel += acc[name] * dt
        pos += vel * dt
        bodies[name][1] = pos
        bodies[name][2] = vel
        points[name].set_data_3d([pos[0]], [pos[1]], [pos[2]])

    # Center of Mass
    com = compute_com()
    com_point.set_data_3d([com[0]], [com[1]], [com[2]])

    # Energy
    total_energy = compute_energy()
    energy_text.set_text(f"Total Energy: {total_energy:.3f}")

    # Collision detection
    detect_collisions()

    # Follow mode
    target = bodies[follow_target][1]
    ax.set_xlim(target[0]-60, target[0]+60)
    ax.set_ylim(target[1]-60, target[1]+60)
    ax.set_zlim(-60,60)

    return list(points.values()) + [com_point, energy_text]

# Removed warning with cache_frame_data=False
ani = FuncAnimation(fig, update, interval=20, cache_frame_data=False)

plt.show()