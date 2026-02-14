import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

# Assume no magnus effect and no spin
# for a projectile launched at speed V0 and launch angle 0
# in the presence of aerodynamic drag and a constant wind vector,
# predict the trajectory and optimise the angle of throw for max horizontal range
# explore how that theta changes when you change drag, wind

g = 9.81
drag_coff = 0.47 # Drag Coefficient for sphere falling through air
D = 1.225 # Density of air
M = 60 # Mass of the falling sphere
A = 1 # Area of Sphere
wind_v = 8 # wind speed
init_angle_deg = 30
init_angle = math.radians(init_angle_deg)
init_v0 = 100
px0 = 0
py0 = 0
T_SPAN = [0, 20]

# Returns the initial state of the object
def init_state(angle, v0, x, y, vw):
    init_vx = v0 * math.cos(angle) - vw # Relative velocity
    init_vy = v0 * math.sin(angle)
    return [x, y, init_vx, init_vy]


# Solve Ordinary Differential Equation to find x and y positions
def projectile(t, state):
    x, y, vx, vy = state
    resultant_v = math.sqrt(vx**2 + vy**2)
    dxdt = vx
    dydt = vy
    dvxdt = - (0.5 * drag_coff * D * A * vx * resultant_v) / M
    dvydt = -g - (0.5 * drag_coff * D * A * vy * resultant_v) / M
    return [dxdt, dydt, dvxdt, dvydt]


# Check if the object hit the ground at y = 0
def hit_ground(t, state):
    x, y, vx, vy = state
    return y

hit_ground.terminal = True
hit_ground.direction = -1


# Call the projectile function and return x and y positions
def solve_eqn(angle, v0, vw):
    sol = solve_ivp(projectile, T_SPAN, init_state(angle, v0, px0, py0, vw), max_step=0.01, events=hit_ground)
    x = sol.y[0]
    y = sol.y[1]
    return [x, y]


# Call the projectile function and return the horizontal range
def cal_range(angle, v0, vw):
    sol = solve_eqn(angle, v0, vw)
    x_pos_list = sol[0]
    return x_pos_list[-1]


# Optimise the angle for max horizontal range
def optimise_angle(v0, vw):
    result = minimize_scalar(
        lambda theta: -cal_range(theta, v0, vw),
        bounds=(math.radians(20), math.radians(80)),
        method='bounded'
    )

    return result.x


# Find x and y positions for default initial conditions
default_sol = solve_eqn(init_angle, init_v0, wind_v)
x_pos = default_sol[0]
y_pos = default_sol[1]

default_optimum_angle = optimise_angle(init_v0, wind_v) # for initial velocity
default_optimum_sol = solve_eqn(default_optimum_angle, init_v0, wind_v)
optimum_x_pos = default_optimum_sol[0]
optimum_y_pos = default_optimum_sol[1]

# Plot the x and y positions for default and optimised angle of throw
fig, ax = plt.subplots()
plt.subplots_adjust(bottom=0.3)
plt.grid(True)

line1, = ax.plot(x_pos, y_pos, label='Normal Angle of Throw')
line2, = ax.plot(optimum_x_pos, optimum_y_pos, label='Optimised Angle of Throw')
ax.set_xlabel('x position')
ax.set_ylabel('y position')
ax.set_xlim(0, 400)
ax.set_ylim(0, 250)

ax.legend()

#Create slider axes
ax_v0 = plt.axes((0.2, 0.15, 0.6, 0.03))
ax_angle = plt.axes((0.2, 0.1, 0.6, 0.03))
ax_wind = plt.axes((0.2, 0.05, 0.6, 0.03))

#Create sliders to change initial velocity and angle of throw
slider_angle = Slider(ax=ax_angle, label='Angle of Throw', valmin=20, valmax=80, valinit=init_angle_deg)
slider_v0 = Slider(ax=ax_v0, label='Initial Velocity', valmin=50, valmax=150, valinit=init_v0)
slider_wind = Slider(ax=ax_wind, label='Wind Speed', valmin=0, valmax=10, valinit=wind_v)


# Update the graph with new initial velocity, angle of throw and wind speed
def update(val):
    angle = math.radians(slider_angle.val)
    v0 = slider_v0.val
    vw = slider_wind.val

    #Calculate new x and y position
    new_sol = solve_eqn(angle, v0, vw)
    new_x_pos = new_sol[0]
    new_y_pos = new_sol[1]

    line1.set_data(new_x_pos, new_y_pos)

    #Optimise the angle for max horizontal range
    optimum_angle = optimise_angle(slider_v0.val, slider_wind.val)
    new_optimum_sol = solve_eqn(optimum_angle, slider_v0.val, slider_wind.val)

    line2.set_data(new_optimum_sol[0], new_optimum_sol[1])

    fig.canvas.draw_idle()


# Call the update function when the sliders are moved
slider_angle.on_changed(update)
slider_v0.on_changed(update)
slider_wind.on_changed(update)


plt.show()