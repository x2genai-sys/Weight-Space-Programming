
import numpy as np
from wsp.write_tasks import evaluate

# Circle approximation using 12 ReLU half-plane detectors
n = 12
radius = np.sqrt(0.5)
threshold = radius * np.cos(np.pi / n)

theta = np.arange(n) * 2 * np.pi / n

W1 = np.column_stack([
    np.cos(theta),
    np.sin(theta)
])

b1 = np.full(n, -threshold)

W2 = -20.0 * np.ones((1, n))
b2 = np.array([0.01])

state = {
    "W1": W1,
    "b1": b1,
    "W2": W2,
    "b2": b2
}

print("Architecture:", W1.shape, W2.shape)
print("Reference evaluation:")
print(evaluate("circle2d", state))
