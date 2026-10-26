
import numpy as np

# Fixed reservoir: two neurons
W_res = np.array([[0., 0.],
                  [1., 0.]])
W_in = np.array([1., 0.])

def reservoir(inputs):
    x = np.zeros(2)
    states = []
    for u in inputs:
        x = W_res @ x + W_in * u
        states.append(x.copy())
    return np.array(states)

# Train on a binary sequence
rng = np.random.default_rng(42)
train = rng.integers(0, 2, size=100)
X = reservoir(train)
Y = np.r_[0, train[:-1]]

# Train only the readout
W_out = np.linalg.lstsq(X, Y, rcond=None)[0]

# Test on unseen sequence
test = np.array([1, 0, 1, 1, 0])
X_test = reservoir(test)
pred = X_test @ W_out

print("Learned readout:", W_out.round(3))
print("Prediction:", pred.round(3))
print("Expected:", np.r_[0, test[:-1]])
