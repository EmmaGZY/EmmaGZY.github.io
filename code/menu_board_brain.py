"""
Menu Board Brain
A small neural network, built from scratch with NumPy, that decides which promo
a drive-thru menu board should show based on the time of day, the weather,
how busy the drive-thru is, and whether it's a weekend.

The data is synthetic (generated to follow realistic patterns). The restaurant,
"Corner Grill," is fictional.

Author: Emma Gao, MS in Artificial Intelligence, Indiana Wesleyan University
Built with help from Claude (Anthropic).
"""

import numpy as np

PROMOS = ["Breakfast Combo", "Value Meal", "Iced Drinks", "Hot Coffee & Pie"]


# ---------------------------------------------------------------------------
# 1. Create the data: "drive-thru moments" and the promo that worked best
# ---------------------------------------------------------------------------
def best_promo(hour, temp_f, cars, weekend, store="main"):
    """The pattern hidden in the data. The network never sees these rules;
    it has to discover them from examples."""
    if store == "main":
        breakfast_ends = 11.0 if weekend else 10.5
        busy_line = 9
    else:  # campus store: students eat breakfast late and lines run longer
        breakfast_ends = 12.0
        busy_line = 6
    if hour < breakfast_ends:
        return 0  # Breakfast Combo
    if cars >= busy_line:
        return 1  # Value Meal: fast to make, keeps the line moving
    if temp_f >= 75:
        return 2  # Iced Drinks
    return 3      # Hot Coffee & Pie


def make_moments(n, store="main", seed=0, noise=0.05):
    rng = np.random.default_rng(seed)
    hour = rng.uniform(5, 24, n)                       # store open 5 a.m. to midnight
    temp = rng.uniform(20, 98, n)                      # degrees Fahrenheit
    weekend = (rng.random(n) < 2 / 7).astype(float)
    rush = (3 + 3 * np.exp(-((hour - 8) ** 2) / 1.5)   # morning rush
              + 7 * np.exp(-((hour - 12) ** 2) / 2)    # lunch rush
              + 6 * np.exp(-((hour - 18) ** 2) / 2))   # dinner rush
    if store == "campus":
        rush *= 1.25
    cars = np.clip(np.round(rush + rng.normal(0, 2, n)), 0, 15)
    y = np.array([best_promo(h, t, c, w, store) for h, t, c, w in zip(hour, temp, cars, weekend)])
    flip = rng.random(n) < noise                       # real data is messy: 5% of labels are random
    y[flip] = rng.integers(0, 4, flip.sum())
    return np.column_stack([hour, temp, cars, weekend]), y


# ---------------------------------------------------------------------------
# 2. Turn clues into numbers the network can use
# ---------------------------------------------------------------------------
def encode(X):
    hour, temp, cars, weekend = X.T
    angle = 2 * np.pi * hour / 24                      # 11 p.m. and 1 a.m. are close, so hour goes on a circle
    return np.column_stack([
        np.sin(angle), np.cos(angle),
        (temp - 59) / 23,                              # scale so every input is on a similar range
        (cars - 6) / 4,
        weekend,
    ])


# ---------------------------------------------------------------------------
# 3. The network: 5 inputs -> 8 hidden neurons -> 4 promos
# ---------------------------------------------------------------------------
class MenuBoardBrain:
    def __init__(self, n_in=5, n_hidden=8, n_out=4, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1 / n_in), (n_in, n_hidden))
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, n_out))
        self.b2 = np.zeros(n_out)
        self.params = [self.W1, self.b1, self.W2, self.b2]
        self.m = [np.zeros_like(p) for p in self.params]   # Adam optimizer memory
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, Z):
        """Forward pass: clues flow through the layers to a probability per promo."""
        self.Z = Z
        self.H = np.tanh(Z @ self.W1 + self.b1)          # hidden layer: simple signals
        logits = self.H @ self.W2 + self.b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        self.P = e / e.sum(axis=1, keepdims=True)        # softmax: probabilities that add up to 1
        return self.P

    def loss(self, P, y):
        """Cross-entropy: how surprised the network was by the right answer."""
        return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-9))

    def backward(self, y, lr=0.01):
        """Backpropagation: work out how much each weight caused the error, then nudge it."""
        n = len(y)
        dlogits = self.P.copy()
        dlogits[np.arange(n), y] -= 1
        dlogits /= n
        dW2 = self.H.T @ dlogits
        db2 = dlogits.sum(axis=0)
        dH = dlogits @ self.W2.T * (1 - self.H ** 2)     # tanh derivative
        dW1 = self.Z.T @ dH
        db1 = dH.sum(axis=0)
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, [dW1, db1, dW2, db2])):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def fit(self, Z, y, epochs=60, batch=32, lr=0.01, seed=0):
        rng = np.random.default_rng(seed)
        history = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch):
                idx = order[start:start + batch]
                self.forward(Z[idx])
                self.backward(y[idx], lr)
            history.append(self.loss(self.forward(Z), y))
        return history

    def accuracy(self, Z, y):
        return (self.forward(Z).argmax(axis=1) == y).mean()


# ---------------------------------------------------------------------------
# 4. Train, test, and check what happens at a new store
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train = make_moments(1200, "main", seed=1)
    X_test, y_test = make_moments(400, "main", seed=2)
    Z_train, Z_test = encode(X_train), encode(X_test)

    brain = MenuBoardBrain()
    most_common = np.bincount(y_train).argmax()
    print(f"Baseline (always show {PROMOS[most_common]}): test accuracy {(y_test == most_common).mean():.0%}")
    history = brain.fit(Z_train, y_train, epochs=60)
    print(f"Loss: {history[0]:.2f} after epoch 1 -> {history[-1]:.2f} after epoch 60")
    print(f"Main Street store: train accuracy {brain.accuracy(Z_train, y_train):.0%}, "
          f"test accuracy {brain.accuracy(Z_test, y_test):.0%}")

    # A new store near a university: breakfast runs until noon, lines are longer
    X_campus_new, y_campus_new = make_moments(600, "campus", seed=3)
    X_campus_test, y_campus_test = make_moments(400, "campus", seed=4)
    Z_campus_new, Z_campus_test = encode(X_campus_new), encode(X_campus_test)
    print(f"Campus store, same model: test accuracy {brain.accuracy(Z_campus_test, y_campus_test):.0%}")

    brain.fit(Z_campus_new, y_campus_new, epochs=40, seed=5)
    print(f"Campus store, after retraining on campus data: "
          f"test accuracy {brain.accuracy(Z_campus_test, y_campus_test):.0%}")

    # Try one moment
    moment = np.array([[17.5, 88, 4, 0]])  # 5:30 p.m., 88 degrees, 4 cars, weekday
    p = brain.forward(encode(moment))[0]
    print("Campus model, 5:30 p.m., 88°F, 4 cars:", {PROMOS[i]: f"{p[i]:.0%}" for i in range(4)})
