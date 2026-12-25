"""Fit a straight line with gradient descent, in pure Python.

We hide the line y = 3x + 2 inside noisy data, then recover 3 and 2 by repeatedly
stepping downhill on the error.
"""

import random


def make_data(n=50, slope=3.0, intercept=2.0, noise=0.5, seed=42):
    """Create noisy points around a known line."""
    rng = random.Random(seed)
    xs = [rng.uniform(0, 4) for _ in range(n)]
    ys = [slope * x + intercept + rng.gauss(0, noise) for x in xs]
    return xs, ys


def mean_squared_error(xs, ys, w, b):
    """Average squared gap between the prediction w*x + b and the truth."""
    return sum((w * x + b - y) ** 2 for x, y in zip(xs, ys)) / len(xs)


def gradients(xs, ys, w, b):
    """Slope of the error with respect to w and b (the chain rule, by hand)."""
    n = len(xs)
    errors = [w * x + b - y for x, y in zip(xs, ys)]
    dw = 2 / n * sum(e * x for e, x in zip(errors, xs))
    db = 2 / n * sum(errors)
    return dw, db


def train(xs, ys, learning_rate=0.05, steps=500):
    """Start at w = b = 0 and step against the gradient. Returns w, b, loss history."""
    w = b = 0.0
    history = [mean_squared_error(xs, ys, w, b)]
    for _ in range(steps):
        dw, db = gradients(xs, ys, w, b)
        w -= learning_rate * dw
        b -= learning_rate * db
        history.append(mean_squared_error(xs, ys, w, b))
    return w, b, history


def main():
    xs, ys = make_data()
    w, b, history = train(xs, ys)
    print("True line:    y = 3.00x + 2.00")
    print(f"Learned line: y = {w:.2f}x + {b:.2f}\n")
    for step in (0, 1, 10, 100, 500):
        print(f"  step {step:>3}: error = {history[step]:.4f}")

    print("\nThe learning rate decides everything (error after 20 steps):")
    for rate in (0.001, 0.05, 0.3):
        print(f"  rate {rate:<5}: {train(xs, ys, rate, 20)[2][-1]:.4g}")


if __name__ == "__main__":
    main()
