# ⛰️ The Teacher's Guide: What is Gradient Descent?

> **The Core Idea:** Training a model means finding the numbers that make its error as small as possible. **Gradient descent finds them by checking which way is downhill, taking a small step, and repeating.**

---

## 🧒 Level 1: Walking Down a Foggy Mountain

You are on a mountain in thick fog and want to reach the valley. You can't see it, but you can feel the slope under your feet. So you step downhill, feel again, and step again.

- **Your position** = the model's current numbers (weights)
- **Your height** = the error (loss)
- **The slope under your feet** = the gradient
- **Your step size** = the learning rate

---

## 🔍 Level 2: The Maths

We want a line `prediction = w·x + b` that fits our points. The error is the average squared gap:

$$L = \frac{1}{n}\sum (w x_i + b - y_i)^2$$

The chain rule gives the slope for each number we can change:

$$\frac{\partial L}{\partial w} = \frac{2}{n}\sum (w x_i + b - y_i)\,x_i \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum (w x_i + b - y_i)$$

The gradient points **uphill**, so we subtract it:

```
w = w - learning_rate * dw
b = b - learning_rate * db
```

---

## 🎚️ Level 3: The Learning Rate

The demo starts with an error of about 68. After 20 steps:

| Learning rate | Error | What happened |
| :--- | :--- | :--- |
| 0.001 | 44 | Too small: tiny steps, still far away |
| 0.05 | 0.29 | About right |
| 0.3 | 3,900,000,000,000,000 | Too big: every step jumps over the valley and lands higher |

---

## 🏢 Level 4: Where You See It at Work

Neural networks, including LLMs, train with this same loop. The main differences:
- They have millions or billions of weights instead of two.
- **Backpropagation** computes the gradients automatically.
- Each step uses a small batch of data (**SGD**), often with adaptive step sizes (**Adam**).

---

## 🛠️ Level 5: Live Code Demo

```bash
python3 gradient_descent.py
```

## ❓ Common Student Questions

- **Q: Why did it learn 2.94 and 2.19 instead of exactly 3 and 2?**
  **A:** The data is noisy. It found the best line for *these points*, which isn't quite the line that made them.
- **Q: Can it get stuck?**
  **A:** Not here, because this error surface is a single bowl. Neural networks have bumpier surfaces, so the starting point and optimizer matter more.

## 🧪 Try It Yourself
1. Set `noise=0` in `make_data` and train for 2,000 steps. Do you get exactly 3 and 2?
2. Find the largest learning rate that still works.
3. Rewrite `gradients` with NumPy and no loops.
