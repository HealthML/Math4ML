---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.7
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---
# Continuous-time flows and flow matching

A normalizing flow is a composition of a few carefully designed layers. In this section we let the number of layers go to infinity while each layer changes its input less and less. In the limit, the flow is described by a differential equation, the restrictions on the architecture disappear, and the determinant is replaced by a trace. And there is a way to train such a model that needs neither of them: **flow matching** reduces the training to least-squares regression.

## From layers to time

Functions of the form $\mathbf{x} \mapsto \mathbf{x} + h\,v(\mathbf{x})$ with a small number $h$ have appeared several times in this book: as the step of {doc}`gradient descent <../chapter_calculus/gradient_descent_ridge>`, where $v = -\nabla f$, and as the residual layers at the end of the section on {doc}`normalizing flows <normalizing_flows>`. Let us compose $K$ of them with $h = \frac{1}{K}$, and let the function $v$ depend on the position $t_i = i h$ of the layer:

$$
\mathbf{x}_{i+1} = \mathbf{x}_i + h\,v(\mathbf{x}_i, t_i), \qquad i = 0, \dots, K-1 .
$$

For $K \to \infty$, the sequence $\mathbf{x}_0, \mathbf{x}_1, \dots$ becomes a curve $\mathbf{x}(t)$, $0 \leq t \leq 1$, that solves the **ordinary differential equation**

$$
\frac{\operatorname{d}\mathbf{x}}{\operatorname{d}t}(t) = v(\mathbf{x}(t), t) .
$$

The function $v : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ is a **velocity field**. It tells a particle that is at the position $\mathbf{x}$ at time $t$ in which direction and how fast to move, and $\mathbf{x}(t)$ is the trajectory of the particle. Read in the other direction, the layers are a numerical method for solving the differential equation, **Euler's method** with step size $h$. Its error at $t = 1$ is proportional to $h$.

A classical theorem, named after Picard and Lindelöf, guarantees that this is well defined. Suppose that $v$ is continuous and that there is a constant $L$ with $\|v(\mathbf{x}, t) - v(\mathbf{y}, t)\|_2 \leq L\,\|\mathbf{x} - \mathbf{y}\|_2$ for all $\mathbf{x}$, $\mathbf{y}$ and $t$. Then for every starting point $\mathbf{x}(0)$ there is exactly one solution. Neural networks with the usual activation functions satisfy the condition. The theorem has a consequence that matters to us: two trajectories never meet. Otherwise, there would be two solutions through the point where they meet. So the **flow map** $\psi_t$, which sends $\mathbf{x}(0)$ to $\mathbf{x}(t)$, is invertible. We invert it by following the trajectory backwards in time.

Compare this with the coupling layers, where the architecture had to guarantee that each layer is invertible. Here, *every* network $v_{\boldsymbol{\theta}}(\mathbf{x}, t)$ defines an invertible map. As a generative model, we draw $\mathbf{x}(0)$ from the standard normal distribution and return $\mathbf{x}(1) = \psi_1(\mathbf{x}(0))$. In the notation of the section on normalizing flows, $g = \psi_1$ generates and $f = \psi_1^{-1}$ normalizes.

## How the density moves

Let $p_t$ be the density of $\mathbf{x}(t)$. How does it change with time? We answer this first in one dimension, with an argument about the conservation of probability mass. The mass in an interval $[a, b]$ can only change because particles cross its ends. At the point $b$, there are $p_t(b)$ particles per unit length and they move with the velocity $v(b, t)$, so mass leaves the interval at the rate $p_t(b)\,v(b, t)$, or enters it if the velocity is negative. With the same reasoning at $a$,

$$
\frac{\operatorname{d}}{\operatorname{d}t}\int_a^b p_t(x)\operatorname{d}{x} = p_t(a)\,v(a, t) - p_t(b)\,v(b, t) = -\int_a^b \frac{\partial}{\partial x}\big(p_t(x)\,v(x, t)\big)\operatorname{d}{x} .
$$

This holds for every interval, so the integrands on both sides must agree: $\frac{\partial p_t}{\partial t} = -\frac{\partial}{\partial x}(p_t\,v)$. In $d$ dimensions, the derivative with respect to $x$ becomes the **divergence** $\operatorname{div} u = \sum_{i=1}^d \frac{\partial u_i}{\partial x_i}$ of a vector-valued function $u$, which is the {doc}`trace <../chapter_decompositions/trace>` of its Jacobian. The result is the **continuity equation**

$$
\frac{\partial p_t}{\partial t}(\mathbf{x}) + \operatorname{div}\big(p_t\,v\big)(\mathbf{x}, t) = 0 .
$$

It states the principle behind the {prf:ref}`change of variables formula <thm-change-of-variables>`, that probability mass is neither created nor destroyed, for a map that changes continuously. The formula itself has the following continuous counterpart.

:::{prf:proposition} Log-density along a trajectory
:label: prop-log-density-along-trajectory
:nonumber:

Let $\mathbf{x}(t)$ be a solution of $\frac{\operatorname{d}\mathbf{x}}{\operatorname{d}t} = v(\mathbf{x}, t)$ and $p_t$ the density of $\mathbf{x}(t)$ for $\mathbf{x}(0) \sim p_0$. Then

$$
\frac{\operatorname{d}}{\operatorname{d}t}\log p_t(\mathbf{x}(t)) = -\operatorname{div} v(\mathbf{x}(t), t),
$$

and therefore

$$
\log p_1(\mathbf{x}(1)) = \log p_0(\mathbf{x}(0)) - \int_0^1 \operatorname{div} v(\mathbf{x}(t), t)\operatorname{d}{t} .
$$
:::

:::{prf:proof}
We calculate formally. Over a short time $h$, the flow moves a point $\mathbf{x}$ to $\mathbf{x} + h\,v(\mathbf{x}, t)$, up to terms of order $h^2$. The Jacobian of this map is $\mathbf{I} + h\,\mathbf{J}_v$, and its determinant is $1 + h\operatorname{tr}(\mathbf{J}_v)$, again up to terms of order $h^2$, by the {prf:ref}`first-order expansion of the determinant <prop-det-identity-perturbation>`. The change of variables formula gives

$$
\begin{aligned}
\log p_{t+h}(\mathbf{x}(t + h)) &= \log p_t(\mathbf{x}(t)) - \log\big(1 + h\operatorname{tr}(\mathbf{J}_v)\big) \\
&= \log p_t(\mathbf{x}(t)) - h\operatorname{tr}(\mathbf{J}_v) ,
\end{aligned}
$$

up to terms of order $h^2$. We subtract $\log p_t(\mathbf{x}(t))$, divide by $h$ and let $h \to 0$. Integrating the result from $0$ to $1$ gives the second statement.
:::

The sum of the log-determinants of the layers has become an integral over a trace. Where the velocity field spreads the particles, the divergence is positive and the density decreases. A flow that is defined by a network $v_{\boldsymbol{\theta}}$ and evaluated in this way is called a *continuous normalizing flow*. A trace is much cheaper than a determinant, and in high dimensions it can be {prf:ref}`estimated with random vectors <prop-hutchinson>`.

The simplest example is a linear velocity field $v(\mathbf{x}) = \mathbf{A}\mathbf{x}$ with a symmetric matrix $\mathbf{A}$. Its divergence is $\operatorname{tr}(\mathbf{A})$ everywhere, so by the proposition the flow map $\psi_1$ changes every log-density by $-\operatorname{tr}(\mathbf{A})$. On the other hand, the solution of the differential equation is $\mathbf{x}(t) = e^{t\mathbf{A}}\mathbf{x}(0)$ with the {doc}`matrix exponential <../chapter_decompositions/symmetric_matrices>`. The flow map is linear with the {prf:ref}`determinant <prop-det-exp-trace>` $\det(e^{\mathbf{A}}) = e^{\operatorname{tr}(\mathbf{A})}$, and the two calculations agree. The Euler steps show how the exponential arises: $K$ layers multiply by $(\mathbf{I} + \frac{1}{K}\mathbf{A})^K$.

```{code-cell} ipython3
import numpy as np
from scipy.linalg import expm

A = np.array([[0.2, 0.5],
              [0.5, -0.7]])
x0 = np.array([1.0, 2.0])

print(" layers   distance of x(1) to exp(A) x(0)   determinant of the map")
for K in [1, 10, 100, 1000]:
    layers = np.linalg.matrix_power(np.eye(2) + A / K, K)   # K Euler steps
    distance = np.linalg.norm(layers @ x0 - expm(A) @ x0)
    print(f"{K:7d} {distance:22.5f} {np.linalg.det(layers):30.5f}")
print(f"  limit {0:22.5f} {np.exp(np.trace(A)):30.5f}")
```

## Flow matching

A continuous normalizing flow can be trained by maximum likelihood: the proposition gives the log-likelihood of a data point if we follow its trajectory backwards from $t = 1$ to $t = 0$. But then every step of the training has to solve a differential equation and to differentiate through the solution. Flow matching avoids this. Instead of asking the flow to maximize the likelihood, we first decide along which path of densities $p_t$ the noise should turn into the data, and then learn a velocity field that follows this path.

**The path.** Draw a noise vector $\mathbf{X}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and, independently, a data point $\mathbf{X}_1$, and connect them by a straight line:

$$
\mathbf{X}_t = (1 - t)\,\mathbf{X}_0 + t\,\mathbf{X}_1, \qquad 0 \leq t \leq 1 .
$$

We define $p_t$ as the density of $\mathbf{X}_t$. Then $p_0$ is the density of the noise and $p_1$ that of the data. Sampling from any $p_t$ is easy, as long as we have data.

**The velocity field.** Every pair moves along its line with the constant velocity $\mathbf{X}_1 - \mathbf{X}_0$. These lines are not the trajectories of a flow, because the lines of different pairs cross, and trajectories never do. At a point $\mathbf{x}$ and a time $t$, there are many lines passing through with different velocities. The remedy is to take their average,

$$
v(\mathbf{x}, t) = \mathbb{E}\big[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}\big] .
$$

:::{prf:theorem} The average velocity transports the densities
:label: thm-flow-matching
:nonumber:

The densities $p_t$ of $\mathbf{X}_t = (1 - t)\,\mathbf{X}_0 + t\,\mathbf{X}_1$ and the velocity field $v(\mathbf{x}, t) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$ satisfy the continuity equation.
:::

:::{prf:proof}
We calculate formally and in one dimension. Let $\varphi$ be a smooth function that vanishes outside a bounded interval. We compute the derivative of $\mathbb{E}[\varphi(X_t)]$ with respect to $t$ in two ways. On the one hand, $\mathbb{E}[\varphi(X_t)] = \int \varphi(x)\,p_t(x)\operatorname{d}{x}$, so the derivative is $\int \varphi(x)\,\frac{\partial p_t}{\partial t}(x)\operatorname{d}{x}$. On the other hand, by the chain rule, by the {prf:ref}`rules for conditional expectations <prop-conditional-expectation-rules>` and by integration by parts,

$$
\begin{aligned}
\frac{\operatorname{d}}{\operatorname{d}t}\mathbb{E}[\varphi(X_t)]
&= \mathbb{E}\big[\varphi'(X_t)\,(X_1 - X_0)\big]
= \mathbb{E}\big[\varphi'(X_t)\,v(X_t, t)\big] \\
&= \int \varphi'(x)\,v(x, t)\,p_t(x)\operatorname{d}{x}
= -\int \varphi(x)\,\frac{\partial}{\partial x}\big(p_t(x)\,v(x, t)\big)\operatorname{d}{x} .
\end{aligned}
$$

Both expressions agree for every $\varphi$, which is only possible if $\frac{\partial p_t}{\partial t} = -\frac{\partial}{\partial x}(p_t\,v)$.
:::

Under conditions that we do not discuss, the continuity equation and the density at time $0$ determine the densities at all later times. Particles that start with the density $p_0$ and follow $v$ then have the density $p_t$ at every time $t$, and at $t = 1$ they are distributed like the data. The flow connects noise and data in a different way than the lines did, without crossings, but it produces the same distribution at every time.

**The regression.** We cannot compute $v$, since the conditional expectation involves the unknown distribution of the data. But we know how to learn a conditional expectation from samples. By the {prf:ref}`theorem on the best predictor <thm-best-predictor>`, applied to every component, it is the function that minimizes the mean squared error. So we fit a network $v_{\boldsymbol{\theta}}$ by minimizing

$$
L(\boldsymbol{\theta}) = \mathbb{E}\Big[\big\|v_{\boldsymbol{\theta}}(\mathbf{X}_t, t) - (\mathbf{X}_1 - \mathbf{X}_0)\big\|_2^2\Big] ,
$$

where the expectation is over a uniformly distributed time $t$, the noise $\mathbf{X}_0$ and the data point $\mathbf{X}_1$. This is the whole method. A training step draws a batch of data points, noise vectors and times, computes the points $\mathbf{X}_t$ and takes a gradient step on the squared error. No differential equation is solved, and no determinant or trace is computed.

The same theorem says that $L(\boldsymbol{\theta})$ is the mean squared distance between $v_{\boldsymbol{\theta}}$ and $v$ plus a constant, the remaining variance of the velocities of the lines. The loss does not go to zero during training, and its value says little about the quality of the model.

## An example with a known solution

Let the data be one-dimensional and Gaussian, $X_1 \sim \mathcal{N}(m, s^2)$. Then $X_1 - X_0$ and $X_t$ are jointly Gaussian with

$$
\begin{gathered}
\mathbb{E}[X_t] = t\,m, \qquad \operatorname{Var}(X_t) = (1 - t)^2 + t^2 s^2, \\
\operatorname{Cov}(X_1 - X_0, X_t) = t s^2 - (1 - t) ,
\end{gathered}
$$

and the formula for the {doc}`conditional mean of a Gaussian <../chapter_probability/gaussian>` gives the velocity field

$$
v(x, t) = m + \frac{t s^2 - (1 - t)}{(1 - t)^2 + t^2 s^2}\,(x - t\,m) .
$$

Its differential equation has the solution $x(t) = t\,m + \sigma_t\,x(0)$ with $\sigma_t = \sqrt{(1 - t)^2 + t^2 s^2}$, as one checks by differentiating. If $x(0)$ is standard normal, then $x(t) \sim \mathcal{N}(t\,m, \sigma_t^2)$, which is the distribution of $X_t$, as the theorem promises. The figure shows both for $m = 2$ and $s = 0.5$.

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt

m, s = 2.0, 0.5
rng = np.random.default_rng(1)
starts, ends = rng.standard_normal(60), m + s * rng.standard_normal(60)
times = np.linspace(0, 1, 101)
sigma = np.sqrt((1 - times)**2 + times**2 * s**2)

lines = (1 - times)[:, None] * starts + times[:, None] * ends
trajectories = times[:, None] * m + sigma[:, None] * starts

fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
axs[0].plot(times, lines, color="tab:blue", lw=0.7, alpha=0.6)
axs[0].set_title("straight lines between noise and data")
axs[1].plot(times, trajectories, color="tab:orange", lw=0.7, alpha=0.8)
axs[1].set_title("trajectories of the flow with the average velocity")
for ax in axs:
    ax.plot(times, times * m + 2 * sigma, "k--", lw=1)
    ax.plot(times, times * m - 2 * sigma, "k--", lw=1,
            label="mean $\\pm$ two standard deviations of $X_t$")
    ax.set_xlabel("time $t$")
    ax.grid(True, alpha=0.3)
axs[0].set_ylabel("$x$")
axs[0].legend(loc="upper left")
plt.tight_layout()
plt.show()
```

Both pictures have the same distribution at every time, but only the right one is a flow. Its trajectories are curved, although every line on the left is straight. A numerical solution therefore needs several steps:

```{code-cell} ipython3
m, s = 2.0, 0.5

def average_velocity(x, t):
    slope = (t * s**2 - (1 - t)) / ((1 - t)**2 + t**2 * s**2)
    return m + slope * (x - t * m)

x_start = np.random.default_rng(0).standard_normal(100_000)
print(" Euler steps   mean of x(1)   standard deviation of x(1)")
for K in [1, 2, 4, 16, 64, 256]:
    x = x_start.copy()
    for i in range(K):
        x = x + average_velocity(x, i / K) / K
    print(f"{K:12d} {x.mean():14.3f} {x.std():28.3f}")
print(f"       exact {m:14.3f} {s:28.3f}")
```

A single step sends every particle to the mean of the data, because $v(x, 0) = \mathbb{E}[X_1] - x$. With more steps, the standard deviation approaches the correct value.

## Two moons again

Now the data are the two moons, and the velocity field is a network with the three inputs $x_1$, $x_2$ and $t$. The stochastic gradients of the regression remain noisy at the minimum, because the loss is not zero there, so we let the learning rate decrease to zero during the training.

```{code-cell} ipython3
import math
import torch
from torch import nn
from sklearn.datasets import make_moons

def two_moons(n, seed):
    x, _ = make_moons(n_samples=n, noise=0.07, random_state=seed)
    x = (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])
    return torch.tensor(x, dtype=torch.float32)

class Velocity(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, t.expand(len(x), 1)], dim=1))

torch.manual_seed(0)
x_train, x_test = two_moons(4000, seed=0), two_moons(2000, seed=1)
v = Velocity()
steps = 8000
optimizer = torch.optim.Adam(v.parameters(), lr=2e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

for step in range(steps):
    # a batch of data points, noise vectors and times
    x1 = x_train[torch.randint(0, len(x_train), (256,))]
    x0 = torch.randn_like(x1)
    t = torch.rand(len(x1), 1)
    # points on the straight lines, and regression onto their velocities
    xt = (1 - t) * x0 + t * x1
    loss = ((v(xt, t) - (x1 - x0))**2).sum(dim=1).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()
```

To generate data, we draw noise and take Euler steps.

```{code-cell} ipython3
@torch.no_grad()
def sample(n, steps):
    x = torch.randn(n, 2)
    for i in range(steps):
        x = x + v(x, torch.tensor([[i / steps]])) / steps
    return x
```

```{code-cell} ipython3
:tags: [hide-input]

torch.manual_seed(1)
fig, axs = plt.subplots(1, 6, figsize=(15, 2.9))
for ax, steps in zip(axs, [1, 2, 4, 16, 100]):
    samples = sample(2000, steps)
    ax.scatter(samples[:, 0], samples[:, 1], s=2, alpha=0.4)
    ax.set_title(f"{steps} Euler step" + ("s" if steps > 1 else ""))
axs[5].scatter(x_test[:, 0], x_test[:, 1], s=2, alpha=0.4, color="gray")
axs[5].set_title("data")
for ax in axs:
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()
```

As in the example, one step sends all the noise to the mean of the data. A handful of steps gives the rough shape, and with more steps the samples settle on the two arcs.

Although we never used the likelihood for training, the model has one. We follow the trajectory of a data point backwards to $t = 0$ and integrate the divergence on the way. In two dimensions we can compute the divergence exactly, with one pass of automatic differentiation for each component.

```{code-cell} ipython3
def log_density(x, steps=100):
    def velocity_and_divergence(x, t):
        x = x.requires_grad_(True)
        velocity = v(x, t)
        divergence = 0
        for i in range(2):              # the derivative of v_i by x_i
            gradient = torch.autograd.grad(velocity[:, i].sum(), x,
                                           retain_graph=True)[0]
            divergence = divergence + gradient[:, i]
        return velocity.detach(), divergence.detach()

    # from t = 1 back to t = 0 with the midpoint rule
    x, integral, h = x.clone(), torch.zeros(len(x)), 1 / steps
    for i in range(steps):
        t = torch.tensor([[1 - i * h]])
        first, _ = velocity_and_divergence(x, t)
        middle = x - 0.5 * h * first
        velocity, divergence = velocity_and_divergence(middle, t - 0.5 * h)
        x = (x - h * velocity).detach()
        integral = integral + h * divergence
    log_p0 = -0.5 * (x**2).sum(dim=1) - math.log(2 * math.pi)
    return log_p0 - integral

side = torch.linspace(-4, 4, 81)
grid = torch.cartesian_prod(side, side)
total = (log_density(grid).exp().sum() * (side[1] - side[0])**2).item()
nll = -log_density(x_test).mean().item()
print(f"negative log-likelihood per test point: {nll:.2f} nats")
print(f"integral of the density over [-4, 4] x [-4, 4]: {total:.4f}")
```

The density integrates to one, as it must, which is a test of the proposition and of our code. The likelihood is close to that of the coupling flow and of the mixture of Gaussians.

## Outlook

The construction is more general than our presentation. Other paths between noise and data can be used, and noise and data need not be paired independently. The family of **diffusion models**, which was developed before flow matching, leads to closely related models: there, a network learns to remove Gaussian noise from data, and for a Gaussian path this task, the velocity field and the gradient $\nabla\log p_t$ of the log-density can be converted into one another. Since $\mathbf{X}_0 = (\mathbf{X}_t - t\,\mathbf{X}_1) / (1 - t)$, our velocity field can be written as

$$
v(\mathbf{x}, t) = \frac{\mathbb{E}[\mathbf{X}_1 \mid \mathbf{X}_t = \mathbf{x}] - \mathbf{x}}{1 - t} ,
$$

so it points from $\mathbf{x}$ to the best guess of the data point, given what is visible through the noise at time $t$.

If the network receives a further input, such as the class of an image or a description in words, it learns a velocity field for each value of this input, and the model generates data to order. Large models of this kind are behind many current generators of images, video and audio.

## Summary

* A composition of infinitely many small residual layers is the solution of a differential equation. Its flow map is invertible for every reasonable velocity field.
* The density of the particles obeys the continuity equation. Along a trajectory, the log-density changes at the rate of the negative divergence of the velocity field.
* Flow matching prescribes a path of densities between noise and data and learns the velocity field that follows it. The field is a conditional expectation, and learning it is a regression problem.
* Samples are generated by solving the differential equation numerically. The number of steps is a trade-off between cost and accuracy.

**Further reading.** Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel and M. Le, *Flow matching for generative modeling*, ICLR 2023, and X. Liu, C. Gong and Q. Liu, *Flow straight and fast: learning to generate and transfer data with rectified flow*, ICLR 2023, for the method. P. Holderrieth and E. Erives, *An introduction to flow matching and diffusion models*, lecture notes of the MIT course 6.S184, arXiv:2506.02070, for a self-contained course, and Y. Lipman et al., *Flow matching guide and code*, arXiv:2412.06264, 2024, for a comprehensive guide. R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, *Neural ordinary differential equations*, NeurIPS 2018, for continuous normalizing flows. P. Esser et al., *Scaling rectified flow transformers for high-resolution image synthesis*, ICML 2024, for a large text-to-image model that is trained in this way.
