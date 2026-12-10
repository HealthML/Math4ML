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
# Calculus of variations

In the last sections we met several quantities that depend on an entire function: the entropy of a density, the KL divergence between two densities, the mean squared error of a predictor. A rule that assigns a number to a function is called a **functional**. We would like to optimize functionals. Which density has the largest entropy? Which predictor has the smallest error? Which distribution is closest to a given one?

For this we need a derivative with respect to a function. The **calculus of variations** provides it, and it does so without a new idea. A function is a vector with one entry for every $x$, as we saw in the section on {doc}`inner products of functions <../chapter_spaces/inner_product_spaces>`, and the derivative is defined by the recipe that we used for gradients: expand to first order and read off.

One remark before we start. We calculate formally: we assume that all functions are smooth and decay fast enough for every integral to exist, and we exchange limits and integrals without justification. A rigorous treatment needs tools from functional analysis that are beyond this book.

## Functionals and their derivatives

We write the argument of a functional in square brackets. Examples are

$$
\begin{aligned}
F[q] &= \int x\,q(x)\operatorname{d}{x}, \\
H[q] &= -\int q(x)\log q(x)\operatorname{d}{x}, \\
R[f] &= \int\!\!\int \big(y - f(x)\big)^2\,p(x, y)\operatorname{d}{y}\operatorname{d}{x} ,
\end{aligned}
$$

the mean of a density $q$, its entropy, and the mean squared error of a predictor $f$.

Recall how we {prf:ref}`read off a gradient <prop-gradient-first-order-expansion>`: if $f(\mathbf{x} + \mathbf{h}) = f(\mathbf{x}) + \mathbf{g}^{\!\top\!}\mathbf{h} + \dots$, where the dots stand for terms that vanish faster than $\mathbf{h}$, then $\mathbf{g}$ is the gradient. For a functional we do the same, with a small multiple $\epsilon\,\eta$ of a function $\eta$ as the step and the integral inner product in place of the dot product. The **functional derivative** of $F$ at $q$ is the function $\frac{\delta F}{\delta q}$ for which

$$
F[q + \epsilon\,\eta] = F[q] + \epsilon\int \frac{\delta F}{\delta q}(x)\,\eta(x)\operatorname{d}{x} + \dots
$$

holds for every perturbation $\eta$, where the dots stand for terms that vanish faster than $\epsilon$. The correspondence with the gradient is exact:

| | function of a vector | functional |
| --- | --- | --- |
| argument | $\mathbf{x} \in \mathbb{R}^d$ with entries $x_i$ | function $q$ with values $q(x)$ |
| sum over entries | $\sum_i$ | $\int \operatorname{d}{x}$ |
| first-order term | $\sum_i g_i h_i$ | $\int \frac{\delta F}{\delta q}(x)\,\eta(x)\operatorname{d}{x}$ |
| derivative | $g_i = \frac{\partial f}{\partial x_i}$ | $\frac{\delta F}{\delta q}(x)$ |

The value $\frac{\delta F}{\delta q}(x)$ says how sensitive $F$ is to a change of $q$ at the point $x$. Most functionals that we need are integrals of an expression that involves $q$ only through its value at the same point. For these the functional derivative is as simple as it could be.

:::{prf:proposition} Functional derivative of an integral
:label: prop-functional-derivative
:nonumber:

Let $F[q] = \int L(x, q(x))\operatorname{d}{x}$, where $L(x, u)$ is continuously differentiable with respect to $u$. Then

$$
\frac{\delta F}{\delta q}(x) = \frac{\partial L}{\partial u}\big(x, q(x)\big) .
$$
:::

:::{prf:proof}
For every $x$, a first-order expansion of $L$ in its second argument gives $L(x, q(x) + \epsilon\,\eta(x)) = L(x, q(x)) + \epsilon\,\frac{\partial L}{\partial u}(x, q(x))\,\eta(x) + \dots$. Integrating over $x$ gives the expansion that defines the functional derivative.
:::

So we differentiate the integrand with respect to the value of $q$ and treat $x$ as a parameter:

| functional $F[q]$ | integrand $L(x, u)$ | derivative $\frac{\delta F}{\delta q}(x)$ |
| --- | --- | --- |
| $\int g(x)\,q(x)\operatorname{d}{x}$ | $g(x)\,u$ | $g(x)$ |
| $-\int q(x)\log q(x)\operatorname{d}{x}$ | $-u\log u$ | $-\log q(x) - 1$ |
| $\int q(x)\log\frac{q(x)}{p(x)}\operatorname{d}{x}$ | $u\log u - u\log p(x)$ | $\log q(x) - \log p(x) + 1$ |

We can make the correspondence with gradients concrete. On a grid with cells of width $\Delta x$, a function becomes a vector of values $q_i = q(x_i)$ and the functional becomes an ordinary function $\sum_i L(x_i, q_i)\,\Delta x$ of this vector. Its partial derivative with respect to $q_i$ is $\frac{\partial L}{\partial u}(x_i, q_i)\,\Delta x$. The functional derivative is the gradient on the grid, divided by $\Delta x$.

```{code-cell} ipython3
import numpy as np
import torch

x = torch.linspace(-4, 4, 81, dtype=torch.float64)
dx = x[1] - x[0]
# some positive function on the grid
q = torch.exp(-0.5 * (x - 1)**2) + 0.5 * torch.exp(-2 * (x + 1)**2)
q.requires_grad_(True)

entropy = -torch.sum(q * torch.log(q)) * dx    # the entropy on the grid
entropy.backward()

by_autograd = q.grad / dx
by_formula = -torch.log(q.detach()) - 1
difference = (by_autograd - by_formula).abs().max().item()
print("largest difference between gradient / dx and -log q - 1: "
      f"{difference:.1e}")
```

## Stationary points and constraints

At a maximizer or minimizer $q^*$ of a functional, the first-order term has to vanish for *every* perturbation $\eta$, since otherwise a small step in the direction of $\eta$ or of $-\eta$ would improve $F$. Choosing $\eta = \frac{\delta F}{\delta q}$ shows that this forces

$$
\frac{\delta F}{\delta q}(x) = 0 \qquad\text{for all } x ,
$$

the counterpart of the first-order condition $\nabla f(\mathbf{x}^*) = \mathbf{0}$.

If $q$ is a probability density, it is not free: it must satisfy $\int q(x)\operatorname{d}{x} = 1$. We treat such constraints with {doc}`Lagrange multipliers <../chapter_calculus/lagrange_multipliers>`, exactly as for vectors. The constraint $G[q] = \int q(x)\operatorname{d}{x} - 1 = 0$ has the functional derivative $\frac{\delta G}{\delta q}(x) = 1$, so the condition becomes

$$
\frac{\delta F}{\delta q}(x) + \lambda = 0 \qquad\text{for all } x .
$$

Under the normalization constraint, the functional derivative of $F$ does not have to vanish at an optimum, but it has to be the same at every point. We do not impose $q(x) \geq 0$ and check afterwards that the solution is nonnegative.

## Three examples

### The distribution of maximum entropy

Which density on the real line has the largest entropy among those with mean $\mu$ and variance $\sigma^2$? There are three constraints, normalization, mean and variance, each with a multiplier:

$$
\begin{aligned}
&-\int q\log q\operatorname{d}{x} + \lambda_0\left(\int q\operatorname{d}{x} - 1\right) \\
&\qquad + \lambda_1\left(\int x\,q\operatorname{d}{x} - \mu\right) + \lambda_2\left(\int (x - \mu)^2\,q\operatorname{d}{x} - \sigma^2\right)
\end{aligned}
$$

Every term is an integral of the kind covered by the proposition. Setting the functional derivative to zero gives

$$
-\log q(x) - 1 + \lambda_0 + \lambda_1 x + \lambda_2 (x - \mu)^2 = 0,
$$

that is,

$$
q(x) = \exp\big(\lambda_0 - 1 + \lambda_1 x + \lambda_2 (x - \mu)^2\big) .
$$

The exponential of a quadratic function is a Gaussian density, provided that $\lambda_2 < 0$. The three constraints determine the multipliers: $\lambda_1 = 0$, $\lambda_2 = -\frac{1}{2\sigma^2}$, and $\lambda_0$ follows from the normalization. Since the entropy is concave and the constraints are linear in $q$, this stationary point is the maximizer:

$$
q(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right) .
$$

Among all distributions with a given mean and variance, the Gaussian is the most uncertain one. A Gaussian noise model therefore assumes as little as possible beyond the first two moments. The calculation is the one that led to the softmax function in the section on Lagrange multipliers, with an integral in place of the sum. With constraints on the expected values of other functions $T_1(x), \dots, T_m(x)$ it gives $q(x) \propto \exp\big(\sum_k \lambda_k T_k(x)\big)$, the densities of the {doc}`exponential family <../chapter_probability/exponential_family>`.

We can watch this happen numerically. The following code maximizes the entropy on a grid under the three constraints, starting from a density with two bumps.

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm

mu, sigma = 0.5, 1.2
grid = np.linspace(-6, 6, 121)
h = grid[1] - grid[0]

negative_entropy = lambda q: np.sum(q * np.log(q)) * h
gradient = lambda q: (np.log(q) + 1) * h
variance = lambda q: np.sum((grid - mu)**2 * q) * h
constraints = [
    {"type": "eq", "fun": lambda q: np.sum(q) * h - 1},
    {"type": "eq", "fun": lambda q: np.sum(grid * q) * h - mu},
    {"type": "eq", "fun": lambda q: variance(q) - sigma**2},
]
start = 0.5 * norm(-2, 0.7).pdf(grid) + 0.5 * norm(3, 0.7).pdf(grid) + 1e-4
result = minimize(negative_entropy, start, jac=gradient,
                  constraints=constraints, method="SLSQP",
                  bounds=[(1e-12, None)] * len(grid),
                  options={"maxiter": 500, "ftol": 1e-12})
gaussian = norm(mu, sigma).pdf(grid)

plt.figure(figsize=(8, 4))
plt.plot(grid, start, color="gray", label="starting density")
plt.plot(grid, result.x, color="tab:blue", lw=3, alpha=0.6,
         label="numerical maximizer of the entropy")
plt.plot(grid, gaussian, "k--", lw=1.2,
         label=r"Gaussian density $\mathcal{N}(\mu, \sigma^2)$")
plt.xlabel("$x$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print("largest difference between the maximizer and the Gaussian density: "
      f"{np.abs(result.x - gaussian).max():.1e}")
```

### The best predictor

The mean squared error of a predictor is an integral over $x$ of an expression that contains $f$ only through $f(x)$:

$$
R[f] = \int L(x, f(x))\operatorname{d}{x} \qquad\text{with}\qquad L(x, u) = \int (y - u)^2\,p(x, y)\operatorname{d}{y} .
$$

There is no constraint on $f$. Setting the functional derivative to zero gives

$$
\frac{\partial L}{\partial u}(x, f(x)) = -2\int \big(y - f(x)\big)\,p(x, y)\operatorname{d}{y} = 0,
$$

that is,

$$
f(x) = \frac{\int y\,p(x, y)\operatorname{d}{y}}{\int p(x, y)\operatorname{d}{y}} = \int y\,p(y \mid x)\operatorname{d}{y} .
$$

This is the conditional expectation $\mathbb{E}[Y \mid X = x]$, and we have found the {prf:ref}`theorem on the best predictor <thm-best-predictor>` a second time. The calculation shows why the result holds: the value $f(x)$ can be chosen separately for every $x$, so we may minimize the error for each $x$ on its own.

### The closest distribution

Finally, which density $q$ minimizes $\operatorname{KL}(q \,\|\, p) = \int q(x)\log\frac{q(x)}{p(x)}\operatorname{d}{x}$ for a given density $p$? With the multiplier for the normalization,

$$
\log q(x) - \log p(x) + 1 + \lambda = 0, \qquad\text{that is,}\qquad q(x) = e^{-1-\lambda}\,p(x) ,
$$

and normalization forces the constant factor to be one: $q = p$, in agreement with {prf:ref}`Gibbs' inequality <thm-gibbs-inequality>`. The same calculation works if $p$ is replaced by an unnormalized density $\tilde{p}$. The minimizer of $\int q\,(\log q - \log\tilde{p})\operatorname{d}{x}$ over all densities $q$ is then $q = \tilde{p} / Z$: the calculus of variations performs the normalization for us.

This third example is the starting point of the next two sections. There, $\tilde{p}$ is a density that we can evaluate but not normalize, and $q$ is restricted to a family of distributions that we can handle. Within the family, we then look for the best approximation.

## Functionals of derivatives

The classical calculus of variations deals with functionals whose integrand also contains the derivative of the unknown function, such as the length $\int \sqrt{1 + q'(x)^2}\operatorname{d}{x}$ of the curve that $q$ describes. The stationarity condition then is a differential equation, the Euler-Lagrange equation, of which our proposition is the special case without derivatives. We will not need it.

**Further reading.** C. M. Bishop and H. Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024, appendix B, for a short account in the same spirit. I. M. Gelfand and S. V. Fomin, *Calculus of Variations*, Prentice-Hall, 1963, for the classical theory.
