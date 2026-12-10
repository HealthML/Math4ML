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
# Normalizing flows

We are looking for a density $p_{\boldsymbol{\theta}}$ on $\mathbb{R}^d$ that is flexible, that we can evaluate exactly, and from which we can draw samples. A **normalizing flow** achieves all three by transforming a simple distribution with an invertible function. Everything we need is in place: the {doc}`change of variables formula <../chapter_probability/functions_random_vectors>`, determinants of {doc}`triangular and block-triangular matrices <../chapter_decompositions/determinant>`, and {doc}`automatic differentiation <../chapter_calculus/automatic_differentiation>`.

## The model

Let $\mathbf{Z}$ be a standard normal random vector in $\mathbb{R}^d$ with density $p_{\mathbf{Z}}$. It is called the **base distribution**. Let $f_{\boldsymbol{\theta}} : \mathbb{R}^d \to \mathbb{R}^d$ be a diffeomorphism that depends on parameters $\boldsymbol{\theta}$, and let $g_{\boldsymbol{\theta}} = f_{\boldsymbol{\theta}}^{-1}$ be its inverse. The model is the distribution of

$$
\mathbf{X} = g_{\boldsymbol{\theta}}(\mathbf{Z}) .
$$

The two functions give the model its two uses.

* **Sampling** uses $g_{\boldsymbol{\theta}}$, the *generative direction*: draw noise $\mathbf{z}$ and compute $\mathbf{x} = g_{\boldsymbol{\theta}}(\mathbf{z})$.
* **Evaluating the density** uses $f_{\boldsymbol{\theta}}$, the *normalizing direction*, which maps data to noise. By the {prf:ref}`change of variables theorem <thm-change-of-variables>`, in the form in which nothing has to be inverted,

$$
\log p_{\boldsymbol{\theta}}(\mathbf{x}) = \log p_{\mathbf{Z}}(f_{\boldsymbol{\theta}}(\mathbf{x})) + \log\left|\det \mathbf{J}_{f_{\boldsymbol{\theta}}}(\mathbf{x})\right| .
$$

This is an exactly normalized density for every diffeomorphism $f_{\boldsymbol{\theta}}$, however complicated. The two terms have a clear meaning. The first term, $-\frac{1}{2}\|f_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2$ up to a constant, is large if $\mathbf{x}$ is mapped close to the origin. The second term is large if $f_{\boldsymbol{\theta}}$ expands volume around $\mathbf{x}$. A function that simply maps all data points to the origin would maximize the first term, but it compresses space, and the second term punishes this without limit.

We have already met two flows. In one dimension, the function $\Phi^{-1} \circ F$ of the section on {prf:ref}`inverse transform sampling <prop-inverse-transform-sampling>` normalizes a distribution with CDF $F$ exactly. In $d$ dimensions, the affine function $f(\mathbf{x}) = \mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu})$ gives the Gaussian model. Flows generalize the second example to nonlinear functions.

A word on notation: which of the two directions is called $f$ differs between papers and textbooks. We always write $f$ for the direction from data to noise.

## Training by maximum likelihood

Given data $\mathbf{x}_1, \dots, \mathbf{x}_n$, we fit the parameters by {doc}`maximum likelihood <../chapter_probability/estimation>`, that is, we minimize the average negative log-likelihood

$$
L(\boldsymbol{\theta}) = -\frac{1}{n}\sum_{i=1}^n \Big(\log p_{\mathbf{Z}}(f_{\boldsymbol{\theta}}(\mathbf{x}_i)) + \log\left|\det \mathbf{J}_{f_{\boldsymbol{\theta}}}(\mathbf{x}_i)\right|\Big)
$$

with stochastic gradient descent on {doc}`minibatches <../chapter_probability/monte_carlo>`. Training only needs the normalizing direction and its log-determinant. The inverse is needed only for sampling.

## What makes a good layer

We build $f_{\boldsymbol{\theta}} = f_K \circ \dots \circ f_1$ from simple invertible **layers**. By the {prf:ref}`corollary on compositions <cor-change-of-variables-composition>`, the log-determinants of the layers add up:

$$
\log\left|\det \mathbf{J}_{f_{\boldsymbol{\theta}}}(\mathbf{x})\right| = \sum_{k=1}^K \log\left|\det \mathbf{J}_{f_k}(\mathbf{x}_{k-1})\right|, \qquad \mathbf{x}_0 = \mathbf{x}, \quad \mathbf{x}_k = f_k(\mathbf{x}_{k-1}) .
$$

A layer therefore has to satisfy three requirements: it must be invertible, its log-determinant must be cheap, and it should be expressive.

The second requirement is the hard one. For an arbitrary network layer from $\mathbb{R}^d$ to $\mathbb{R}^d$, the Jacobian costs $d$ passes of automatic differentiation and its determinant another $\mathcal{O}(d^3)$ operations. For an image with a hundred thousand pixels this is hopeless. We need layers whose Jacobian has a structure that makes the determinant easy. Some simple cases:

* **Componentwise functions** $z_j = h(x_j)$ with a strictly increasing function $h$. The Jacobian is diagonal, and the log-determinant is $\sum_j \log h'(x_j)$.
* **Linear functions** $\mathbf{z} = \mathbf{W}\mathbf{x}$ with an invertible matrix. The log-determinant $\log|\det(\mathbf{W})|$ is the same for all $\mathbf{x}$. It becomes cheap if we parameterize $\mathbf{W} = \mathbf{P}\mathbf{L}(\mathbf{U} + \operatorname{diag}(\mathbf{s}))$ directly by the factors of a {doc}`PLU decomposition <../chapter_decompositions/row_equivalence>`, with a fixed permutation $\mathbf{P}$, a unit lower triangular $\mathbf{L}$ and a strictly upper triangular $\mathbf{U}$: then $\log|\det(\mathbf{W})| = \sum_j \log|s_j|$.
* **Permutations** of the components, for which the log-determinant is zero.

None of these lets one component influence another in a nonlinear way. The next construction does.

## Coupling layers

Split the components of $\mathbf{x}$ into two groups, $\mathbf{x}_A$ and $\mathbf{x}_B$. An **affine coupling layer** leaves the first group unchanged and uses it to compute a scale and a shift for the second group:

$$
\begin{aligned}
\mathbf{z}_A &= \mathbf{x}_A \\
\mathbf{z}_B &= \mathbf{x}_B \odot \exp\big(s(\mathbf{x}_A)\big) + t(\mathbf{x}_A)
\end{aligned}
$$

Here $s$ and $t$ are functions from the space of $\mathbf{x}_A$ to the space of $\mathbf{x}_B$, the exponential is applied to each component, and $\odot$ multiplies component by component.

:::{prf:proposition} Affine coupling layer
:label: prop-coupling-layer
:nonumber:

Let $s$ and $t$ be continuously differentiable. Then the affine coupling layer is a diffeomorphism with inverse

$$
\mathbf{x}_A = \mathbf{z}_A, \qquad \mathbf{x}_B = \big(\mathbf{z}_B - t(\mathbf{z}_A)\big) \odot \exp\big(-s(\mathbf{z}_A)\big) ,
$$

and its log-determinant is the sum of the components of $s$:

$$
\log\left|\det \mathbf{J}(\mathbf{x})\right| = \sum_{j} s_j(\mathbf{x}_A) .
$$
:::

:::{prf:proof}
Since $\mathbf{z}_A = \mathbf{x}_A$, we can compute $s(\mathbf{x}_A)$ and $t(\mathbf{x}_A)$ from the output of the layer, and solve the second equation for $\mathbf{x}_B$. This gives the inverse, which is continuously differentiable like the layer itself.

For the determinant we write the Jacobian in blocks that correspond to the two groups:

$$
\mathbf{J}(\mathbf{x}) = \begin{bmatrix} \dfrac{\partial \mathbf{z}_A}{\partial \mathbf{x}_A} & \dfrac{\partial \mathbf{z}_A}{\partial \mathbf{x}_B} \\[2ex] \dfrac{\partial \mathbf{z}_B}{\partial \mathbf{x}_A} & \dfrac{\partial \mathbf{z}_B}{\partial \mathbf{x}_B} \end{bmatrix}
= \begin{bmatrix} \mathbf{I} & \mathbf{0} \\[1ex] \dfrac{\partial \mathbf{z}_B}{\partial \mathbf{x}_A} & \operatorname{diag}\big(\exp(s(\mathbf{x}_A))\big) \end{bmatrix} .
$$

The block in the lower left corner contains the derivatives of $s$ and $t$ and is complicated. But the matrix is block triangular, and the {prf:ref}`determinant of a block-triangular matrix <prop-block-triangular-determinant>` is the product of the determinants of the diagonal blocks, whatever the remaining block is: $\det \mathbf{J}(\mathbf{x}) = \prod_j \exp(s_j(\mathbf{x}_A))$.
:::

The proposition is remarkable for what it does not require. Neither the inverse nor the determinant involves the inverse or the derivative of $s$ and $t$. These functions are only ever evaluated, so they can be arbitrary neural networks. The layer costs one evaluation of these networks in either direction.

A single coupling layer leaves $\mathbf{x}_A$ unchanged. We therefore stack several layers and exchange the roles of the two groups from layer to layer, so that every component gets transformed. The nonlinear example in the section on {doc}`functions of random vectors <../chapter_probability/functions_random_vectors>` was a coupling layer with $s(x_1) = a x_1$ and $t(x_1) = b x_1^2$.

## A flow for the two moons

We now fit a flow to the two moons. The data have two components, so each coupling layer keeps one of them and transforms the other. The networks $s$ and $t$ share a small network with two hidden layers, and we stack six coupling layers. The function `forward` implements the normalizing direction and returns the log-determinant together with the output, `inverse` implements the generative direction.

```{code-cell} ipython3
import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

torch.manual_seed(0)

def two_moons(n, seed):
    x, _ = make_moons(n_samples=n, noise=0.07, random_state=seed)
    x = (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])    # standardize
    return torch.tensor(x, dtype=torch.float32)

class Coupling(nn.Module):
    """Affine coupling layer for two components:
    one is kept, the other one is transformed."""

    def __init__(self, keep, hidden=64):
        super().__init__()
        self.keep = keep                     # index of the component we keep
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2))

    def scale_and_shift(self, a):
        s, t = self.net(a).chunk(2, dim=1)
        return 2 * torch.tanh(s / 2), t      # keeps s between -2 and 2

    def join(self, a, b):
        parts = [a, b] if self.keep == 0 else [b, a]
        return torch.cat(parts, dim=1)

    def forward(self, x):                    # data -> noise
        a, b = x[:, [self.keep]], x[:, [1 - self.keep]]
        s, t = self.scale_and_shift(a)
        z = self.join(a, b * torch.exp(s) + t)
        return z, s.sum(dim=1)               # output and log|det J|

    def inverse(self, z):                    # noise -> data
        a, b = z[:, [self.keep]], z[:, [1 - self.keep]]
        s, t = self.scale_and_shift(a)
        return self.join(a, (b - t) * torch.exp(-s))

class Flow(nn.Module):
    def __init__(self, n_layers=6):
        super().__init__()
        layers = [Coupling(keep=k % 2) for k in range(n_layers)]
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        log_det = torch.zeros(len(x))
        for layer in self.layers:
            x, layer_log_det = layer(x)
            log_det = log_det + layer_log_det    # log-determinants add up
        return x, log_det

    def log_prob(self, x):
        z, log_det = self(x)
        # log-density of the standard normal distribution for d = 2
        log_base = -0.5 * (z**2).sum(dim=1) - math.log(2 * math.pi)
        return log_base + log_det

    def sample(self, n):
        z = torch.randn(n, 2)
        for layer in reversed(self.layers):
            z = layer.inverse(z)
        return z
```

Training is a few lines. We use the optimizer Adam, a variant of stochastic gradient descent that adapts the step size for every parameter.

```{code-cell} ipython3
x_train, x_test = two_moons(4000, seed=0), two_moons(2000, seed=1)

flow = Flow()
optimizer = torch.optim.Adam(flow.parameters(), lr=2e-3)
for step in range(2000):
    batch = x_train[torch.randint(0, len(x_train), (256,))]
    loss = -flow.log_prob(batch).mean()      # negative log-likelihood
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    nll_flow = -flow.log_prob(x_test).mean().item()
    gaussian = torch.distributions.MultivariateNormal(
        x_train.mean(dim=0), torch.cov(x_train.T))
    nll_gaussian = -gaussian.log_prob(x_test).mean().item()
print("negative log-likelihood per test point: "
      f"flow {nll_flow:.2f} nats, Gaussian {nll_gaussian:.2f} nats")
```

On data that the model has not seen, the flow assigns a much higher likelihood than the best Gaussian. The plot shows what it has learned.

```{code-cell} ipython3
:tags: [hide-input]

side = torch.linspace(-3, 3, 300)
grid = torch.cartesian_prod(side, side)
with torch.no_grad():
    density = flow.log_prob(grid).exp().reshape(300, 300).T
    samples = flow.sample(2000)
    z_test, _ = flow(x_test)

fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
axs[0].scatter(x_test[:, 0], x_test[:, 1], s=3, alpha=0.5)
axs[0].set_title(r"data $\mathbf{x}$")
axs[1].imshow(density, origin="lower", extent=(-3, 3, -3, 3),
              cmap="Blues", aspect="auto")
axs[1].set_title(r"learned density $p_{\boldsymbol{\theta}}(\mathbf{x})$")
axs[2].scatter(samples[:, 0], samples[:, 1], s=3, alpha=0.5,
               color="tab:orange")
axs[2].set_title(r"samples $g_{\boldsymbol{\theta}}(\mathbf{z})$")
axs[3].scatter(z_test[:, 0], z_test[:, 1], s=3, alpha=0.5,
               color="tab:green")
circle = np.linspace(0, 2 * np.pi, 200)
for radius in (1, 2):
    axs[3].plot(radius * np.cos(circle), radius * np.sin(circle),
                color="k", lw=0.8)
axs[3].set_title(r"normalized data $f_{\boldsymbol{\theta}}(\mathbf{x})$")
for ax in axs:
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
plt.tight_layout()
plt.show()
```

The samples in the third panel were generated from Gaussian noise. In the fourth panel the data have been mapped to the noise space, where they fill the standard normal distribution, whose circles of radius one and two are drawn for comparison.

An implementation of a density model should be tested, and a flow can be tested against exact quantities. First, the log-determinant that the layers report must agree with the determinant of the full Jacobian, which automatic differentiation can compute in two dimensions. Second, the density must integrate to one.

```{code-cell} ipython3
f = lambda x: flow(x[None])[0][0]            # the flow for a single point
differences = []
for x in x_test[:20]:
    J = torch.autograd.functional.jacobian(f, x)     # full 2 x 2 Jacobian
    log_det_jacobian = torch.linalg.slogdet(J)[1].item()
    log_det_layers = flow(x[None])[1].item()
    differences.append(abs(log_det_jacobian - log_det_layers))
print("largest difference between the two log-determinants: "
      f"{max(differences):.1e}")

cell = (side[1] - side[0])**2
total = (density.sum() * cell).item()
print(f"integral of the learned density over the square: {total:.4f}")
```

## Beyond coupling layers

**Autoregressive flows.** In a coupling layer, the second group depends on the first. Carrying this further, we can let every component depend on all previous ones: $z_j = x_j\exp(s_j(x_1, \dots, x_{j-1})) + t_j(x_1, \dots, x_{j-1})$. The Jacobian is triangular, and the log-determinant is again $\sum_j s_j$. This mirrors the {doc}`chain rule for random variables <../chapter_probability/joint_distributions>`, which writes a density as a product of one-dimensional conditional densities $p(x_j \mid x_1, \dots, x_{j-1})$. Models that use this factorization directly are called autoregressive models. Language models are the best-known example.

**Residual flows.** A layer of the form $f(\mathbf{x}) = \mathbf{x} + r(\mathbf{x})$ is invertible if $r$ is a contraction, that is, if there is a constant $L < 1$ with $\|r(\mathbf{x}) - r(\mathbf{y})\|_2 \leq L\,\|\mathbf{x} - \mathbf{y}\|_2$ for all $\mathbf{x}$ and $\mathbf{y}$ (compare the {prf:ref}`Lipschitz bound <thm-lipschitz-continuity>` for real-valued functions). Its log-determinant can be written as a series of {doc}`traces <../chapter_decompositions/trace>`, $\log\det(\mathbf{I} + \mathbf{J}_r) = \sum_{k \geq 1} \frac{(-1)^{k+1}}{k}\operatorname{tr}(\mathbf{J}_r^k)$, which are {prf:ref}`estimated with random vectors <prop-hutchinson>`. If the change $r(\mathbf{x})$ is small, only the first term matters, and the log-determinant is the trace of the Jacobian of $r$. A flow that consists of infinitely many such small steps is the subject of the section on {doc}`continuous-time flows <flow_matching>`.

**Discrete data.** Pixel values are integers. A continuous density can be made arbitrarily large on a finite set of points, so its likelihood on such data has no upper bound and no meaning. The standard remedy is *dequantization*: add uniform noise between zero and one to every value, so that the data fill the space.

**What a diffeomorphism cannot do.** A diffeomorphism preserves the dimension, so noise and data must have the same number of components, even if the data lie close to a surface of much lower dimension. It also cannot tear space apart: the Gaussian base distribution is one connected blob, and the flow has to connect the two moons by a thin bridge of low density, which is faintly visible in the plot of the learned density. The models of the following sections lift these restrictions, each at a price.

## Summary

* A normalizing flow transforms a base distribution with a diffeomorphism. The change of variables formula gives its exact log-density: the log-density of the base distribution at the normalized point plus the log-determinant of the Jacobian.
* Flows are composed of layers, and the log-determinants of the layers add up.
* An affine coupling layer is invertible in closed form and has a triangular Jacobian, although it contains arbitrary neural networks.
* Flows are trained by maximum likelihood. The likelihood is exact, which makes them easy to test.

**Further reading.** L. Dinh, J. Sohl-Dickstein and S. Bengio, *Density estimation using Real NVP*, ICLR 2017, introduced the affine coupling layer. D. P. Kingma and P. Dhariwal, *Glow: generative flow with invertible 1x1 convolutions*, NeurIPS 2018, added the linear layers. G. Papamakarios, E. Nalisnick, D. J. Rezende, S. Mohamed and B. Lakshminarayanan, *Normalizing flows for probabilistic modeling and inference*, Journal of Machine Learning Research 22, 2021, is a comprehensive review. Textbook chapters: S. J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, chapter 16, and C. M. Bishop and H. Bishop, *Deep Learning: Foundations and Concepts*, Springer, 2024, chapter 18.
