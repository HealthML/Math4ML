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
# Latent-variable models and the evidence lower bound

A normalizing flow needs as many noise variables as the data have components, and its function has to be invertible. There is a different way to build a flexible density. We assume that each data point was generated with the help of variables that we do not observe. Such **latent variables** can be few, and they need not be related to the data by an invertible function.

## Latent-variable models

A latent-variable model describes how a data point comes about in two stages:

1. Draw the latent variable $\mathbf{z}$ from a simple distribution $p(\mathbf{z})$, the **prior**.
2. Draw the data point $\mathbf{x}$ from a distribution $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})$ whose parameters depend on $\mathbf{z}$.

Sampling from such a model is immediate. The density of the data follows from the {doc}`chain rule and the sum rule <../chapter_probability/joint_distributions>`: the joint density is $p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) = p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})$, and

$$
p_{\boldsymbol{\theta}}(\mathbf{x}) = \int p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})\operatorname{d}{\mathbf{z}} ,
$$

with a sum in place of the integral if $\mathbf{z}$ is discrete. This quantity is called the **marginal likelihood** or the **evidence**. Even if both factors are simple, their combination can be a complicated density. In two classical models the integral can be computed.

**Mixture of Gaussians.** The latent variable is a number $z \in \{1, \dots, K\}$ that is drawn with probabilities $\pi_1, \dots, \pi_K$, and given $z = k$ the data point is Gaussian with mean $\boldsymbol{\mu}_k$ and covariance $\mathbf{\Sigma}_k$. The evidence is the weighted sum

$$
p_{\boldsymbol{\theta}}(\mathbf{x}) = \sum_{k=1}^K \pi_k\,\mathcal{N}(\mathbf{x}; \boldsymbol{\mu}_k, \mathbf{\Sigma}_k) .
$$

The latent variable says to which group a point belongs. This is {doc}`clustering <../chapter_ml_basics/clustering>`, formulated as density estimation.

**Probabilistic PCA.** The latent variable is a standard normal vector $\mathbf{z} \in \mathbb{R}^k$ with $k < d$, and

$$
\mathbf{x} = \mathbf{W}\mathbf{z} + \boldsymbol{\mu} + \boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I}_d) ,
$$

so that $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\mathbf{x}; \mathbf{W}\mathbf{z} + \boldsymbol{\mu}, \sigma^2\mathbf{I}_d)$. The data scatter around a $k$-dimensional plane. Since $\mathbf{x}$ is an {prf:ref}`affine function of Gaussian variables <affine-gaussian>`, the evidence is Gaussian as well:

$$
p_{\boldsymbol{\theta}}(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, \mathbf{W}\mathbf{W}^{\!\top\!} + \sigma^2\mathbf{I}_d) .
$$

Its covariance is a low-rank matrix plus a multiple of the identity, the case for which we prepared the {prf:ref}`determinant lemma and the Woodbury identity <prop-woodbury>`. The maximum likelihood solution for $\mathbf{W}$ spans the same subspace as the first $k$ principal directions, which makes this model the probabilistic counterpart of {doc}`principal components analysis <../chapter_decompositions/pca>`.

**Nonlinear models.** Both models are limited by the simple form of $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})$. The natural next step is to replace the affine function in probabilistic PCA by a neural network $g_{\boldsymbol{\theta}}$,

$$
p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\mathbf{x}; g_{\boldsymbol{\theta}}(\mathbf{z}), \sigma^2\mathbf{I}_d) ,
$$

so that the data scatter around a curved surface of dimension $k$. This is something a flow cannot represent. But now the integral over $\mathbf{z}$ contains a network and cannot be computed. We are back at the obstacle of this chapter.

## The posterior

Given a data point $\mathbf{x}$, we can ask which latent variable produced it. The answer is a distribution, the **posterior**, which Bayes' rule provides:

$$
p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x}) = \frac{p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})\,p(\mathbf{z})}{p_{\boldsymbol{\theta}}(\mathbf{x})} .
$$

Computing the posterior is called **inference**. For the mixture model it is a vector of $K$ probabilities, the *responsibilities* of the components for the point $\mathbf{x}$. For probabilistic PCA, {prf:ref}`completing the square <completing-the-square>` in $\mathbf{z}$ gives a Gaussian,

$$
p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\big(\mathbf{z};\ \mathbf{M}^{-1}\mathbf{W}^{\!\top\!}(\mathbf{x} - \boldsymbol{\mu}),\ \sigma^2\mathbf{M}^{-1}\big) \qquad\text{with}\qquad \mathbf{M} = \mathbf{W}^{\!\top\!}\mathbf{W} + \sigma^2\mathbf{I}_k .
$$

In general, the denominator of Bayes' rule is the evidence. Inference and the evaluation of the likelihood fail for the same reason.

## The evidence lower bound

The way out starts with a distribution that we choose ourselves. Let $q$ be any density over the latent variable, which we think of as a guess for the posterior.

:::{prf:theorem} Evidence lower bound
:label: thm-elbo
:nonumber:

Let $q$ be a density over $\mathbf{z}$ that is zero wherever the posterior $p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x})$ is zero. Then

$$
\log p_{\boldsymbol{\theta}}(\mathbf{x}) = \underbrace{\mathbb{E}_{\mathbf{z} \sim q}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})\big]}_{\operatorname{ELBO}(q, \boldsymbol{\theta};\, \mathbf{x})} + \operatorname{KL}\big(q \,\|\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x})\big) .
$$

In particular, $\log p_{\boldsymbol{\theta}}(\mathbf{x}) \geq \operatorname{ELBO}(q, \boldsymbol{\theta}; \mathbf{x})$, with equality exactly if $q$ is the posterior.
:::

:::{prf:proof}
By the chain rule, $p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) = p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x})\,p_{\boldsymbol{\theta}}(\mathbf{x})$. Hence

$$
\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z}) = \log p_{\boldsymbol{\theta}}(\mathbf{x}) - \big(\log q(\mathbf{z}) - \log p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x})\big) .
$$

We take the expectation over $\mathbf{z} \sim q$ on both sides. The first term on the right does not depend on $\mathbf{z}$, and the expectation of the bracket is the KL divergence from the posterior to $q$. The inequality and the condition for equality are {prf:ref}`Gibbs' inequality <thm-gibbs-inequality>`.
:::

The first term is called the **evidence lower bound**, abbreviated ELBO. It is the bound on the normalizing constant that we found in the section on the {doc}`KL divergence <../chapter_probability/kl_divergence>`: the unnormalized density is the joint density $p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})$ as a function of $\mathbf{z}$, and its normalizing constant is the evidence.

The theorem trades the integral that we cannot compute for an expectation under a distribution of our own choice, which we can estimate by {doc}`sampling <../chapter_probability/monte_carlo>`. And it tells us exactly what we lose: the gap is the KL divergence from the posterior to our guess. Raising the bound serves two purposes at once.

* Maximizing the ELBO over $q$ makes $q$ a better approximation of the posterior. This is inference.
* Maximizing the ELBO over $\boldsymbol{\theta}$ raises a lower bound on the log-likelihood. This is learning.

Splitting the joint density in the two possible ways gives two useful forms of the bound:

$$
\begin{aligned}
\operatorname{ELBO}(q, \boldsymbol{\theta}; \mathbf{x})
&= \mathbb{E}_{\mathbf{z} \sim q}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})\big] - \operatorname{KL}\big(q \,\|\, p(\mathbf{z})\big) \\
&= \mathbb{E}_{\mathbf{z} \sim q}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})\big] + H(q) .
\end{aligned}
$$

In the first form, $q$ should concentrate on latent variables that explain the data point well, while staying close to the prior. In the second form, the entropy of $q$ rewards spreading out.

## Expectation maximization

For a data set $\mathbf{x}_1, \dots, \mathbf{x}_n$ we use one distribution $q_i$ per data point and maximize the sum of the bounds. If the posterior can be computed, the simplest strategy is to alternate between the two purposes.

* **E-step.** Keep $\boldsymbol{\theta}$ fixed and set $q_i(\mathbf{z}) = p_{\boldsymbol{\theta}}(\mathbf{z} \mid \mathbf{x}_i)$ for every $i$. By the theorem, this maximizes the bound over $q_i$ and makes it equal to the log-likelihood.
* **M-step.** Keep all $q_i$ fixed and maximize $\sum_i \mathbb{E}_{\mathbf{z} \sim q_i}[\log p_{\boldsymbol{\theta}}(\mathbf{x}_i, \mathbf{z})]$ over $\boldsymbol{\theta}$. The entropy term does not depend on $\boldsymbol{\theta}$.

This is the **EM algorithm**. Neither step can decrease the sum of the bounds, and after every E-step the bound equals the log-likelihood. The log-likelihood therefore never decreases:

$$
\begin{aligned}
\sum_i \log p_{\boldsymbol{\theta}_{\text{new}}}(\mathbf{x}_i)
&\geq \sum_i \operatorname{ELBO}(q_i, \boldsymbol{\theta}_{\text{new}}; \mathbf{x}_i) \\
&\geq \sum_i \operatorname{ELBO}(q_i, \boldsymbol{\theta}_{\text{old}}; \mathbf{x}_i) = \sum_i \log p_{\boldsymbol{\theta}_{\text{old}}}(\mathbf{x}_i) .
\end{aligned}
$$

For the mixture of Gaussians both steps have a closed form. The E-step computes the responsibilities

$$
r_{ik} = p_{\boldsymbol{\theta}}(z = k \mid \mathbf{x}_i) = \frac{\pi_k\,\mathcal{N}(\mathbf{x}_i; \boldsymbol{\mu}_k, \mathbf{\Sigma}_k)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(\mathbf{x}_i; \boldsymbol{\mu}_j, \mathbf{\Sigma}_j)} .
$$

The M-step maximizes $\sum_i\sum_k r_{ik}\big(\log\pi_k + \log\mathcal{N}(\mathbf{x}_i; \boldsymbol{\mu}_k, \mathbf{\Sigma}_k)\big)$. For each component this is the {doc}`maximum likelihood problem of a Gaussian <../chapter_probability/estimation>` in which the data point $\mathbf{x}_i$ counts with the weight $r_{ik}$, and for the mixing weights a {doc}`Lagrange multiplier <../chapter_calculus/lagrange_multipliers>` takes care of $\sum_k \pi_k = 1$. With $N_k = \sum_i r_{ik}$, the solution is

$$
\pi_k = \frac{N_k}{n}, \qquad
\boldsymbol{\mu}_k = \frac{1}{N_k}\sum_{i=1}^n r_{ik}\,\mathbf{x}_i, \qquad
\mathbf{\Sigma}_k = \frac{1}{N_k}\sum_{i=1}^n r_{ik}\,(\mathbf{x}_i - \boldsymbol{\mu}_k)(\mathbf{x}_i - \boldsymbol{\mu}_k)^{\!\top\!} .
$$

The algorithm resembles $k$-means, with soft assignments in place of hard ones. Here it is for the two moons with eight components.

```{code-cell} ipython3
import numpy as np
from scipy.special import logsumexp
from sklearn.datasets import make_moons

def two_moons(n, seed):
    x, _ = make_moons(n_samples=n, noise=0.07, random_state=seed)
    return (x - np.array([0.5, 0.25])) / np.array([0.87, 0.5])

def log_gaussian(x, mu, Sigma):
    """log N(x; mu, Sigma) for every row of x, in two dimensions"""
    L = np.linalg.cholesky(Sigma)
    r = np.linalg.solve(L, (x - mu).T)
    log_det = 2 * np.log(np.diag(L)).sum()
    return -0.5 * np.sum(r**2, axis=0) - 0.5 * log_det - np.log(2 * np.pi)

def log_joint(x, pi, mus, Sigmas):
    """log p(x_i, z = k) as an array with n rows and K columns"""
    columns = [np.log(pi[k]) + log_gaussian(x, mus[k], Sigmas[k])
               for k in range(len(pi))]
    return np.column_stack(columns)

x_train, x_test = two_moons(4000, seed=0), two_moons(2000, seed=1)
n, K = len(x_train), 8
rng = np.random.default_rng(0)
pi = np.full(K, 1 / K)
mus = x_train[rng.choice(n, K, replace=False)]
Sigmas = np.array([0.25 * np.eye(2)] * K)

log_likelihoods = []
for iteration in range(100):
    lj = log_joint(x_train, pi, mus, Sigmas)
    log_evidence = logsumexp(lj, axis=1)     # log p(x_i)
    log_likelihoods.append(log_evidence.mean())
    # E-step: responsibilities
    r = np.exp(lj - log_evidence[:, None])
    # M-step: weighted Gaussian fits
    N = r.sum(axis=0)
    pi = N / n
    mus = (r.T @ x_train) / N[:, None]
    for k in range(K):
        centered = x_train - mus[k]
        Sigmas[k] = (centered.T * r[:, k]) @ centered / N[k]

nll = -logsumexp(log_joint(x_test, pi, mus, Sigmas), axis=1).mean()
never_decreased = np.all(np.diff(log_likelihoods) >= -1e-12)
print(f"log-likelihood never decreased: {never_decreased}")
print(f"negative log-likelihood per test point: {nll:.2f} nats")
```

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt

side = np.linspace(-3, 3, 300)
g1, g2 = np.meshgrid(side, side)
grid = np.column_stack([g1.ravel(), g2.ravel()])
log_density = logsumexp(log_joint(grid, pi, mus, Sigmas), axis=1)
density = np.exp(log_density).reshape(g1.shape)

fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
axs[0].plot(log_likelihoods)
axs[0].set_xlabel("iteration")
axs[0].set_ylabel("average log-likelihood")
axs[0].set_title("EM never decreases the log-likelihood")
axs[0].grid(True, alpha=0.3)
axs[1].scatter(x_train[::4, 0], x_train[::4, 1], s=3, alpha=0.3,
               color="gray")
angles = np.linspace(0, 2 * np.pi, 100)
circle = np.column_stack([np.cos(angles), np.sin(angles)])
for k in range(K):
    ellipse = mus[k] + 2 * circle @ np.linalg.cholesky(Sigmas[k]).T
    axs[1].plot(ellipse[:, 0], ellipse[:, 1], lw=1.5)
axs[1].set_title("the eight components")
axs[2].imshow(density, origin="lower", extent=(-3, 3, -3, 3),
              cmap="Blues", aspect="auto")
axs[2].set_title("density of the mixture")
for ax in axs[1:]:
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
plt.tight_layout()
plt.show()
```

Eight Gaussians that are placed along the two arcs describe these data about as well as the {doc}`flow that we trained before <normalizing_flows>`, which reached about 1.6 nats. In two dimensions a mixture is hard to beat. In high dimensions the number of components that are needed to cover the data grows quickly, and models with continuous latent variables take over.

## When the posterior is out of reach

The EM algorithm relies on the exact posterior in the E-step and on a closed form in the M-step. With a neural network inside $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})$ we have neither. But the theorem does not require the exact posterior. It holds for every $q$. In the {doc}`next section <variational_inference>` we restrict $q$ to a family of distributions that we can handle and maximize the bound over this family and over $\boldsymbol{\theta}$ by gradient ascent.

## Summary

* A latent-variable model generates data in two stages. Its density is an integral over the latent variable, which can be computed only in special cases such as mixtures and probabilistic PCA.
* For every distribution $q$ over the latent variable, the log-evidence equals the ELBO plus the KL divergence $\operatorname{KL}(q \,\|\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}))$ from the posterior to $q$.
* Maximizing the ELBO over $q$ is inference, maximizing it over the parameters is learning. The EM algorithm alternates between exact versions of the two.

**Further reading.** A. P. Dempster, N. M. Laird and D. B. Rubin, *Maximum likelihood from incomplete data via the EM algorithm*, Journal of the Royal Statistical Society B 39, 1977. R. M. Neal and G. E. Hinton, *A view of the EM algorithm that justifies incremental, sparse, and other variants*, in: Learning in Graphical Models, 1998, for the view of EM taken here. M. E. Tipping and C. M. Bishop, *Probabilistic principal component analysis*, Journal of the Royal Statistical Society B 61, 1999.
