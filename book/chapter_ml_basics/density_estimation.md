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
# Density Estimation and Generation

**Density estimation** is an **unsupervised learning** task in which we neither group the data nor compress them. Instead we describe *where data are likely to occur*. A model that can do this can usually also produce new data points that look like the ones we have seen. This second use is called **generation**, and models built for it are called **generative models**.

Formally, density estimation involves:

- **Data**: A set of unlabeled points

$$
\mathbf{x}_1, \dots, \mathbf{x}_N \in \mathbb{R}^n
$$

  that we regard as independent draws from an unknown probability distribution with density $p_{\text{data}}$.

- **Objective**: Find a density $p_{\boldsymbol{\theta}}$ with parameters $\boldsymbol{\theta}$ that is close to $p_{\text{data}}$, and that we can

  - **evaluate**: compute $p_{\boldsymbol{\theta}}(\mathbf{x})$ for a new point $\mathbf{x}$ and thereby say how plausible it is,
  - **sample**: draw new points $\mathbf{x} \sim p_{\boldsymbol{\theta}}$.

Let's look at an example. The **two moons** data set consists of points in the plane that scatter around two interleaved half circles. We will return to it throughout the book.

The simplest density model is a single Gaussian, which is described by a mean vector and a covariance matrix. The second panel shows the Gaussian that fits the data best, and the third panel shows samples from it.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal, gaussian_kde
from sklearn.datasets import make_moons

X, _ = make_moons(n_samples=1000, noise=0.07, random_state=0)
rng = np.random.default_rng(0)

# model 1: one Gaussian with the mean and covariance of the data
gauss = multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False))
samples = gauss.rvs(size=1000, random_state=rng)

# model 2: a small Gaussian bump on every data point
kde = gaussian_kde(X.T, bw_method=0.15)

g1, g2 = np.meshgrid(np.linspace(-1.6, 2.6, 200),
                     np.linspace(-1.2, 1.7, 200))
grid = np.column_stack([g1.ravel(), g2.ravel()])
density_gauss = gauss.pdf(grid).reshape(g1.shape)
density_kde = kde(grid.T).reshape(g1.shape)

fig, axs = plt.subplots(1, 4, figsize=(17, 3.9), sharex=True, sharey=True)
axs[0].scatter(X[:, 0], X[:, 1], s=4, alpha=0.6)
axs[0].set_title("data")
axs[1].contourf(g1, g2, density_gauss, levels=12, cmap="Blues")
axs[1].scatter(X[:, 0], X[:, 1], s=2, alpha=0.3, color="k")
axs[1].set_title("density of the fitted Gaussian")
axs[2].scatter(samples[:, 0], samples[:, 1], s=4, alpha=0.6,
               color="tab:orange")
axs[2].set_title("samples from the Gaussian")
axs[3].contourf(g1, g2, density_kde, levels=12, cmap="Blues")
axs[3].set_title("a bump on every data point")
for ax in axs:
    ax.set_xlim(-1.6, 2.6)
    ax.set_ylim(-1.2, 1.7)
    ax.set_xlabel("$x_1$")
axs[0].set_ylabel("$x_2$")
plt.tight_layout()
plt.show()
```

The Gaussian gets the location and the overall spread right, but not the shape. It puts most of its probability between the two moons, where there are no data, and its samples do not look like the data at all. No choice of mean and covariance can repair this, because the contour lines of a Gaussian density are always ellipses.

The fourth panel shows the opposite extreme: a density that places a small bump on each of the 1000 data points. It follows the shape, but it does so by memorizing the data set. Evaluating it requires all data points, and in high dimensions this approach breaks down, because the number of points needed to cover the space grows exponentially with the dimension.

What we are after lies between the two: a model with a moderate number of parameters that is flexible enough to bend around the two moons.

## Examples of density estimation and generation tasks

- **Anomaly detection**: A point in a region of low density is unusual, for example an implausible combination of laboratory values.
- **Synthetic data**: Generating images, molecules or patient records that resemble real ones.
- **Missing values**: Filling in the unobserved part of a data point by sampling it given the observed part.
- **Scientific simulation**: Sampling the shapes that a protein can take.
- **Language models**: A language model assigns a probability to the next word given the previous words, and generates text by sampling from it.

## Geometric intuition

A density distributes one unit of **probability mass** over the space. It is high where data are frequent and low elsewhere, and its integral over the whole space is one. Raising the density in one region therefore means lowering it somewhere else.

This is what makes the task hard. It is easy to write down a flexible nonnegative function, such as the exponential of a neural network. But such a function does not integrate to one, and its **normalizing constant** is an integral over all of $\mathbb{R}^n$, which we usually cannot compute.

There is a second way to look at the problem. To generate data, we can start from simple random **noise** $\mathbf{z}$, for example from a standard Gaussian, and apply a function $g$ so that $\mathbf{x} = g(\mathbf{z})$ looks like data. The function has to move the probability mass from a round blob onto the two moons. Where $g$ compresses space, the density goes up; where it stretches space, the density goes down. How volumes change under a function is measured by the determinant of its Jacobian, which is one reason why determinants and Jacobians play a prominent role in the chapters that follow.

## Common model families

- **Parametric families and mixtures**: A Gaussian, or a weighted sum of several Gaussians. The normalizing constant is known, but the flexibility is limited. The components of a mixture can be read as clusters, which connects density estimation with {doc}`clustering <clustering>`.
- **Autoregressive models**: Write the density of a vector as a product of one-dimensional conditional densities, each of which is easy to normalize. Language models are of this type.
- **Normalizing flows**: Build $g$ from invertible functions, so that the density of $\mathbf{x} = g(\mathbf{z})$ can be computed exactly.
- **Latent-variable models**: Let $\mathbf{x}$ depend on unobserved variables $\mathbf{z}$. The density then is an integral over $\mathbf{z}$ that cannot be computed, and is replaced by a bound. The variational autoencoder is the best-known example.
- **Flow matching and diffusion models**: Transport noise to data continuously in time, along a velocity field that is learned from data.

## Density estimation in this book

Density estimation is where the three parts of this book meet. Fitting a density by **maximum likelihood** is an optimization problem. The obstacle is normalization, and each model family is a different way around it.

- Linear algebra tells us how linear maps change volume (**determinants**) and how to compute this cheaply.
- Calculus extends this to nonlinear maps (**Jacobians** and the **chain rule**), and provides the gradients for training.
- Probability theory provides the language: densities and how they change under functions, expectations, and a measure of the distance between two distributions.

The {doc}`final chapter <../chapter_generative/overview_generative>` puts these together. There we build a normalizing flow, a variational autoencoder and a flow-matching model, and fit each of them to the two moons.
