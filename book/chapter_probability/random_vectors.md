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
# Random vectors

So far we have been talking about **univariate distributions**, that is,
distributions of single variables. But we can also talk about
**multivariate distributions** which give distributions of **random
vectors**:

$$\mathbf{X} = \begin{bmatrix}X_1 \\ \vdots \\ X_n\end{bmatrix}$$ 

In machine learning, a random vector typically models one data point with $n$ features.
The
summarizing quantities we have discussed for single variables have
natural generalizations to the multivariate case.

## Expectation and covariance matrix

Expectation of a random vector is simply the expectation applied to each
component:

$$\boldsymbol{\mu} = \mathbb{E}[\mathbf{X}] = \begin{bmatrix}\mathbb{E}[X_1] \\ \vdots \\ \mathbb{E}[X_n]\end{bmatrix}$$

In the same way, the expectation of a random matrix is the matrix of the expectations of its entries.

The variance is generalized by the **covariance matrix**:

$$\begin{aligned}
\mathbf{\Sigma} &= \mathbb{E}[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}] \\
&= \begin{bmatrix}
\operatorname{Var}(X_1) & \operatorname{Cov}(X_1, X_2) & \dots & \operatorname{Cov}(X_1, X_n) \\
\operatorname{Cov}(X_2, X_1) & \operatorname{Var}(X_2) & \dots & \operatorname{Cov}(X_2, X_n) \\
\vdots & \vdots & \ddots & \vdots \\
\operatorname{Cov}(X_n, X_1) & \operatorname{Cov}(X_n, X_2) & \dots & \operatorname{Var}(X_n)
\end{bmatrix}
\end{aligned}$$

That is, $\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$. We also write $\operatorname{Cov}(\mathbf{X})$ for the covariance matrix of $\mathbf{X}$.
Multiplying out the product and using the linearity of expectation gives the multivariate version of the formula $\operatorname{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$:

$$\mathbf{\Sigma} = \mathbb{E}[\mathbf{X}\mathbf{X}^{\!\top\!}] - \boldsymbol{\mu}\boldsymbol{\mu}^{\!\top\!}$$

Since covariance is symmetric in its arguments, the covariance matrix is
also symmetric. It's also positive semi-definite: for any $\mathbf{x}$,

$$\begin{aligned}
\mathbf{x}^{\!\top\!}\mathbf{\Sigma}\mathbf{x}
&= \mathbf{x}^{\!\top\!}\,\mathbb{E}[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}]\,\mathbf{x} \\
&= \mathbb{E}[\mathbf{x}^{\!\top\!}(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}\mathbf{x}] \\
&= \mathbb{E}[((\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}\mathbf{x})^2] \geq 0
\end{aligned}$$

All the results on symmetric and positive semi-definite matrices from the chapter on matrix analysis therefore apply to covariance matrices. We will use several of them below.

## Linear transformations

Much of what we do with data consists of linear operations: we center and rescale features, project onto a few directions, or multiply by a weight matrix. The following rule tells us what happens to mean and covariance.

:::{prf:proposition} Mean and covariance under affine transformations
:label: prop-affine-transformation-random-vector
:nonumber:

Let $\mathbf{X}$ be a random vector in $\mathbb{R}^n$ with mean $\boldsymbol{\mu}$ and covariance matrix $\mathbf{\Sigma}$, and let $\mathbf{A} \in \mathbb{R}^{m \times n}$ and $\mathbf{b} \in \mathbb{R}^m$. Then the random vector $\mathbf{Y} = \mathbf{A}\mathbf{X} + \mathbf{b}$ has

$$\mathbb{E}[\mathbf{Y}] = \mathbf{A}\boldsymbol{\mu} + \mathbf{b} \qquad\text{and}\qquad \operatorname{Cov}(\mathbf{Y}) = \mathbf{A}\mathbf{\Sigma}\mathbf{A}^{\!\top\!} .$$
:::

:::{prf:proof}
The $i$-th component of $\mathbf{Y}$ is $Y_i = \sum_{j=1}^n A_{ij}X_j + b_i$. By the linearity of expectation, $\mathbb{E}[Y_i] = \sum_{j=1}^n A_{ij}\mu_j + b_i$, which is the $i$-th component of $\mathbf{A}\boldsymbol{\mu} + \mathbf{b}$.

For the covariance, note that $\mathbf{Y} - \mathbb{E}[\mathbf{Y}] = \mathbf{A}(\mathbf{X} - \boldsymbol{\mu})$. Every entry of the matrix $\mathbf{A}(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}\mathbf{A}^{\!\top\!}$ is a linear combination of the entries of $(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}$ with constant coefficients, so linearity of expectation allows us to move the constant matrices out of the expectation:

$$\begin{aligned}
\operatorname{Cov}(\mathbf{Y}) &= \mathbb{E}\left[\mathbf{A}(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}\mathbf{A}^{\!\top\!}\right] \\
&= \mathbf{A}\,\mathbb{E}\left[(\mathbf{X} - \boldsymbol{\mu})(\mathbf{X} - \boldsymbol{\mu})^{\!\top\!}\right]\mathbf{A}^{\!\top\!} = \mathbf{A}\mathbf{\Sigma}\mathbf{A}^{\!\top\!} .
\end{aligned}$$
:::

The most important special case is a single linear combination $\mathbf{w}^{\!\top\!}\mathbf{X} = \sum_i w_iX_i$ of the components, where $\mathbf{A} = \mathbf{w}^{\!\top\!}$ is a row vector:

$$\mathbb{E}[\mathbf{w}^{\!\top\!}\mathbf{X}] = \mathbf{w}^{\!\top\!}\boldsymbol{\mu}, \qquad \operatorname{Var}(\mathbf{w}^{\!\top\!}\mathbf{X}) = \mathbf{w}^{\!\top\!}\mathbf{\Sigma}\mathbf{w} .$$

This is the formula for the variance of a sum from the previous section, written with the covariance matrix. It also gives the quadratic form of the covariance matrix a meaning: $\mathbf{w}^{\!\top\!}\mathbf{\Sigma}\mathbf{w}$ is the variance of the data in the direction $\mathbf{w}$. Since variances are nonnegative, we see once more that $\mathbf{\Sigma}$ is positive semi-definite.

### When is the covariance matrix invertible?

The covariance matrix is positive definite exactly if $\operatorname{Var}(\mathbf{w}^{\!\top\!}\mathbf{X}) > 0$ for every $\mathbf{w} \neq \mathbf{0}$.
It fails to be positive definite, and is then not invertible, exactly if there is a $\mathbf{w} \neq \mathbf{0}$ for which the linear combination $\mathbf{w}^{\!\top\!}\mathbf{X}$ has variance zero, that is, for which $\mathbf{w}^{\!\top\!}\mathbf{X}$ is constant with probability one.
This happens when the features are redundant, for example if one feature is the sum of two others, if the same quantity is recorded in two different units, or if a categorical variable is encoded by indicator variables that always sum to one.

If $\mathbf{\Sigma}$ is invertible, its inverse $\mathbf{\Sigma}^{-1}$ is
sometimes called the **precision matrix**. We will meet it in the density of the Gaussian distribution.

## Principal directions and whitening

Since $\mathbf{\Sigma}$ is symmetric, the {prf:ref}`spectral theorem <trm-spectral-decomposition>` gives a decomposition $\mathbf{\Sigma} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$ with an orthogonal matrix $\mathbf{Q}$ of eigenvectors $\mathbf{q}_1, \dots, \mathbf{q}_n$ and eigenvalues $\lambda_1 \geq \dots \geq \lambda_n \geq 0$.
Both have a statistical meaning.

**Directions of largest and smallest variance.** For a unit vector $\mathbf{w}$, the variance $\mathbf{w}^{\!\top\!}\mathbf{\Sigma}\mathbf{w}$ of the data in direction $\mathbf{w}$ lies {prf:ref}`between the smallest and the largest eigenvalue <trm-bound-Rayleigh-quotient>` of $\mathbf{\Sigma}$. The variance is largest in the direction of the eigenvector $\mathbf{q}_1$, where it equals $\lambda_1$. This direction is called the first **principal direction**. Finding it from data is the goal of {doc}`principal components analysis <../chapter_decompositions/pca>`.

**Decorrelation.** Applying the proposition with $\mathbf{A} = \mathbf{Q}^{\!\top\!}$ and $\mathbf{b} = -\mathbf{Q}^{\!\top\!}\boldsymbol{\mu}$ shows that the random vector

$$\mathbf{Y} = \mathbf{Q}^{\!\top\!}(\mathbf{X} - \boldsymbol{\mu}) \qquad\text{has}\qquad \mathbb{E}[\mathbf{Y}] = \mathbf{0}, \quad \operatorname{Cov}(\mathbf{Y}) = \mathbf{Q}^{\!\top\!}\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}\mathbf{Q} = \mathbf{\Lambda} .$$

In the coordinate system of the eigenvectors, the components are uncorrelated, and their variances are the eigenvalues.

**Total variance.** The sum of the variances of the components is the trace of the covariance matrix, which equals the sum of its eigenvalues:

$$\mathbb{E}\left[\|\mathbf{X} - \boldsymbol{\mu}\|_2^2\right] = \sum_{i=1}^n \operatorname{Var}(X_i) = \operatorname{tr}(\mathbf{\Sigma}) = \sum_{i=1}^n \lambda_i .$$

The ratio $\lambda_i / \operatorname{tr}(\mathbf{\Sigma})$ is therefore the fraction of the total variance that lies in the $i$-th principal direction.

**Whitening.** If $\mathbf{\Sigma}$ is positive definite, we can additionally rescale each coordinate by $\lambda_i^{-1/2}$:

$$\mathbf{Z} = \mathbf{\Lambda}^{-\frac{1}{2}}\mathbf{Q}^{\!\top\!}(\mathbf{X} - \boldsymbol{\mu}) \qquad\text{has}\qquad \mathbb{E}[\mathbf{Z}] = \mathbf{0}, \quad \operatorname{Cov}(\mathbf{Z}) = \mathbf{\Lambda}^{-\frac{1}{2}}\mathbf{\Lambda}\mathbf{\Lambda}^{-\frac{1}{2}} = \mathbf{I} .$$

A random vector with uncorrelated components of variance one is called *white*, and the transformation is called **whitening**. It is a common preprocessing step.

**Generating correlated random vectors.** Reading the proposition in the other direction tells us how to generate a random vector with a prescribed mean and covariance. If $\mathbf{Z}$ has mean zero and covariance $\mathbf{I}$, and $\mathbf{L}$ is any matrix with $\mathbf{L}\mathbf{L}^{\!\top\!} = \mathbf{\Sigma}$, then

$$\mathbf{X} = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z} \qquad\text{has}\qquad \mathbb{E}[\mathbf{X}] = \boldsymbol{\mu}, \quad \operatorname{Cov}(\mathbf{X}) = \mathbf{L}\mathbf{I}\mathbf{L}^{\!\top\!} = \mathbf{\Sigma} .$$

Possible choices are $\mathbf{L} = \mathbf{Q}\mathbf{\Lambda}^{\frac{1}{2}}$ or, for positive definite $\mathbf{\Sigma}$, the lower triangular Cholesky factor that `np.linalg.cholesky` computes. This is how random number generators produce correlated samples from independent ones.

## Covariance between two random vectors

For two random vectors $\mathbf{X}$ in $\mathbb{R}^n$ and $\mathbf{Y}$ in $\mathbb{R}^m$, the **cross-covariance matrix** collects the covariances between all components of $\mathbf{X}$ and all components of $\mathbf{Y}$:

$$\operatorname{Cov}(\mathbf{X}, \mathbf{Y}) = \mathbb{E}\left[(\mathbf{X} - \mathbb{E}[\mathbf{X}])(\mathbf{Y} - \mathbb{E}[\mathbf{Y}])^{\!\top\!}\right] \in \mathbb{R}^{n \times m} .$$

Its entries are $[\operatorname{Cov}(\mathbf{X}, \mathbf{Y})]_{ij} = \operatorname{Cov}(X_i, Y_j)$. The covariance matrix is the special case $\operatorname{Cov}(\mathbf{X}) = \operatorname{Cov}(\mathbf{X}, \mathbf{X})$. The same argument as in the proof above shows the multivariate version of bilinearity,

$$\operatorname{Cov}(\mathbf{A}\mathbf{X} + \mathbf{a}, \mathbf{B}\mathbf{Y} + \mathbf{b}) = \mathbf{A}\operatorname{Cov}(\mathbf{X}, \mathbf{Y})\,\mathbf{B}^{\!\top\!},$$

and for two random vectors of the same dimension

$$\operatorname{Cov}(\mathbf{X} + \mathbf{Y}) = \operatorname{Cov}(\mathbf{X}) + \operatorname{Cov}(\mathbf{Y}) + \operatorname{Cov}(\mathbf{X}, \mathbf{Y}) + \operatorname{Cov}(\mathbf{Y}, \mathbf{X}) .$$

If $\mathbf{X}$ and $\mathbf{Y}$ are uncorrelated, meaning $\operatorname{Cov}(\mathbf{X}, \mathbf{Y}) = \mathbf{0}$, the covariance matrices simply add. This is the situation in models of the form signal plus independent noise.

## Estimating mean and covariance from data

Suppose we have $N$ observations $\mathbf{x}_1, \dots, \mathbf{x}_N \in \mathbb{R}^n$ of a random vector, which we arrange as the rows of a data matrix $\mathbf{X} \in \mathbb{R}^{N \times n}$.
Replacing expectations by averages gives the **sample mean** and the **sample covariance matrix**

$$\bar{\mathbf{x}} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i, \qquad \mathbf{S} = \frac{1}{N-1}\sum_{i=1}^N (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^{\!\top\!} = \frac{1}{N-1}\mathbf{X}_c^{\!\top\!}\mathbf{X}_c,$$

where $\mathbf{X}_c$ is the centered data matrix with rows $(\mathbf{x}_i - \bar{\mathbf{x}})^{\!\top\!}$.
Three remarks:

* Up to the factor $\frac{1}{N-1}$, $\mathbf{S}$ is a Gram matrix. It is therefore symmetric and {prf:ref}`positive semi-definite <trm-gram-matrices>`, like the true covariance matrix.
* The transformation rule holds exactly for sample quantities: if $\mathbf{y}_i = \mathbf{A}\mathbf{x}_i + \mathbf{b}$, then $\bar{\mathbf{y}} = \mathbf{A}\bar{\mathbf{x}} + \mathbf{b}$ and $\mathbf{S}_y = \mathbf{A}\mathbf{S}_x\mathbf{A}^{\!\top\!}$.
* The rank of $\mathbf{S}$ is at most $\min(n, N-1)$. It cannot exceed the rank of $\mathbf{X}_c$, and the $N$ rows of $\mathbf{X}_c$ sum to zero, so at most $N - 1$ of them are linearly independent. If we have fewer observations than features, $\mathbf{S}$ is singular even if the true covariance matrix is positive definite. This situation is common in machine learning, for example for genetic or image data. A simple remedy is to use $\mathbf{S} + \epsilon\mathbf{I}$ with a small $\epsilon > 0$, which is {prf:ref}`positive definite <trm-A-plus-eps>`.

The following code generates correlated samples, estimates mean and covariance, and checks the transformation rule.
Note the argument `rowvar=False`: by default `np.cov` expects one *variable* per row, whereas data matrices in machine learning usually have one *observation* per row.

```{code-cell} ipython3
import numpy as np

rng = np.random.default_rng(0)
mu = np.array([1.0, 2.0])
Sigma = np.array([[2.0, 1.2],
                  [1.2, 1.0]])

# generate correlated samples from uncorrelated ones:
# x = mu + L z with L L^T = Sigma
N = 2000
L = np.linalg.cholesky(Sigma)
Z = rng.normal(size=(N, 2))   # rows: uncorrelated components, variance one
X = mu + Z @ L.T              # rows: observations of the random vector

x_bar = X.mean(axis=0)
X_c = X - x_bar
S = X_c.T @ X_c / (N - 1)

print("sample mean       :", np.round(x_bar, 3))
print("sample covariance :", np.round(S, 3).tolist())
print("same as np.cov    :", np.allclose(S, np.cov(X, rowvar=False)))

# affine transformation y = A x + b from 2 to 3 dimensions
A = np.array([[1.0, -1.0],
              [0.5,  2.0],
              [3.0,  0.0]])
b = np.array([0.0, 1.0, -1.0])
Y = X @ A.T + b
S_y = np.cov(Y, rowvar=False)
same_mean = np.allclose(Y.mean(axis=0), A @ x_bar + b)
same_covariance = np.allclose(S_y, A @ S @ A.T)
print("mean of A x + b       = A x_bar + b :", same_mean)
print("covariance of A x + b = A S A^T     :", same_covariance)
print("rank of the 3 x 3 covariance matrix :", np.linalg.matrix_rank(S_y))
```

The three components of $\mathbf{A}\mathbf{x} + \mathbf{b}$ are linear functions of only two underlying variables, so their covariance matrix has rank two and is not invertible.

The next plot shows the samples together with the principal directions of the sample covariance matrix, and the same samples after whitening.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt

eigenvalues, Q = np.linalg.eigh(S)        # ascending order
Q = Q * np.where(Q[0] < 0, -1.0, 1.0)     # fix the signs for plotting
# whitened samples: the rows are Lambda^{-1/2} Q^T (x - x_bar)
W = (X_c @ Q) / np.sqrt(eigenvalues)

fig, axs = plt.subplots(1, 2, figsize=(11, 5))
axs[0].scatter(X[:, 0], X[:, 1], s=4, alpha=0.3)
for i, color in zip([1, 0], ["tab:red", "tab:orange"]):
    j = 2 - i                             # index in descending order
    axis = 2 * np.sqrt(eigenvalues[i]) * Q[:, i]
    label = (rf"$2\sqrt{{\lambda_{j}}}\,\mathbf{{q}}_{j}$, "
             rf"$\lambda_{j} = {eigenvalues[i]:.2f}$")
    axs[0].annotate("", xy=x_bar + axis, xytext=x_bar,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
    axs[0].plot([], [], color=color, lw=2.5, label=label)
axs[0].plot(*x_bar, "k+", ms=12, mew=2, label="sample mean")
axs[0].set_title("samples and principal directions")
axs[0].set_xlim(-4, 6)
axs[0].set_ylim(-3, 7)
axs[0].legend(loc="upper left")
axs[1].scatter(W[:, 0], W[:, 1], s=4, alpha=0.3)
axs[1].set_title("after whitening: sample covariance = identity")
axs[1].set_xlim(-5, 5)
axs[1].set_ylim(-5, 5)
for ax in axs:
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

S_white = np.cov(W, rowvar=False)
print("sample covariance after whitening:", np.round(S_white, 3).tolist())
```

Finally, we look at what happens with fewer observations than features.

```{code-cell} ipython3
N_small, n = 5, 8
X_small = rng.normal(size=(N_small, n))   # true covariance: identity
S_small = np.cov(X_small, rowvar=False)
rank = np.linalg.matrix_rank(S_small)
smallest = np.linalg.eigvalsh(S_small + 0.1 * np.eye(n)).min()

print(f"{N_small} observations of {n} features: rank of S = {rank}")
print(f"smallest eigenvalue of S + 0.1 I: {smallest:.3f}")
```

With five observations, the sample covariance matrix has rank four, although the true covariance matrix has rank eight. Adding a small multiple of the identity makes it positive definite.

In the next sections we will look at functions of random vectors and at joint distributions, and then at the most important multivariate distribution, the Gaussian, which is completely described by its mean vector and its covariance matrix.
