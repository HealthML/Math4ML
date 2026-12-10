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
# Block matrices and the Schur complement

Matrices in machine learning often come in blocks. The covariance matrix of two groups of variables consists of the covariances within each group and between the groups. A matrix of the form $\mathbf{W}\mathbf{W}^{\!\top\!} + \sigma^2\mathbf{I}$ is a low-rank matrix plus a multiple of the identity. The identities of this section allow us to compute determinants and inverses of such matrices block by block. We will use them for conditional Gaussian distributions and for latent-variable models.

Throughout, we consider a matrix

$$
\mathbf{M} = \begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{C} & \mathbf{D} \end{bmatrix}
$$

with square blocks $\mathbf{A} \in \mathbb{R}^{k \times k}$ and $\mathbf{D} \in \mathbb{R}^{m \times m}$.

## Block elimination

Gaussian elimination works with blocks in the same way as with numbers. If $\mathbf{A}$ is invertible, we can subtract $\mathbf{C}\mathbf{A}^{-1}$ times the first block row from the second and obtain a zero block in the lower left corner:

$$
\begin{bmatrix} \mathbf{I} & \mathbf{0} \\ -\mathbf{C}\mathbf{A}^{-1} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{C} & \mathbf{D} \end{bmatrix}
= \begin{bmatrix} \mathbf{A} & \mathbf{B} \\ \mathbf{0} & \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B} \end{bmatrix}
$$

The matrix that appears in the lower right corner,

$$
\mathbf{S} = \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B},
$$

is called the **Schur complement** of $\mathbf{A}$ in $\mathbf{M}$. Eliminating the block $\mathbf{B}$ in the same way with a column operation gives a factorization of $\mathbf{M}$ into three simple factors:

$$
\mathbf{M} = \begin{bmatrix} \mathbf{I} & \mathbf{0} \\ \mathbf{C}\mathbf{A}^{-1} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A} & \mathbf{0} \\ \mathbf{0} & \mathbf{S} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{A}^{-1}\mathbf{B} \\ \mathbf{0} & \mathbf{I} \end{bmatrix}
$$

Multiplying out the right-hand side confirms the identity.

:::{prf:proposition} Determinant and inverse of a block matrix
:label: prop-block-matrix-inverse
:nonumber:

Let $\mathbf{A}$ be invertible and $\mathbf{S} = \mathbf{D} - \mathbf{C}\mathbf{A}^{-1}\mathbf{B}$. Then

(i) $\det(\mathbf{M}) = \det(\mathbf{A})\det(\mathbf{S})$.

(ii) $\mathbf{M}$ is invertible exactly if $\mathbf{S}$ is invertible, and in this case

$$
\mathbf{M}^{-1} = \begin{bmatrix}
\mathbf{A}^{-1} + \mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{C}\mathbf{A}^{-1} & -\mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1} \\
-\mathbf{S}^{-1}\mathbf{C}\mathbf{A}^{-1} & \mathbf{S}^{-1}
\end{bmatrix} .
$$
:::

:::{prf:proof}
(i) The first and the third factor are block triangular with identity matrices on the diagonal, so their determinants are one. The factor in the middle has determinant $\det(\mathbf{A})\det(\mathbf{S})$. Both statements follow from the {prf:ref}`determinant of a block-triangular matrix <prop-block-triangular-determinant>`, and the claim follows from the product rule.

(ii) By (i), $\det(\mathbf{M}) \neq 0$ exactly if $\det(\mathbf{S}) \neq 0$. The inverse of a product is the product of the inverses in reverse order. The outer factors are inverted by changing the sign of their off-diagonal block, so

$$
\mathbf{M}^{-1} = \begin{bmatrix} \mathbf{I} & -\mathbf{A}^{-1}\mathbf{B} \\ \mathbf{0} & \mathbf{I} \end{bmatrix}
\begin{bmatrix} \mathbf{A}^{-1} & \mathbf{0} \\ \mathbf{0} & \mathbf{S}^{-1} \end{bmatrix}
\begin{bmatrix} \mathbf{I} & \mathbf{0} \\ -\mathbf{C}\mathbf{A}^{-1} & \mathbf{I} \end{bmatrix} .
$$

Multiplying out gives the stated matrix.
:::

Nothing distinguishes the first block from the second. If $\mathbf{D}$ is invertible, we can eliminate in the other direction and obtain the same statements with the Schur complement $\mathbf{T} = \mathbf{A} - \mathbf{B}\mathbf{D}^{-1}\mathbf{C}$ of $\mathbf{D}$:

$$
\begin{aligned}
\det(\mathbf{M}) &= \det(\mathbf{D})\det(\mathbf{T}), \\
\mathbf{M}^{-1} &= \begin{bmatrix}
\mathbf{T}^{-1} & -\mathbf{T}^{-1}\mathbf{B}\mathbf{D}^{-1} \\
-\mathbf{D}^{-1}\mathbf{C}\mathbf{T}^{-1} & \mathbf{D}^{-1} + \mathbf{D}^{-1}\mathbf{C}\mathbf{T}^{-1}\mathbf{B}\mathbf{D}^{-1}
\end{bmatrix} .
\end{aligned}
$$

## Low-rank updates

If both $\mathbf{A}$ and $\mathbf{D}$ are invertible, we have two expressions for the same determinant and two expressions for the same inverse. Comparing them gives two identities that are used constantly. We state them for the block matrix with $\mathbf{B} = -\mathbf{U}$, $\mathbf{C} = \mathbf{V}^{\!\top\!}$ and $\mathbf{D} = \mathbf{I}_k$, for which $\mathbf{S} = \mathbf{I}_k + \mathbf{V}^{\!\top\!}\mathbf{A}^{-1}\mathbf{U}$ and $\mathbf{T} = \mathbf{A} + \mathbf{U}\mathbf{V}^{\!\top\!}$.

:::{prf:proposition} Matrix determinant lemma and Woodbury identity
:label: prop-woodbury
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$ be invertible and $\mathbf{U}, \mathbf{V} \in \mathbb{R}^{n \times k}$. Then

$$
\det(\mathbf{A} + \mathbf{U}\mathbf{V}^{\!\top\!}) = \det(\mathbf{A})\det(\mathbf{I}_k + \mathbf{V}^{\!\top\!}\mathbf{A}^{-1}\mathbf{U}) .
$$

If one side is nonzero, then

$$
(\mathbf{A} + \mathbf{U}\mathbf{V}^{\!\top\!})^{-1} = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}\left(\mathbf{I}_k + \mathbf{V}^{\!\top\!}\mathbf{A}^{-1}\mathbf{U}\right)^{-1}\mathbf{V}^{\!\top\!}\mathbf{A}^{-1} .
$$
:::

:::{prf:proof}
The two expressions for the determinant of the block matrix are $\det(\mathbf{A})\det(\mathbf{S})$ and $\det(\mathbf{I}_k)\det(\mathbf{T}) = \det(\mathbf{T})$. For the second identity we compare the upper left blocks of the two expressions for the inverse: $\mathbf{T}^{-1} = \mathbf{A}^{-1} + \mathbf{A}^{-1}\mathbf{B}\mathbf{S}^{-1}\mathbf{C}\mathbf{A}^{-1}$, and insert $\mathbf{B} = -\mathbf{U}$ and $\mathbf{C} = \mathbf{V}^{\!\top\!}$.
:::

The matrix $\mathbf{U}\mathbf{V}^{\!\top\!}$ has rank at most $k$. The proposition says that after such a low-rank change of $\mathbf{A}$ we only have to deal with a $k \times k$ matrix. This pays off when $k$ is much smaller than $n$ and $\mathbf{A}$ is easy to invert. The most important case for us is

$$
\begin{aligned}
\det(\sigma^2\mathbf{I}_n + \mathbf{W}\mathbf{W}^{\!\top\!}) &= \sigma^{2(n-k)}\det(\sigma^2\mathbf{I}_k + \mathbf{W}^{\!\top\!}\mathbf{W}), \\
(\sigma^2\mathbf{I}_n + \mathbf{W}\mathbf{W}^{\!\top\!})^{-1} &= \frac{1}{\sigma^2}\left(\mathbf{I}_n - \mathbf{W}(\sigma^2\mathbf{I}_k + \mathbf{W}^{\!\top\!}\mathbf{W})^{-1}\mathbf{W}^{\!\top\!}\right)
\end{aligned}
$$

for $\mathbf{W} \in \mathbb{R}^{n \times k}$. Matrices of this form are the covariance matrices of {doc}`latent-variable models <../chapter_generative/latent_variable_models>`, in which $k$ hidden variables explain $n$ observed ones.

```{code-cell} ipython3
import numpy as np

rng = np.random.default_rng(0)
n, k, sigma2 = 200, 3, 0.5
W = rng.normal(size=(n, k))
C = sigma2 * np.eye(n) + W @ W.T              # n x n
small = sigma2 * np.eye(k) + W.T @ W          # k x k

logdet_direct = np.linalg.slogdet(C)[1]
logdet_lemma = (n - k) * np.log(sigma2) + np.linalg.slogdet(small)[1]
inverse_woodbury = (np.eye(n) - W @ np.linalg.solve(small, W.T)) / sigma2

print(f"log det, n x n matrix : {logdet_direct:.8f}")
print(f"log det, k x k matrix : {logdet_lemma:.8f}")
difference = np.abs(np.linalg.inv(C) - inverse_woodbury).max()
print(f"largest entry of |C^-1 - Woodbury| : {difference:.1e}")
```

## Symmetric positive definite block matrices

Now let $\mathbf{M}$ be symmetric, that is, $\mathbf{A}$ and $\mathbf{D}$ are symmetric and $\mathbf{C} = \mathbf{B}^{\!\top\!}$.

:::{prf:proposition} Schur complement of a positive definite matrix
:label: prop-schur-positive-definite
:nonumber:

A symmetric block matrix $\mathbf{M}$ is positive definite exactly if $\mathbf{A}$ and the Schur complement $\mathbf{S} = \mathbf{D} - \mathbf{B}^{\!\top\!}\mathbf{A}^{-1}\mathbf{B}$ are positive definite.
:::

:::{prf:proof}
If $\mathbf{M}$ is positive definite, then so is $\mathbf{A}$, as we see from vectors $\mathbf{x}$ whose second block is zero. In both directions of the claim, $\mathbf{A}$ is therefore invertible, and we may use the factorization above. For symmetric $\mathbf{M}$ it reads $\mathbf{M} = \mathbf{L}\operatorname{diag}(\mathbf{A}, \mathbf{S})\,\mathbf{L}^{\!\top\!}$ with an invertible matrix $\mathbf{L}$, where $\operatorname{diag}(\mathbf{A}, \mathbf{S})$ denotes the block-diagonal matrix in the middle. For $\mathbf{x} \neq \mathbf{0}$ let $\mathbf{y} = \mathbf{L}^{\!\top\!}\mathbf{x}$, with blocks $\mathbf{y}_1$ and $\mathbf{y}_2$. Then $\mathbf{y} \neq \mathbf{0}$ and

$$
\mathbf{x}^{\!\top\!}\mathbf{M}\mathbf{x} = \mathbf{y}_1^{\!\top\!}\mathbf{A}\mathbf{y}_1 + \mathbf{y}_2^{\!\top\!}\mathbf{S}\mathbf{y}_2 .
$$

Since $\mathbf{L}^{\!\top\!}$ is invertible, $\mathbf{y}$ runs through all nonzero vectors when $\mathbf{x}$ does. The right-hand side is positive for all of them exactly if $\mathbf{A}$ and $\mathbf{S}$ are both positive definite.
:::

This is the linear algebra behind {doc}`conditional Gaussian distributions <../chapter_probability/gaussian>`. Let $\mathbf{\Sigma}$ be a positive definite covariance matrix with blocks $\mathbf{\Sigma}_{11}, \mathbf{\Sigma}_{12}, \mathbf{\Sigma}_{21}, \mathbf{\Sigma}_{22}$, and let $\mathbf{\Lambda} = \mathbf{\Sigma}^{-1}$ be the precision matrix with blocks $\mathbf{\Lambda}_{11}, \mathbf{\Lambda}_{12}, \mathbf{\Lambda}_{21}, \mathbf{\Lambda}_{22}$. Reading off the first block row of the inverse, in the form that eliminates the second block, gives

$$
\mathbf{\Lambda}_{11}^{-1} = \mathbf{\Sigma}_{11} - \mathbf{\Sigma}_{12}\mathbf{\Sigma}_{22}^{-1}\mathbf{\Sigma}_{21},
\qquad
\mathbf{\Lambda}_{11}^{-1}\mathbf{\Lambda}_{12} = -\mathbf{\Sigma}_{12}\mathbf{\Sigma}_{22}^{-1} .
$$

The first matrix is the covariance of the first group of variables given the second one. It is a Schur complement of a positive definite matrix and hence itself positive definite, as a covariance matrix should be.
