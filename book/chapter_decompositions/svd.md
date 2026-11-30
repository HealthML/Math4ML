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
# Singular value decomposition

Singular value decomposition (SVD) is a widely applicable tool in linear
algebra. Its strength stems partially from the fact that *every matrix*
$\mathbf{A}$ has an SVD (even non-square
matrices)!

The decomposition of $\mathbf{A}\in \mathbb{R}^{m \times n}$ goes as follows:

$$\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$$

where
$\mathbf{U} \in \mathbb{R}^{m \times m}$ and
$\mathbf{V} \in \mathbb{R}^{n \times n}$ are orthogonal matrices and
$\mathbf{\Sigma} \in \mathbb{R}^{m \times n}$ is a diagonal matrix with
the **singular values** of $\mathbf{A}$ (denoted $\sigma_i$) on its
diagonal.

By convention, the singular values are given in non-increasing order,
i.e.

$$\sigma_1 \geq \sigma_2 \geq \dots \geq \sigma_{\min(m,n)} \geq 0$$

Only the first $r$ singular values are nonzero, where $r$ is the rank of
$\mathbf{A}$. We will prove this below.

Observe that the SVD factors provide eigendecompositions for
$\mathbf{A}^{\!\top\!}\mathbf{A}$ and $\mathbf{A}\mathbf{A}^{\!\top\!}$:

$$\begin{aligned}
\mathbf{A}^{\!\top\!}\mathbf{A} &= (\mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!})^{\!\top\!}\mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!} = \mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{U}^{\!\top\!}\mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!} = \mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{\Sigma}\mathbf{V}^{\!\top\!} \\
\mathbf{A}\mathbf{A}^{\!\top\!} &= \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}(\mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!})^{\!\top\!} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}\mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{U}^{\!\top\!} = \mathbf{U}\mathbf{\Sigma}\mathbf{\Sigma}^{\!\top\!}\mathbf{U}^{\!\top\!}
\end{aligned}$$

It follows immediately that the columns of $\mathbf{V}$
(the **right-singular vectors** of $\mathbf{A}$) are eigenvectors of
$\mathbf{A}^{\!\top\!}\mathbf{A}$, and the columns of $\mathbf{U}$ (the
**left-singular vectors** of $\mathbf{A}$) are eigenvectors of
$\mathbf{A}\mathbf{A}^{\!\top\!}$.

The matrices $\mathbf{\Sigma}^{\top}\mathbf{\Sigma}$ and
$\mathbf{\Sigma}\mathbf{\Sigma}^{\!\top\!}$ are not necessarily the same
size, but both are diagonal with the squared singular values
$\sigma_i^2$ on the diagonal (plus possibly some zeros). Thus the
singular values of $\mathbf{A}$ are the square roots of the eigenvalues
of $\mathbf{A}^{\!\top\!}\mathbf{A}$ (or equivalently, of
$\mathbf{A}\mathbf{A}^{\!\top\!}$).

## Existence of the SVD

The observation above tells us where to look for the factors of an SVD: the matrix $\mathbf{V}$ has to consist of eigenvectors of $\mathbf{A}^{\!\top\!}\mathbf{A}$.
Since $\mathbf{A}^{\!\top\!}\mathbf{A}$ is symmetric, the spectral theorem provides these eigenvectors, and the rest of the decomposition can be constructed from them.

:::{prf:theorem} Existence of the singular value decomposition
:label: thm-svd-existence
:nonumber:

Every matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ has a singular value decomposition

$$\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$$

with orthogonal matrices $\mathbf{U} \in \mathbb{R}^{m \times m}$ and $\mathbf{V} \in \mathbb{R}^{n \times n}$, and a diagonal matrix $\mathbf{\Sigma} \in \mathbb{R}^{m \times n}$ with diagonal entries $\sigma_1 \geq \sigma_2 \geq \dots \geq \sigma_{\min(m,n)} \geq 0$.
The singular values are uniquely determined by $\mathbf{A}$.
:::

:::{prf:proof}

**Step 1: the right-singular vectors.**
The matrix $\mathbf{A}^{\!\top\!}\mathbf{A} \in \mathbb{R}^{n \times n}$ is symmetric and {prf:ref}`positive semi-definite <trm-gram-matrices>`.
By the {prf:ref}`spectral theorem <trm-spectral-decomposition>` there is an orthonormal basis $\mathbf{v}_1, \dots, \mathbf{v}_n$ of $\mathbb{R}^n$ consisting of eigenvectors of $\mathbf{A}^{\!\top\!}\mathbf{A}$, and all eigenvalues are {prf:ref}`nonnegative <trm-psd-eigenvalues>`.
We order them such that $\lambda_1 \geq \lambda_2 \geq \dots \geq \lambda_n \geq 0$, let $r$ be the number of positive eigenvalues, and define $\sigma_i = \sqrt{\lambda_i}$.

**Step 2: the left-singular vectors.**
For $i = 1, \dots, r$ we define

$$\mathbf{u}_i = \frac{1}{\sigma_i}\mathbf{A}\mathbf{v}_i .$$

These vectors are orthonormal, because for $i, j \leq r$

$$\mathbf{u}_i^{\!\top\!}\mathbf{u}_j = \frac{\mathbf{v}_i^{\!\top\!}\mathbf{A}^{\!\top\!}\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \frac{\lambda_j\,\mathbf{v}_i^{\!\top\!}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij} .$$

Since there cannot be more than $m$ orthonormal vectors in $\mathbb{R}^m$, this shows $r \leq m$.
We extend $\mathbf{u}_1, \dots, \mathbf{u}_r$ to an orthonormal basis $\mathbf{u}_1, \dots, \mathbf{u}_m$ of $\mathbb{R}^m$ (for example with the Gram-Schmidt procedure).

**Step 3: the decomposition.**
Let $\mathbf{U}$ and $\mathbf{V}$ be the matrices with columns $\mathbf{u}_1, \dots, \mathbf{u}_m$ and $\mathbf{v}_1, \dots, \mathbf{v}_n$, and let $\mathbf{\Sigma} \in \mathbb{R}^{m \times n}$ have the entries $\Sigma_{ii} = \sigma_i$ for $i \leq r$ and zeros everywhere else.
By construction, $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ for $i \leq r$. For $i > r$ we have

$$\|\mathbf{A}\mathbf{v}_i\|_2^2 = \mathbf{v}_i^{\!\top\!}\mathbf{A}^{\!\top\!}\mathbf{A}\mathbf{v}_i = \lambda_i = 0,$$

and therefore $\mathbf{A}\mathbf{v}_i = \mathbf{0}$.
The $i$-th column of $\mathbf{U}\mathbf{\Sigma}$ is $\sigma_i\mathbf{u}_i$ for $i \leq r$ and $\mathbf{0}$ for $i > r$, so that $\mathbf{A}\mathbf{V} = \mathbf{U}\mathbf{\Sigma}$.
Multiplying from the right with $\mathbf{V}^{\!\top\!}$ gives $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$.

**Uniqueness of the singular values.**
We have seen above that for any SVD, the squared singular values are the $\min(m,n)$ largest eigenvalues of $\mathbf{A}^{\!\top\!}\mathbf{A}$, counted with multiplicity. These do not depend on the choice of the decomposition.
:::

The singular *vectors* are not unique. We can always flip the signs of $\mathbf{u}_i$ and $\mathbf{v}_i$ together, and if a singular value occurs several times, there is even more freedom.

For a symmetric positive semi-definite matrix, the spectral decomposition $\mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$ with the eigenvalues sorted in decreasing order is an SVD with $\mathbf{U} = \mathbf{V} = \mathbf{Q}$. The SVD extends the spectral decomposition to all matrices, at the price of using two different orthonormal bases, one for the input space $\mathbb{R}^n$ and one for the output space $\mathbb{R}^m$.

## Geometric interpretation

The proof contains the central property of the singular vectors:

$$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i .$$

The matrix $\mathbf{A}$ maps the orthonormal basis $\mathbf{v}_1, \dots, \mathbf{v}_n$ of the input space to mutually orthogonal vectors in the output space, and $\sigma_i$ is the factor by which the direction $\mathbf{v}_i$ is stretched.
Read from right to left, the three factors of $\mathbf{A}\mathbf{x} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}\mathbf{x}$ act as follows:

1. $\mathbf{V}^{\!\top\!}\mathbf{x}$ computes the coordinates of $\mathbf{x}$ in the basis of the right-singular vectors (a rotation or reflection of the input space),
2. $\mathbf{\Sigma}$ scales the $i$-th coordinate by $\sigma_i$ and adapts the number of coordinates from $n$ to $m$,
3. $\mathbf{U}$ uses the result as coordinates in the basis of the left-singular vectors (a rotation or reflection of the output space).

As a consequence, $\mathbf{A}$ maps the unit ball to an ellipsoid with half-axes $\sigma_i\mathbf{u}_i$ (which is flat in the directions with $\sigma_i = 0$). If $\mathbf{A}$ is square and invertible, the unit sphere is mapped to the surface of this ellipsoid.
The following plot shows this for the non-symmetric matrix $\begin{bmatrix}1.5 & 0.5 \\ 0.1 & 1.2\end{bmatrix}$ from the section on symmetric matrices. Its eigenvectors did not point along the axes of the ellipse. The singular vectors do.

```{code-cell} ipython3
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

A = np.array([[1.5, 0.5], [0.1, 1.2]])
U, s, Vt = np.linalg.svd(A)
V = Vt.T
# singular vectors are unique only up to sign:
# choose the signs such that the first row of V is positive
signs = np.where(V[0] < 0, -1.0, 1.0)
U, V = U * signs, V * signs

theta = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(theta), np.sin(theta)])
ellipse = A @ circle
colors = ["tab:blue", "tab:orange"]

fig, axs = plt.subplots(1, 2, figsize=(11, 5))
axs[0].plot(circle[0], circle[1], "k--", lw=1)
axs[1].plot(ellipse[0], ellipse[1], "r-", lw=1.5)
def arrow(ax, tip, label_position, label, color):
    ax.annotate("", xy=tip, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=color, lw=2.5))
    ax.text(*label_position, label, color=color, fontsize=13,
            ha="center", va="center")

for i in range(2):
    arrow(axs[0], V[:, i], 1.17 * V[:, i],
          rf"$\mathbf{{v}}_{i+1}$", colors[i])
    arrow(axs[1], s[i] * U[:, i], (s[i] + 0.25) * U[:, i],
          rf"$\sigma_{i+1}\mathbf{{u}}_{i+1}$", colors[i])
axs[0].set_title("unit circle with right-singular vectors")
axs[1].set_title(r"image under $\mathbf{A}$, "
                 r"where $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$")
for ax in axs:
    ax.set_aspect("equal")
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
plt.tight_layout()
plt.show()

print("singular values:", np.round(s, 3))
print("A v_i = sigma_i u_i:", np.allclose(A @ V, U * s))
```

## Some useful matrix identities

In the following, we present a number of important identities for the SVD.

### Matrix-vector product as linear combination of matrix columns

:::{prf:proposition} Matrix-vector product as linear combination of columns
:label: prop-matrix-vector-product
:nonumber:

Let $\mathbf{x} \in \mathbb{R}^n$ be a vector and
$\mathbf{A} \in \mathbb{R}^{m \times n}$ a matrix with columns
$\mathbf{a}_1, \dots, \mathbf{a}_n$. 

Then

$$\mathbf{A}\mathbf{x} = \sum_{i=1}^n x_i\mathbf{a}_i$$
:::

This identity is extremely useful in understanding linear operators in
terms of their matrices' columns. 
The proof is very simple (consider
each element of $\mathbf{A}\mathbf{x}$ individually and expand by
definitions) but it is a good exercise to convince yourself.

### Sum of outer products as matrix-matrix product

An **outer product** is an expression of the form
$\mathbf{a}\mathbf{b}^{\!\top\!}$, where $\mathbf{a} \in \mathbb{R}^m$
and $\mathbf{b} \in \mathbb{R}^n$. By inspection it is not hard to see
that such an expression yields an $m \times n$ matrix such that

$$[\mathbf{a}\mathbf{b}^{\!\top\!}]_{ij} = a_ib_j$$

It is not
immediately obvious, but the sum of outer products is actually
equivalent to an appropriate matrix-matrix product! We formalize this
statement as

:::{prf:proposition} Sum of outer products
:label: prop-sum-outer-products
:nonumber:

Let $\mathbf{a}_1, \dots, \mathbf{a}_k \in \mathbb{R}^m$ and
$\mathbf{b}_1, \dots, \mathbf{b}_k \in \mathbb{R}^n$. Then

$$\sum_{\ell=1}^k \mathbf{a}_\ell\mathbf{b}_\ell^{\!\top\!} = \mathbf{A}\mathbf{B}^{\!\top\!}$$

where

$$\mathbf{A} = \begin{bmatrix}\mathbf{a}_1 & \cdots & \mathbf{a}_k\end{bmatrix}, \hspace{0.5cm} \mathbf{B} = \begin{bmatrix}\mathbf{b}_1 & \cdots & \mathbf{b}_k\end{bmatrix}$$
:::

:::{prf:proof}

For each $(i,j)$, we have

$$\left[\sum_{\ell=1}^k \mathbf{a}_\ell\mathbf{b}_\ell^{\!\top\!}\right]_{ij} = \sum_{\ell=1}^k [\mathbf{a}_\ell\mathbf{b}_\ell^{\!\top\!}]_{ij} = \sum_{\ell=1}^k [\mathbf{a}_\ell]_i[\mathbf{b}_\ell]_j = \sum_{\ell=1}^k A_{i\ell}B_{j\ell}$$

This last expression should be recognized as an inner product between
the $i$th row of $\mathbf{A}$ and the $j$th row of $\mathbf{B}$, or
equivalently the $j$th column of $\mathbf{B}^{\!\top\!}$. Hence by the
definition of matrix multiplication, it is equal to
$[\mathbf{A}\mathbf{B}^{\!\top\!}]_{ij}$. ◻
:::

## Reduced SVD
The SVD we have presented is the **full SVD**. 
However, in many
applications, we are only interested in the **reduced SVD**. This is
the SVD where we only keep the first $r$ columns of $\mathbf{U}$ and
the first $r$ columns of $\mathbf{V}$, where $r$ is the number of positive singular values, which we will identify as the rank of
$\mathbf{A}$ in a moment. The reduced SVD is given by:

$$\mathbf{A} = \mathbf{U}_r\mathbf{\Sigma}_r\mathbf{V}_r^{\!\top\!}$$

where $\mathbf{U}_r \in \mathbb{R}^{m \times r}$, $\mathbf{\Sigma}_r \in \mathbb{R}^{r \times r}$, and $\mathbf{V}_r \in \mathbb{R}^{n \times r}$.

To see that nothing is lost, note that the columns of $\mathbf{U}\mathbf{\Sigma}$ are $\sigma_i\mathbf{u}_i$. By the proposition on sums of outer products,

$$\mathbf{A} = (\mathbf{U}\mathbf{\Sigma})\mathbf{V}^{\!\top\!} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^{\!\top\!} = \mathbf{U}_r\mathbf{\Sigma}_r\mathbf{V}_r^{\!\top\!},$$

since all terms with $\sigma_i = 0$ vanish.
The SVD thus writes $\mathbf{A}$ as a sum of $r$ matrices $\mathbf{u}_i\mathbf{v}_i^{\!\top\!}$ of rank one, weighted by the singular values.

## Rank, range and null space

:::{prf:corollary} Rank, range and null space
:label: cor-svd-rank-nullity
:nonumber:

Let $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!} \in \mathbb{R}^{m \times n}$ have exactly $r$ positive singular values. Then

$$\operatorname{range}(\mathbf{A}) = \operatorname{span}(\mathbf{u}_1, \dots, \mathbf{u}_r)
\qquad\text{and}\qquad
\operatorname{null}(\mathbf{A}) = \operatorname{span}(\mathbf{v}_{r+1}, \dots, \mathbf{v}_n) .$$

In particular, $\operatorname{rank}(\mathbf{A}) = r$ and

$$\operatorname{rank}(\mathbf{A}) + \dim\operatorname{null}(\mathbf{A}) = n .$$
:::

:::{prf:proof}
Every $\mathbf{x} \in \mathbb{R}^n$ can be written in the orthonormal basis of the right-singular vectors as $\mathbf{x} = \sum_{i=1}^n c_i\mathbf{v}_i$ with $c_i = \mathbf{v}_i^{\!\top\!}\mathbf{x}$.
Since $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ for $i \leq r$ and $\mathbf{A}\mathbf{v}_i = \mathbf{0}$ for $i > r$,

$$\mathbf{A}\mathbf{x} = \sum_{i=1}^r c_i\sigma_i\,\mathbf{u}_i .$$

Hence every vector in the range of $\mathbf{A}$ lies in $\operatorname{span}(\mathbf{u}_1, \dots, \mathbf{u}_r)$. Conversely, every vector $\sum_{i=1}^r b_i\mathbf{u}_i$ in this span is the image of $\mathbf{x} = \sum_{i=1}^r \frac{b_i}{\sigma_i}\mathbf{v}_i$. This shows the first statement. The vectors $\mathbf{u}_1, \dots, \mathbf{u}_r$ are orthonormal and therefore linearly independent, so the dimension of the range is $r$.

Because of this linear independence, $\mathbf{A}\mathbf{x} = \mathbf{0}$ holds exactly if $c_i\sigma_i = 0$ for all $i \leq r$, that is, if $c_1 = \dots = c_r = 0$. These are the vectors in $\operatorname{span}(\mathbf{v}_{r+1}, \dots, \mathbf{v}_n)$, a subspace of dimension $n - r$.
:::

This proves the {prf:ref}`rank-nullity theorem <thm-rank-nullity>` for matrices, which we stated without proof in the section on subspaces.
It also shows that a matrix and its transpose have the same rank, since $\mathbf{A}^{\!\top\!} = \mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{U}^{\!\top\!}$ is an SVD of $\mathbf{A}^{\!\top\!}$ with the same positive singular values. In other words, the largest number of linearly independent rows of a matrix equals the largest number of linearly independent columns.

The singular values also determine the two matrix norms that we use most often.

:::{prf:proposition} Norms in terms of singular values
:label: prop-svd-norms
:nonumber:

Let $\mathbf{A}$ have the singular values $\sigma_1 \geq \dots \geq \sigma_r > 0$. Then

$$\|\mathbf{A}\|_2 = \sigma_1 \qquad\text{and}\qquad \|\mathbf{A}\|_F = \sqrt{\sigma_1^2 + \dots + \sigma_r^2} .$$
:::

:::{prf:proof}
In the section on matrix norms we have shown that $\|\mathbf{A}\|_2 = \sqrt{\lambda_{\max}(\mathbf{A}^{\!\top\!}\mathbf{A})}$, which is $\sigma_1$.
For the Frobenius norm we use that the trace is invariant under cyclic permutations:

$$\|\mathbf{A}\|_F^2 = \operatorname{tr}(\mathbf{A}^{\!\top\!}\mathbf{A}) = \operatorname{tr}(\mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}) = \operatorname{tr}(\mathbf{\Sigma}^{\!\top\!}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}\mathbf{V}) = \operatorname{tr}(\mathbf{\Sigma}^{\!\top\!}\mathbf{\Sigma}) = \sum_{i=1}^r \sigma_i^2 .$$
:::

## Low-rank approximation

Many matrices that arise from data are well approximated by matrices of much lower rank. We have seen an example in the section on matrix norms, where a matrix of user ratings was modelled as a product of two thin matrices.
The SVD tells us what the best approximation of a given rank is.
For $0 \leq k \leq \min(m,n)$ we define the **truncated SVD**

$$\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^{\!\top\!} = \mathbf{U}_k\mathbf{\Sigma}_k\mathbf{V}_k^{\!\top\!},$$

which keeps the $k$ largest singular values and the corresponding singular vectors. For $k \leq r$ it is a matrix of rank $k$, and $\mathbf{A}_0$ is the zero matrix.

:::{prf:theorem} Eckart-Young theorem
:label: thm-eckart-young
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{m \times n}$ have the singular values $\sigma_1 \geq \dots \geq \sigma_p \geq 0$ with $p = \min(m,n)$, and let $0 \leq k < p$.
Then for every matrix $\mathbf{B} \in \mathbb{R}^{m \times n}$ with $\operatorname{rank}(\mathbf{B}) \leq k$,

$$\|\mathbf{A} - \mathbf{B}\|_2 \geq \|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$$

and

$$\|\mathbf{A} - \mathbf{B}\|_F \geq \|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sigma_{k+1}^2 + \dots + \sigma_p^2} .$$

That is, the truncated SVD $\mathbf{A}_k$ is a best approximation of $\mathbf{A}$ among all matrices of rank at most $k$, both in the spectral norm and in the Frobenius norm.
:::

:::{prf:proof}

**The error of the truncated SVD.**
The difference $\mathbf{A} - \mathbf{A}_k = \sum_{i=k+1}^{p} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^{\!\top\!}$ can be written as $\mathbf{U}\mathbf{\Sigma}'\mathbf{V}^{\!\top\!}$, where $\mathbf{\Sigma}'$ is obtained from $\mathbf{\Sigma}$ by setting the first $k$ diagonal entries to zero.
Then $(\mathbf{A} - \mathbf{A}_k)^{\!\top\!}(\mathbf{A} - \mathbf{A}_k) = \mathbf{V}(\mathbf{\Sigma}')^{\!\top\!}\mathbf{\Sigma}'\mathbf{V}^{\!\top\!}$ has the eigenvalues $\sigma_{k+1}^2, \dots, \sigma_p^2$ and zero.
Its largest eigenvalue is $\sigma_{k+1}^2$ and its trace is $\sigma_{k+1}^2 + \dots + \sigma_p^2$, which gives the two stated values of the error.

**Spectral norm.**
Let $\operatorname{rank}(\mathbf{B}) \leq k$. By the corollary above, the null space of $\mathbf{B}$ has dimension at least $n - k$, so we can choose $n - k$ linearly independent vectors $\mathbf{b}_1, \dots, \mathbf{b}_{n-k}$ in it.
Together with the right-singular vectors $\mathbf{v}_1, \dots, \mathbf{v}_{k+1}$ of $\mathbf{A}$ these are $n + 1$ vectors in $\mathbb{R}^n$, which must be linearly dependent. Hence there are coefficients, not all zero, with

$$\sum_{j=1}^{n-k} a_j\mathbf{b}_j + \sum_{i=1}^{k+1} c_i\mathbf{v}_i = \mathbf{0} .$$

The vector $\mathbf{w} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i = -\sum_{j=1}^{n-k} a_j\mathbf{b}_j$ lies in the null space of $\mathbf{B}$ and in the span of $\mathbf{v}_1, \dots, \mathbf{v}_{k+1}$.
It is not zero: otherwise all $c_i$ would vanish because the $\mathbf{v}_i$ are linearly independent, and then all $a_j$ would vanish because the $\mathbf{b}_j$ are linearly independent.
We scale $\mathbf{w}$ to unit length, so that $\sum_i c_i^2 = 1$. Using $\mathbf{B}\mathbf{w} = \mathbf{0}$ and the orthonormality of the $\mathbf{u}_i$,

$$\begin{aligned}
\|\mathbf{A} - \mathbf{B}\|_2^2 \;\geq\; \|(\mathbf{A} - \mathbf{B})\mathbf{w}\|_2^2 = \|\mathbf{A}\mathbf{w}\|_2^2
&= \Big\|\sum_{i=1}^{k+1} c_i\sigma_i\,\mathbf{u}_i\Big\|_2^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \\
&\geq\; \sigma_{k+1}^2\sum_{i=1}^{k+1} c_i^2 = \sigma_{k+1}^2 .
\end{aligned}$$

**Frobenius norm.**
We write $\sigma_i(\mathbf{M})$ for the $i$-th singular value of a matrix $\mathbf{M}$ and first show an inequality for the singular values of a sum: for $\mathbf{X}, \mathbf{Y} \in \mathbb{R}^{m \times n}$ and all $i, j \geq 1$ with $i + j - 1 \leq p$,

$$\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \leq \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y}) .$$

To see this, consider the truncated SVDs $\mathbf{X}_{i-1}$ and $\mathbf{Y}_{j-1}$. Their sum has rank at most $(i-1) + (j-1)$, because each of its columns is a sum of a column of $\mathbf{X}_{i-1}$ and a column of $\mathbf{Y}_{j-1}$, and therefore lies in the span of the $(i-1) + (j-1)$ left-singular vectors that span the ranges of these two matrices.
Applying the spectral norm statement, which we have just proved, to the matrix $\mathbf{X} + \mathbf{Y}$ and the approximation $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$, and then the triangle inequality, we get

$$\begin{aligned}
\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) &\leq \|\mathbf{X} + \mathbf{Y} - \mathbf{X}_{i-1} - \mathbf{Y}_{j-1}\|_2 \\
&\leq \|\mathbf{X} - \mathbf{X}_{i-1}\|_2 + \|\mathbf{Y} - \mathbf{Y}_{j-1}\|_2 = \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y}) .
\end{aligned}$$

Now let $\operatorname{rank}(\mathbf{B}) \leq k$. Then $\mathbf{B}$ has at most $k$ positive singular values, so $\sigma_{k+1}(\mathbf{B}) = 0$.
The inequality with $\mathbf{X} = \mathbf{A} - \mathbf{B}$, $\mathbf{Y} = \mathbf{B}$ and $j = k + 1$ reads

$$\sigma_{i+k}(\mathbf{A}) \leq \sigma_i(\mathbf{A} - \mathbf{B}) + \sigma_{k+1}(\mathbf{B}) = \sigma_i(\mathbf{A} - \mathbf{B}) \qquad \text{for } i = 1, \dots, p - k .$$

Squaring and summing over $i$ gives

$$\begin{aligned}
\|\mathbf{A} - \mathbf{B}\|_F^2 = \sum_{i=1}^{p} \sigma_i(\mathbf{A} - \mathbf{B})^2
&\geq\; \sum_{i=1}^{p-k} \sigma_i(\mathbf{A} - \mathbf{B})^2 \\
&\geq\; \sum_{i=1}^{p-k} \sigma_{i+k}(\mathbf{A})^2 = \sum_{i=k+1}^{p} \sigma_i(\mathbf{A})^2 .
\end{aligned}$$
:::

The theorem has a simple message. The error of the best rank-$k$ approximation is given by the singular values that we drop. If the singular values of a matrix decay quickly, a small $k$ is enough.

The gain is in storage and computation. The truncated SVD of an $m \times n$ matrix needs $k(m + n + 1)$ numbers instead of $mn$, and a product $\mathbf{A}_k\mathbf{x} = \mathbf{U}_k(\mathbf{\Sigma}_k(\mathbf{V}_k^{\!\top\!}\mathbf{x}))$ costs $\mathcal{O}(k(m+n))$ operations instead of $\mathcal{O}(mn)$.

It is remarkable that this problem has a solution in closed form at all. Finding the best matrix of rank at most $k$ is a minimization over a set that is not convex, a notion that we will study in a later chapter, and such problems are usually hard.

### Example: compressing an image

A grayscale image is a matrix of brightness values. We compute its SVD and keep only the $k$ largest singular values.

```{code-cell} ipython3
from sklearn.datasets import load_sample_image

image = load_sample_image("china.jpg")   # 427 x 640 pixels, 3 colors
A = image.mean(axis=2) / 255.0           # grayscale with values in [0, 1]
m, n = A.shape

U, s, Vt = np.linalg.svd(A, full_matrices=False)

def truncated_svd(k):
    """Best rank-k approximation of A."""
    return (U[:, :k] * s[:k]) @ Vt[:k]
```

```{code-cell} ipython3
:tags: [hide-input]
ranks = [5, 20, 50]

fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
axs[0].imshow(A, cmap="gray", vmin=0, vmax=1)
axs[0].set_title(f"original: {m} x {n} = {m * n} numbers")
for ax, k in zip(axs[1:], ranks):
    A_k = truncated_svd(k)
    relative_error = np.linalg.norm(A - A_k) / np.linalg.norm(A)
    storage = k * (m + n + 1) / (m * n)
    ax.imshow(A_k, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"rank {k}: {100 * storage:.0f}% of the numbers,\n"
                 f"relative error {100 * relative_error:.1f}%")
for ax in axs:
    ax.axis("off")
plt.tight_layout()
plt.show()
```

With rank 50 the image is clearly recognizable, although we store only a fifth of the numbers.
The next plot shows the reason: the singular values decay quickly, so that most of the squared Frobenius norm of the image is contained in the first few terms of the sum $\sum_i \sigma_i\mathbf{u}_i\mathbf{v}_i^{\!\top\!}$.

```{code-cell} ipython3
:tags: [hide-input]
index = np.arange(1, len(s) + 1)
remaining = np.maximum(1 - np.cumsum(s**2) / np.sum(s**2), 0)
relative_error = np.sqrt(remaining)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].semilogy(index, s)
axs[0].set_xlabel("index $i$")
axs[0].set_ylabel(r"singular value $\sigma_i$")
axs[0].set_title("singular values of the image")
axs[0].grid(True, alpha=0.4)
axs[1].plot(index, relative_error)
axs[1].set_xlabel("rank $k$")
axs[1].set_ylabel(
    r"$\|\mathbf{A} - \mathbf{A}_k\|_F \;/\; \|\mathbf{A}\|_F$")
axs[1].set_title("relative error of the best rank-$k$ approximation")
axs[1].grid(True, alpha=0.4)
plt.tight_layout()
plt.show()
```

We can also check the two error formulas of the Eckart-Young theorem numerically.

```{code-cell} ipython3
print(f"{'k':>3} {'||A - A_k||_2':>15} {'sigma_(k+1)':>13} "
      f"{'||A - A_k||_F':>15} {'sqrt(sum_(i>k) sigma_i^2)':>27}")
for k in ranks:
    error = A - truncated_svd(k)
    spectral_error = np.linalg.norm(error, 2)
    frobenius_error = np.linalg.norm(error, "fro")
    print(f"{k:>3} {spectral_error:15.6f} {s[k]:13.6f} "
          f"{frobenius_error:15.6f} {np.sqrt(np.sum(s[k:]**2)):27.6f}")
```

Note that `s[k]` is $\sigma_{k+1}$, because Python starts counting at zero.

## Principal components analysis as a truncated SVD

The SVD gives a second view on {doc}`principal components analysis <pca>`, and it closes a gap that we left open there.
Let $\mathbf{X} \in \mathbb{R}^{N \times D}$ be a centered data matrix with one sample per row, and let $\mathbf{X} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$ be its SVD. Then:

* **Principal directions.** Since $\mathbf{X}^{\!\top\!}\mathbf{X} = \mathbf{V}\mathbf{\Sigma}^{\!\top\!}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$, the eigenvectors of $\mathbf{X}^{\!\top\!}\mathbf{X}$, and therefore of the covariance matrix $\mathbf{S} = \frac{1}{N-1}\mathbf{X}^{\!\top\!}\mathbf{X}$, are the right-singular vectors $\mathbf{v}_i$. The eigenvalues of $\mathbf{S}$, which are the variances of the data along the principal directions, are $\frac{\sigma_i^2}{N-1}$.
* **Projected data.** The coordinates of the samples in the first $k$ principal directions are $\mathbf{X}\mathbf{V}_k = \mathbf{U}_k\mathbf{\Sigma}_k$.
* **Reconstruction.** Mapping the projected data back gives $\mathbf{X}\mathbf{V}_k\mathbf{V}_k^{\!\top\!} = \mathbf{U}_k\mathbf{\Sigma}_k\mathbf{V}_k^{\!\top\!} = \mathbf{X}_k$, the truncated SVD of the data matrix.

In the section on PCA we claimed that the first $k$ eigenvectors minimize the reconstruction error $\|\mathbf{X} - \mathbf{X}\mathbf{W}\mathbf{W}^{\!\top\!}\|_F^2$ among all matrices $\mathbf{W} \in \mathbb{R}^{D \times k}$ with orthonormal columns.
The Eckart-Young theorem proves this claim: the matrix $\mathbf{X}\mathbf{W}\mathbf{W}^{\!\top\!}$ has rank at most $k$, so its distance to $\mathbf{X}$ is at least $\|\mathbf{X} - \mathbf{X}_k\|_F$, and the choice $\mathbf{W} = \mathbf{V}_k$ attains this value.
The minimal reconstruction error is $\sigma_{k+1}^2 + \dots + \sigma_p^2$, the sum of the squared singular values that are dropped.

In practice, PCA is often computed from the SVD of $\mathbf{X}$ instead of the eigendecomposition of $\mathbf{X}^{\!\top\!}\mathbf{X}$. This avoids forming the product $\mathbf{X}^{\!\top\!}\mathbf{X}$, which can lose accuracy in floating point arithmetic.
The following experiment confirms that both routes give the same result.

```{code-cell} ipython3
rng = np.random.default_rng(0)
N, D, k = 200, 5, 2
X = rng.normal(size=(N, D)) @ rng.normal(size=(D, D))  # correlated features
X = X - X.mean(axis=0)                                  # center the data

# route 1: eigendecomposition of the covariance matrix
S = X.T @ X / (N - 1)
eigenvalues, eigenvectors = np.linalg.eigh(S)
# sort in descending order
eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]

# route 2: SVD of the data matrix
U, s, Vt = np.linalg.svd(X, full_matrices=False)

same_directions = np.allclose(np.abs(eigenvectors.T @ Vt.T), np.eye(D))
V_k = Vt[:k].T                        # the first k principal directions
X_k = (U[:, :k] * s[:k]) @ Vt[:k]     # truncated SVD of the data matrix

with np.printoptions(precision=4, suppress=True):
    print("eigenvalues of S         :", eigenvalues)
    print("sigma_i^2 / (N - 1)      :", s**2 / (N - 1))
print("same principal directions:", same_directions)
print("reconstruction = X_k     :", np.allclose(X @ V_k @ V_k.T, X_k))
```

The principal directions agree up to their signs, which is why the comparison uses absolute values.

## Summary

* Every matrix has an SVD $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^{\!\top\!}$. It is built from the spectral decomposition of $\mathbf{A}^{\!\top\!}\mathbf{A}$.
* Geometrically, $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$: orthonormal input directions are mapped to orthogonal output directions and scaled by the singular values.
* The number of positive singular values is the rank. The first $r$ left-singular vectors span the range, and the last $n - r$ right-singular vectors span the null space.
* $\|\mathbf{A}\|_2 = \sigma_1$ and $\|\mathbf{A}\|_F^2 = \sum_i \sigma_i^2$.
* Keeping the $k$ largest singular values gives the best approximation of rank $k$ (Eckart-Young). PCA is this approximation applied to a centered data matrix.
