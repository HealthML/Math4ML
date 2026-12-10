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
# Symmetric matrices

A matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ is said to be
**symmetric** if it is equal to its own transpose
($\mathbf{A} = \mathbf{A}^{\!\top\!}$), meaning that $A_{ij} = A_{ji}$
for all $(i,j)$.

This definition seems harmless but turns out to
have some strong implications.
Symmetric matrices are also the matrices that we meet most often in machine learning:

* **Gram matrices** $\mathbf{X}^{\!\top\!}\mathbf{X}$ and kernel matrices, whose entries are inner products between features or between data points,
* **covariance matrices**, whose entries are the covariances between pairs of features,
* **Hessians**, whose entries are second-order partial derivatives, which by Clairaut's theorem do not depend on the order of differentiation.

## Spectral Decomposition

:::{prf:theorem} Spectral Theorem
:label: trm-spectral-decomposition
:nonumber:

If $\mathbf{A} \in \mathbb{R}^{n \times n}$ is
symmetric, then there exists an orthonormal basis for $\mathbb{R}^n$
consisting of eigenvectors of $\mathbf{A}$.
:::

We prove the theorem at the end of this section and first look at what it gives us.

The practical application of this theorem is a particular factorization
of symmetric matrices, referred to as the **eigendecomposition** or
**spectral decomposition**.

Denote the orthonormal basis of eigenvectors
$\mathbf{q}_1, \dots, \mathbf{q}_n$ and their eigenvalues
$\lambda_1, \dots, \lambda_n$.

Let $\mathbf{Q}$ be an orthogonal matrix with $\mathbf{q}_1, \dots, \mathbf{q}_n$ as its columns, and

$$\mathbf{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n).$$

Since by definition $\mathbf{A}\mathbf{q}_i = \lambda_i\mathbf{q}_i$ for every
$i$, the following relationship holds:

$$\mathbf{A}\mathbf{Q} = \mathbf{Q}\mathbf{\Lambda}$$

Right-multiplying
by $\mathbf{Q}^{\!\top\!}$, we arrive at the decomposition

$$\mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$$

Writing out the product column by column gives an equivalent form, in which $\mathbf{A}$ is a weighted sum of the matrices $\mathbf{q}_i\mathbf{q}_i^{\!\top\!}$:

$$\mathbf{A} = \sum_{i=1}^n \lambda_i\,\mathbf{q}_i\mathbf{q}_i^{\!\top\!}$$

Both forms tell us how a symmetric matrix acts on a vector $\mathbf{x}$:

1. $\mathbf{Q}^{\!\top\!}\mathbf{x}$ computes the coordinates $\mathbf{q}_i^{\!\top\!}\mathbf{x}$ of $\mathbf{x}$ in the basis of eigenvectors,
2. $\mathbf{\Lambda}$ scales the $i$-th coordinate by $\lambda_i$,
3. $\mathbf{Q}$ maps the result back to the standard basis.

So in the right orthonormal coordinate system, a symmetric matrix does nothing but stretch the coordinate axes.
The converse holds as well: every matrix of the form $\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$ with orthogonal $\mathbf{Q}$ and diagonal $\mathbf{\Lambda}$ is symmetric, because $(\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!})^{\!\top\!} = \mathbf{Q}\mathbf{\Lambda}^{\!\top\!}\mathbf{Q}^{\!\top\!} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$.

The eigenvalues in the decomposition are determined by $\mathbf{A}$, but the eigenvectors are not: we can flip the sign of any $\mathbf{q}_i$, and if an eigenvalue occurs several times, we can choose any orthonormal basis of its eigenspace.

In NumPy, the function `np.linalg.eigh` computes the spectral decomposition of a symmetric matrix. It returns the eigenvalues in ascending order.

```{code-cell} ipython3
import numpy as np

rng = np.random.default_rng(1)
M = rng.normal(size=(4, 4))
A = (M + M.T) / 2                     # a random symmetric matrix

eigenvalues, Q = np.linalg.eigh(A)    # columns of Q are the eigenvectors
Lambda = np.diag(eigenvalues)
rank_one_sum = sum(lam * np.outer(q, q) for lam, q in zip(eigenvalues, Q.T))

print("eigenvalues:", np.round(eigenvalues, 3))
print("Q^T Q = I                   :", np.allclose(Q.T @ Q, np.eye(4)))
print("A = Q Lambda Q^T            :", np.allclose(Q @ Lambda @ Q.T, A))
print("A = sum_i lambda_i q_i q_i^T:", np.allclose(rank_one_sum, A))
```

The following plot compares a symmetric matrix with a matrix that is not symmetric. Both matrices map the unit circle to an ellipse.
For the symmetric matrix, the eigenvectors are perpendicular and point along the axes of the ellipse, and the lengths of the half-axes are the absolute values of the eigenvalues.
For the non-symmetric matrix the eigenvectors are neither perpendicular nor aligned with the axes of the ellipse.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt

theta = np.linspace(0, 2 * np.pi, 200)
circle = np.vstack([np.cos(theta), np.sin(theta)])

matrices = {
    "symmetric": np.array([[2.0, 0.8], [0.8, 1.0]]),
    "not symmetric": np.array([[1.5, 0.5], [0.1, 1.2]]),
}

def arrow(ax, tip, color):
    ax.annotate("", xy=tip, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=color, lw=2))

fig, axs = plt.subplots(1, 2, figsize=(11, 5))
for ax, (name, M) in zip(axs, matrices.items()):
    eigenvalues, eigenvectors = np.linalg.eig(M)
    # both matrices have real eigenvalues
    eigenvalues, eigenvectors = eigenvalues.real, eigenvectors.real
    ellipse = M @ circle
    ax.plot(circle[0], circle[1], "k--", lw=1, label="unit circle")
    ax.plot(ellipse[0], ellipse[1], "r-", lw=1.5,
            label="image of the unit circle")
    for i in range(2):
        q = eigenvectors[:, i]
        arrow(ax, eigenvalues[i] * q, "green")
        arrow(ax, q, "blue")
    ax.plot([], [], color="blue", lw=2,
            label=r"eigenvectors $\mathbf{q}_i$")
    ax.plot([], [], color="green", lw=2,
            label=r"$\mathbf{A}\mathbf{q}_i = \lambda_i\mathbf{q}_i$")
    cosine = abs(eigenvectors[:, 0] @ eigenvectors[:, 1])
    angle = np.degrees(np.arccos(cosine))
    ax.set_title(f"{name}: angle between eigenvectors = {angle:.0f}°")
    ax.set_aspect("equal")
    ax.set_xlim(-2.7, 2.7)
    ax.set_ylim(-2.7, 2.7)
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
axs[0].legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.show()
```

## Quadratic forms

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$ be a symmetric matrix.
The expression $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}$ is called a
**quadratic form**.
It is in some cases helpful
to rewrite the quadratic form in terms of the individual elements that
make up $\mathbf{A}$ and $\mathbf{x}$:

$$\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} = \sum_{i=1}^n\sum_{j=1}^n A_{ij}x_ix_j$$

This identity is valid for any square matrix (need not be symmetric),
although quadratic forms are usually only discussed in the context of
symmetric matrices.

We have seen quadratic forms in the context of quadratic optimization problems, where the goal was to minimize a quadratic function.

The spectral decomposition shows what a quadratic form looks like in the coordinates of the eigenbasis. With $\mathbf{y} = \mathbf{Q}^{\!\top\!}\mathbf{x}$,

$$\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} = \mathbf{x}^{\!\top\!}\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}\mathbf{x} = \mathbf{y}^{\!\top\!}\mathbf{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i y_i^2$$

All mixed terms $x_ix_j$ have disappeared: in the eigenbasis, every quadratic form is a weighted sum of squares, and the weights are the eigenvalues.
This is why the signs of the eigenvalues decide the shape of a quadratic function. If all eigenvalues are positive, the function is a bowl with a minimum at the origin. If all are negative, it has a maximum there. If both signs occur, the origin is a saddle point.
We will make these statements precise in the following sections on Rayleigh quotients and on positive definite matrices.

## Functions of a symmetric matrix

The spectral decomposition also tells us how to apply a function to a matrix. Powers show the pattern:

$$\mathbf{A}^2 = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!} = \mathbf{Q}\mathbf{\Lambda}^2\mathbf{Q}^{\!\top\!}, \qquad\text{and in the same way}\qquad \mathbf{A}^k = \mathbf{Q}\mathbf{\Lambda}^k\mathbf{Q}^{\!\top\!} .$$

Taking a power of $\mathbf{A}$ means taking the power of each eigenvalue and leaving the eigenvectors alone. For a real function $\varphi$ that is defined at all eigenvalues of $\mathbf{A}$ we therefore define

$$\varphi(\mathbf{A}) = \mathbf{Q}\,\varphi(\mathbf{\Lambda})\,\mathbf{Q}^{\!\top\!}, \qquad \varphi(\mathbf{\Lambda}) = \operatorname{diag}(\varphi(\lambda_1), \dots, \varphi(\lambda_n)) .$$

One can show that the result does not depend on the choice of the eigenvectors. Important cases are

* the **inverse** $\mathbf{A}^{-1} = \mathbf{Q}\mathbf{\Lambda}^{-1}\mathbf{Q}^{\!\top\!}$, if no eigenvalue is zero,
* the **square root** $\mathbf{A}^{\frac{1}{2}} = \mathbf{Q}\mathbf{\Lambda}^{\frac{1}{2}}\mathbf{Q}^{\!\top\!}$, if no eigenvalue is negative, which satisfies $\mathbf{A}^{\frac{1}{2}}\mathbf{A}^{\frac{1}{2}} = \mathbf{A}$,
* the **matrix exponential** $e^{\mathbf{A}} = \mathbf{Q}\,e^{\mathbf{\Lambda}}\mathbf{Q}^{\!\top\!}$, which agrees with the power series $\sum_{k=0}^\infty \frac{1}{k!}\mathbf{A}^k$,
* the **matrix logarithm** $\log\mathbf{A} = \mathbf{Q}\log(\mathbf{\Lambda})\,\mathbf{Q}^{\!\top\!}$, if all eigenvalues are positive, which satisfies $e^{\log\mathbf{A}} = \mathbf{A}$.

The determinant of a symmetric matrix is the product of its eigenvalues and the {doc}`trace <trace>` is their sum. The exponential and the logarithm translate between the two.

:::{prf:proposition} Determinant and trace under the exponential and the logarithm
:label: prop-det-exp-trace
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$ be symmetric. Then

$$\det\left(e^{\mathbf{A}}\right) = e^{\operatorname{tr}(\mathbf{A})} .$$

If all eigenvalues of $\mathbf{A}$ are positive, then also

$$\log\det(\mathbf{A}) = \operatorname{tr}(\log\mathbf{A}) .$$
:::

:::{prf:proof}
The eigenvalues of $e^{\mathbf{A}}$ are $e^{\lambda_1}, \dots, e^{\lambda_n}$, so $\det(e^{\mathbf{A}}) = \prod_i e^{\lambda_i} = e^{\sum_i \lambda_i} = e^{\operatorname{tr}(\mathbf{A})}$.
The eigenvalues of $\log\mathbf{A}$ are $\log\lambda_1, \dots, \log\lambda_n$, so $\operatorname{tr}(\log\mathbf{A}) = \sum_i \log\lambda_i = \log\prod_i \lambda_i = \log\det(\mathbf{A})$.
:::

```{code-cell} ipython3
import numpy as np
from scipy.linalg import expm, logm

rng = np.random.default_rng(0)
B = rng.normal(size=(4, 4))
A = B + B.T                    # symmetric
S = B @ B.T + np.eye(4)        # symmetric with positive eigenvalues

print(f"det(exp(A)) = {np.linalg.det(expm(A)):.10f}")
print(f"exp(tr(A))  = {np.exp(np.trace(A)):.10f}")
print(f"log det(S)  = {np.log(np.linalg.det(S)):.10f}")
print(f"tr(log(S))  = {np.trace(logm(S)).real:.10f}")
```

The second identity is the reason why the log-determinant of a covariance matrix can be read as a sum over its principal directions. The first one holds for every square matrix if the exponential is defined by its power series, and it will reappear when we let points move along a vector field in the section on {doc}`continuous-time flows <../chapter_generative/flow_matching>`.

## Proof of the Spectral Theorem

The proof rests on three properties of symmetric matrices, each of which is useful on its own.

:::{prf:lemma} Real eigenvalues
:label: lem-symmetric-real-eigenvalues
:nonumber:

All eigenvalues of a symmetric matrix $\mathbf{A} \in \mathbb{R}^{n \times n}$ are real, and every eigenvalue has an eigenvector in $\mathbb{R}^n$.
:::

:::{prf:proof}
Let $\lambda \in \mathbb{C}$ be an eigenvalue of $\mathbf{A}$ with eigenvector $\mathbf{x} \in \mathbb{C}^n$, $\mathbf{x} \neq \mathbf{0}$, and let $\bar{\mathbf{x}}$ denote the vector of the complex conjugates of the entries of $\mathbf{x}$.
Consider the number $s = \bar{\mathbf{x}}^{\!\top\!}\mathbf{A}\mathbf{x}$.

On the one hand, using $\mathbf{A}\mathbf{x} = \lambda\mathbf{x}$,

$$s = \bar{\mathbf{x}}^{\!\top\!}(\lambda\mathbf{x}) = \lambda\,\bar{\mathbf{x}}^{\!\top\!}\mathbf{x} = \lambda\sum_{i=1}^n |x_i|^2 .$$

On the other hand, $s$ is a real number, because it is equal to its own complex conjugate. Since the entries of $\mathbf{A}$ are real, the conjugate of $s$ is $\mathbf{x}^{\!\top\!}\mathbf{A}\bar{\mathbf{x}}$, and since a scalar is equal to its own transpose and $\mathbf{A}$ is symmetric,

$$\mathbf{x}^{\!\top\!}\mathbf{A}\bar{\mathbf{x}} = (\mathbf{x}^{\!\top\!}\mathbf{A}\bar{\mathbf{x}})^{\!\top\!} = \bar{\mathbf{x}}^{\!\top\!}\mathbf{A}^{\!\top\!}\mathbf{x} = \bar{\mathbf{x}}^{\!\top\!}\mathbf{A}\mathbf{x} = s .$$

As $\sum_i |x_i|^2$ is real and positive, $\lambda = s / \sum_i |x_i|^2$ is real.

It remains to find a real eigenvector. Since $\lambda$ is real, $\mathbf{A} - \lambda\mathbf{I}$ is a real matrix. Its determinant is zero, because $\lambda$ is a root of the characteristic polynomial. By the {prf:ref}`fundamental equivalences for square matrices <trm-fundamental-equivalences>` its columns are linearly dependent, so there is a nonzero $\mathbf{q} \in \mathbb{R}^n$ with $(\mathbf{A} - \lambda\mathbf{I})\mathbf{q} = \mathbf{0}$.
:::

:::{prf:lemma} Orthogonal eigenvectors
:label: lem-symmetric-orthogonal-eigenvectors
:nonumber:

Eigenvectors of a symmetric matrix that belong to different eigenvalues are orthogonal.
:::

:::{prf:proof}
Let $\mathbf{A}\mathbf{q} = \lambda\mathbf{q}$ and $\mathbf{A}\mathbf{p} = \mu\mathbf{p}$ with $\lambda \neq \mu$. By the symmetry of $\mathbf{A}$,

$$\lambda\,\mathbf{p}^{\!\top\!}\mathbf{q} = \mathbf{p}^{\!\top\!}(\mathbf{A}\mathbf{q}) = (\mathbf{A}\mathbf{p})^{\!\top\!}\mathbf{q} = \mu\,\mathbf{p}^{\!\top\!}\mathbf{q} .$$

Hence $(\lambda - \mu)\,\mathbf{p}^{\!\top\!}\mathbf{q} = 0$, and since $\lambda \neq \mu$ it follows that $\mathbf{p}^{\!\top\!}\mathbf{q} = 0$.
:::

This lemma alone does not prove the theorem. It says nothing about eigenvalues that occur several times, and it does not tell us that there are enough eigenvectors to form a basis. For this we need a third property.

:::{prf:lemma} Invariance of the orthogonal complement
:label: lem-symmetric-invariant-complement
:nonumber:

Let $\mathbf{q}$ be an eigenvector of a symmetric matrix $\mathbf{A}$. If $\mathbf{x}$ is orthogonal to $\mathbf{q}$, then $\mathbf{A}\mathbf{x}$ is orthogonal to $\mathbf{q}$ as well.
:::

:::{prf:proof}
Let $\mathbf{A}\mathbf{q} = \lambda\mathbf{q}$ and $\mathbf{q}^{\!\top\!}\mathbf{x} = 0$. Then
$\mathbf{q}^{\!\top\!}(\mathbf{A}\mathbf{x}) = (\mathbf{A}\mathbf{q})^{\!\top\!}\mathbf{x} = \lambda\,\mathbf{q}^{\!\top\!}\mathbf{x} = 0$.
:::

In other words, once we have found one eigenvector, the matrix maps the space of all vectors perpendicular to it into itself. We can therefore split off one eigenvector at a time.

:::{prf:proof} Proof of the Spectral Theorem

We use induction on the dimension $n$.

For $n = 1$, the vector $q = 1$ is a unit-length eigenvector of the $1 \times 1$ matrix $\mathbf{A}$.

Now let $n > 1$ and assume that the theorem holds for all symmetric $(n-1) \times (n-1)$ matrices.

**Step 1: one eigenvector.** The characteristic polynomial of $\mathbf{A}$ has degree $n \geq 1$, so by the fundamental theorem of algebra it has at least one root $\lambda_1 \in \mathbb{C}$. By {prf:ref}`the first lemma <lem-symmetric-real-eigenvalues>`, $\lambda_1$ is real and has a real eigenvector, which we scale to unit length and call $\mathbf{q}_1$.

**Step 2: restrict to the orthogonal complement.** We extend $\mathbf{q}_1$ to an orthonormal basis $\mathbf{q}_1, \mathbf{w}_2, \dots, \mathbf{w}_n$ of $\mathbb{R}^n$ (for example with the Gram-Schmidt procedure) and collect the new vectors as the columns of $\mathbf{W} \in \mathbb{R}^{n \times (n-1)}$. Then

$$\mathbf{W}^{\!\top\!}\mathbf{W} = \mathbf{I}_{n-1}, \qquad \mathbf{W}^{\!\top\!}\mathbf{q}_1 = \mathbf{0}, \qquad \mathbf{q}_1\mathbf{q}_1^{\!\top\!} + \mathbf{W}\mathbf{W}^{\!\top\!} = \mathbf{I}_n ,$$

where the last identity holds because the matrix with columns $\mathbf{q}_1, \mathbf{w}_2, \dots, \mathbf{w}_n$ is orthogonal.
The matrix $\mathbf{B} = \mathbf{W}^{\!\top\!}\mathbf{A}\mathbf{W} \in \mathbb{R}^{(n-1) \times (n-1)}$ is symmetric, since $\mathbf{B}^{\!\top\!} = \mathbf{W}^{\!\top\!}\mathbf{A}^{\!\top\!}\mathbf{W} = \mathbf{B}$.
By the induction hypothesis, $\mathbb{R}^{n-1}$ has an orthonormal basis $\mathbf{z}_2, \dots, \mathbf{z}_n$ of eigenvectors of $\mathbf{B}$, say $\mathbf{B}\mathbf{z}_i = \lambda_i\mathbf{z}_i$.

**Step 3: lift the eigenvectors.** Define $\mathbf{q}_i = \mathbf{W}\mathbf{z}_i$ for $i = 2, \dots, n$. These vectors are orthonormal and orthogonal to $\mathbf{q}_1$:

$$\mathbf{q}_i^{\!\top\!}\mathbf{q}_j = \mathbf{z}_i^{\!\top\!}\mathbf{W}^{\!\top\!}\mathbf{W}\mathbf{z}_j = \mathbf{z}_i^{\!\top\!}\mathbf{z}_j = \delta_{ij}, \qquad \mathbf{q}_1^{\!\top\!}\mathbf{q}_i = (\mathbf{W}^{\!\top\!}\mathbf{q}_1)^{\!\top\!}\mathbf{z}_i = 0 .$$

They are eigenvectors of $\mathbf{A}$: since $\mathbf{q}_i$ is orthogonal to $\mathbf{q}_1$, so is $\mathbf{A}\mathbf{q}_i$ by {prf:ref}`the third lemma <lem-symmetric-invariant-complement>`, and therefore

$$\mathbf{A}\mathbf{q}_i = (\mathbf{q}_1\mathbf{q}_1^{\!\top\!} + \mathbf{W}\mathbf{W}^{\!\top\!})\mathbf{A}\mathbf{q}_i = \mathbf{W}\mathbf{W}^{\!\top\!}\mathbf{A}\mathbf{W}\mathbf{z}_i = \mathbf{W}\mathbf{B}\mathbf{z}_i = \lambda_i\mathbf{W}\mathbf{z}_i = \lambda_i\mathbf{q}_i .$$

Thus $\mathbf{q}_1, \dots, \mathbf{q}_n$ are $n$ orthonormal eigenvectors of $\mathbf{A}$. Orthonormal vectors are linearly independent, so they form a basis of $\mathbb{R}^n$.
:::

The only place where the proof leaves the real numbers is the first step, where we need the complex numbers to guarantee that the characteristic polynomial has a root at all.
The next section gives a characterization of eigenvectors that involves only real numbers: a unit vector that maximizes the quadratic form $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}$ is an eigenvector for the largest eigenvalue.
With some analysis (a continuous function attains its maximum on the unit sphere), this characterization can be turned into a proof of the first step that avoids complex numbers.

The strategy of the proof, to find one eigenvector and then to restrict the matrix to the orthogonal complement, carries over from matrices to certain linear maps on spaces of functions, where the first eigenvector is found by the maximization just described. That generalization underlies the theory of kernel methods, where eigenfunctions of a kernel take the role of the eigenvectors.
