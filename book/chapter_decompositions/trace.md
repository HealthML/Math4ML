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
# Trace

The **trace** of a square matrix is the sum of its diagonal entries:

$$\operatorname{tr}(\mathbf{A}) = \sum_{i=1}^n A_{ii}$$

The trace has several nice algebraic properties:

(i) $\operatorname{tr}(\mathbf{A}+\mathbf{B}) = \operatorname{tr}(\mathbf{A}) + \operatorname{tr}(\mathbf{B})$

(ii) $\operatorname{tr}(\alpha\mathbf{A}) = \alpha\operatorname{tr}(\mathbf{A})$

(iii) $\operatorname{tr}(\mathbf{A}^{\!\top\!}) = \operatorname{tr}(\mathbf{A})$

(iv) $\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}\mathbf{D}) = \operatorname{tr}(\mathbf{B}\mathbf{C}\mathbf{D}\mathbf{A}) = \operatorname{tr}(\mathbf{C}\mathbf{D}\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{D}\mathbf{A}\mathbf{B}\mathbf{C})$

The first three properties follow readily from the definition.

The last is known as **invariance under cyclic permutations**.

Note that the matrices cannot be reordered arbitrarily, for example
$\operatorname{tr}(\mathbf{A}\mathbf{B}\mathbf{C}\mathbf{D}) \neq \operatorname{tr}(\mathbf{B}\mathbf{A}\mathbf{C}\mathbf{D})$
in general.

Also, there is nothing special about the product of four matrices -- analogous rules hold for more or fewer matrices.

To see why the last property holds, it suffices to look at two factors. For $\mathbf{A} \in \mathbb{R}^{m \times n}$ and $\mathbf{B} \in \mathbb{R}^{n \times m}$, both products are square, and

$$\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i=1}^m\sum_{j=1}^n A_{ij}B_{ji} = \sum_{j=1}^n\sum_{i=1}^m B_{ji}A_{ij} = \operatorname{tr}(\mathbf{B}\mathbf{A}) .$$

For a longer product we group the factors, for example $\operatorname{tr}((\mathbf{A}\mathbf{B}\mathbf{C})\mathbf{D}) = \operatorname{tr}(\mathbf{D}(\mathbf{A}\mathbf{B}\mathbf{C}))$.

## The trace as an inner product

For two matrices of the same shape,

$$\operatorname{tr}(\mathbf{A}^{\!\top\!}\mathbf{B}) = \sum_{i}\sum_{j} A_{ij}B_{ij}$$

is the dot product of $\mathbf{A}$ and $\mathbf{B}$, read as long vectors. It is an {doc}`inner product <../chapter_spaces/inner_product_spaces>` on the space of matrices, and the norm that it induces is the Frobenius norm $\|\mathbf{A}\|_F = \sqrt{\operatorname{tr}(\mathbf{A}^{\!\top\!}\mathbf{A})}$. This inner product is what we used to define {doc}`gradients with respect to a matrix <../chapter_calculus/matrix_calculus>`.

A related trick is used all the time. A scalar is its own trace, so a quadratic form can be rewritten with the cyclic property:

$$\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} = \operatorname{tr}(\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}) = \operatorname{tr}(\mathbf{A}\,\mathbf{x}\mathbf{x}^{\!\top\!})$$

This separates the matrix $\mathbf{A}$ from the vector $\mathbf{x}$. For a sum over data points we get $\sum_i \mathbf{x}_i^{\!\top\!}\mathbf{A}\mathbf{x}_i = \operatorname{tr}\big(\mathbf{A}\sum_i \mathbf{x}_i\mathbf{x}_i^{\!\top\!}\big)$, which is how the data enter the likelihood of a Gaussian only through a single matrix (see {doc}`../chapter_probability/estimation`). And since the trace is linear, the same holds for averages over a random vector: $\mathbb{E}[\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}] = \operatorname{tr}(\mathbf{A}\,\mathbb{E}[\mathbf{x}\mathbf{x}^{\!\top\!}])$.

## Trace and eigenvalues

The trace of a square matrix equals the {doc}`sum of its eigenvalues <eigenvectors>`. For a symmetric matrix with {prf:ref}`spectral decomposition <trm-spectral-decomposition>` $\mathbf{A} = \mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}$ this takes one line:

$$\operatorname{tr}(\mathbf{A}) = \operatorname{tr}(\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}) = \operatorname{tr}(\mathbf{\Lambda}\mathbf{Q}^{\!\top\!}\mathbf{Q}) = \operatorname{tr}(\mathbf{\Lambda}) = \sum_{i=1}^n \lambda_i$$

The same argument shows $\operatorname{tr}(\mathbf{P}^{-1}\mathbf{A}\mathbf{P}) = \operatorname{tr}(\mathbf{A})$ for every invertible $\mathbf{P}$: the trace does not depend on the basis in which we write down a linear map.

## The trace as the derivative of the determinant

The trace and the {doc}`determinant <determinant>` are linked by the following fact, which we will need when we study maps that change points by a small amount.

:::{prf:proposition} Determinant of a small perturbation of the identity
:label: prop-det-identity-perturbation
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$. Then there is a constant $C$ such that for all $|\epsilon| \leq 1$

$$\left|\det(\mathbf{I} + \epsilon\mathbf{A}) - \big(1 + \epsilon\operatorname{tr}(\mathbf{A})\big)\right| \leq C\epsilon^2 .$$

In short, $\det(\mathbf{I} + \epsilon\mathbf{A}) = 1 + \epsilon\operatorname{tr}(\mathbf{A}) + \mathcal{O}(\epsilon^2)$.
:::

:::{prf:proof}
We use the definition of the determinant as a sum over permutations,

$$\det(\mathbf{I} + \epsilon\mathbf{A}) = \sum_{\sigma \in S_n} \operatorname{sgn}(\sigma)\prod_{i=1}^n [\mathbf{I} + \epsilon\mathbf{A}]_{i\sigma(i)} .$$

The diagonal entries of $\mathbf{I} + \epsilon\mathbf{A}$ are $1 + \epsilon A_{ii}$, and the entries off the diagonal are $\epsilon A_{ij}$.
The identity permutation contributes the product of the diagonal entries,

$$\prod_{i=1}^n (1 + \epsilon A_{ii}) = 1 + \epsilon\sum_{i=1}^n A_{ii} + (\text{terms with at least two factors of } \epsilon) .$$

Every other permutation moves at least two indices, because a permutation cannot move exactly one. Its product therefore contains at least two entries from off the diagonal, and with them at least two factors of $\epsilon$.
Altogether, $\det(\mathbf{I} + \epsilon\mathbf{A})$ is a polynomial in $\epsilon$ that starts with $1 + \epsilon\operatorname{tr}(\mathbf{A})$. The remaining terms are $\epsilon^2$ times a polynomial in $\epsilon$, which is bounded for $|\epsilon| \leq 1$.
:::

```{code-cell} ipython3
import numpy as np

rng = np.random.default_rng(0)
A = rng.normal(size=(5, 5))
print("  eps    det(I + eps A)    1 + eps tr(A)    difference")
for eps in [1e-1, 1e-2, 1e-3]:
    exact = np.linalg.det(np.eye(5) + eps * A)
    first_order = 1 + eps * np.trace(A)
    difference = abs(exact - first_order)
    print(f"{eps:.0e} {exact:16.8f} {first_order:16.8f} {difference:13.1e}")
```

When $\epsilon$ shrinks by a factor of 10, the difference shrinks by a factor of 100.

The proposition has a geometric meaning. The map $\mathbf{x} \mapsto \mathbf{x} + \epsilon\mathbf{A}\mathbf{x}$ moves every point a small step in the direction $\mathbf{A}\mathbf{x}$, and it multiplies volumes by $1 + \epsilon\operatorname{tr}(\mathbf{A})$ to first order. The trace is the *rate* at which the map expands volume if $\operatorname{tr}(\mathbf{A}) > 0$, or compresses it if $\operatorname{tr}(\mathbf{A}) < 0$. We return to this when points move continuously in time, in the section on {doc}`continuous-time flows <../chapter_generative/flow_matching>`.

For an invertible matrix $\mathbf{A}$ and an arbitrary $\mathbf{B}$, the product rule for determinants extends the result to perturbations of $\mathbf{A}$:

$$\det(\mathbf{A} + \epsilon\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{I} + \epsilon\mathbf{A}^{-1}\mathbf{B}) = \det(\mathbf{A})\left(1 + \epsilon\operatorname{tr}(\mathbf{A}^{-1}\mathbf{B})\right) + \mathcal{O}(\epsilon^2)$$

Taking logarithms and using $\log(1 + t) = t + \mathcal{O}(t^2)$ gives $\log|\det(\mathbf{A} + \epsilon\mathbf{B})| = \log|\det(\mathbf{A})| + \epsilon\operatorname{tr}(\mathbf{A}^{-1}\mathbf{B}) + \mathcal{O}(\epsilon^2)$. Since $\operatorname{tr}(\mathbf{A}^{-1}\mathbf{B}) = \operatorname{tr}\big((\mathbf{A}^{-\top})^{\!\top\!}\mathbf{B}\big)$, this is the first-order expansion from which we read off the gradient $\nabla_\mathbf{A}\log|\det(\mathbf{A})| = \mathbf{A}^{-\top}$. In the section on {prf:ref}`matrix calculus <prop-matrix-gradients>` we found the same gradient by a different route.
