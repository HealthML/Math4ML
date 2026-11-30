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
# Matrix calculus

In the last section we minimized the ridge regression objective by gradient descent, and we simply stated its gradient:

$$
\nabla f(\mathbf{w}) = -\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda\mathbf{w}.
$$

Where does such a formula come from?
In principle we could write $f$ as a sum over all entries of $\mathbf{X}$, $\mathbf{y}$ and $\mathbf{w}$ and differentiate with respect to each $w_k$.
That always works, but it is slow and error-prone.
**Matrix calculus** is a small set of rules that lets us differentiate expressions in vectors and matrices directly.

Since a lot of optimization reduces to finding points where the gradient vanishes, these rules are used throughout the book. This section provides

1. the two rules that cover most of what we need,
2. a recipe that produces every other rule: expand to first order and read off the gradient,
3. gradients with respect to matrices, and
4. a numerical test with which you can check any gradient you derive.

Throughout, we arrange derivatives so that **the gradient has the same shape as the variable**: $\nabla_\mathbf{x} f$ is a column vector like $\mathbf{x}$, and $\nabla_\mathbf{A} f$ is a matrix like $\mathbf{A}$.

## Two basic rules

Probably the two most important rules for our purposes are the gradients of a linear function and of a quadratic form.

:::{prf:proposition} Gradients of linear functions and quadratic forms
:label: prop-gradient-linear-quadratic
:nonumber:

Let $\mathbf{a} \in \mathbb{R}^d$ and $\mathbf{A} \in \mathbb{R}^{d \times d}$. Then for all $\mathbf{x} \in \mathbb{R}^d$

$$\begin{aligned}
\nabla_\mathbf{x} (\mathbf{a}^{\!\top\!}\mathbf{x}) &= \mathbf{a} \\
\nabla_\mathbf{x} (\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}) &= (\mathbf{A} + \mathbf{A}^{\!\top\!})\mathbf{x}
\end{aligned}$$

In particular, if $\mathbf{A}$ is symmetric, then $\nabla_\mathbf{x} (\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}) = 2\mathbf{A}\mathbf{x}$.
:::

:::{prf:proof}
We write both functions as sums and take the partial derivative with respect to $x_k$.

For the linear function, $\mathbf{a}^{\!\top\!}\mathbf{x} = \sum_{i=1}^d a_i x_i$, and therefore $\frac{\partial}{\partial x_k}\mathbf{a}^{\!\top\!}\mathbf{x} = a_k$.

For the quadratic form, $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} = \sum_{i=1}^d\sum_{j=1}^d A_{ij}x_ix_j$.
The variable $x_k$ appears in the terms with $i = k$ and in the terms with $j = k$, so by the product rule

$$
\frac{\partial}{\partial x_k}\sum_{i=1}^d\sum_{j=1}^d A_{ij}x_ix_j
= \sum_{j=1}^d A_{kj}x_j + \sum_{i=1}^d A_{ik}x_i
= [\mathbf{A}\mathbf{x}]_k + [\mathbf{A}^{\!\top\!}\mathbf{x}]_k .
$$

Collecting the partial derivatives for $k = 1, \dots, d$ in a vector gives the claim.
If $\mathbf{A}$ is symmetric, then $\mathbf{A} + \mathbf{A}^{\!\top\!} = 2\mathbf{A}$.
:::

Note the analogy to the derivatives $(ax)' = a$ and $(ax^2)' = 2ax$ of single-variable calculus.

### Example: the gradient of ridge regression

We can now derive the gradient that we used for gradient descent. Multiplying out the squared norms,

$$
\begin{aligned}
f(\mathbf{w})
&= \frac{1}{2}(\mathbf{y} - \mathbf{X}\mathbf{w})^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) + \frac{\lambda}{2}\mathbf{w}^\top\mathbf{w} \\
&= \frac{1}{2}\mathbf{y}^\top\mathbf{y} - (\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \frac{1}{2}\mathbf{w}^\top(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{w},
\end{aligned}
$$

where we have used that the scalar $\mathbf{y}^\top\mathbf{X}\mathbf{w}$ equals its own transpose $\mathbf{w}^\top\mathbf{X}^\top\mathbf{y}$.
The first term does not depend on $\mathbf{w}$, the second term is linear in $\mathbf{w}$, and the third term is a quadratic form with the symmetric matrix $\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I}$.
Applying the two rules term by term gives

$$
\nabla f(\mathbf{w}) = -\mathbf{X}^\top\mathbf{y} + (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{w} = -\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda\mathbf{w}.
$$

## A recipe: expand to first order

Writing out sums becomes tedious for more complicated expressions. The following observation leads to a faster method.

:::{prf:proposition} Reading off the gradient from a first-order expansion
:label: prop-gradient-first-order-expansion
:nonumber:

Let $f : \mathbb{R}^d \to \mathbb{R}$ and $\mathbf{x} \in \mathbb{R}^d$.
Suppose there is a vector $\mathbf{g} \in \mathbb{R}^d$ such that

$$
f(\mathbf{x} + \mathbf{h}) = f(\mathbf{x}) + \mathbf{g}^\top\mathbf{h} + r(\mathbf{h})
\qquad\text{with}\qquad
\lim_{\mathbf{h} \to \mathbf{0}} \frac{r(\mathbf{h})}{\|\mathbf{h}\|_2} = 0 .
$$

Then all partial derivatives of $f$ exist at $\mathbf{x}$, and $\nabla f(\mathbf{x}) = \mathbf{g}$.
:::

:::{prf:proof}
Let $\mathbf{e}_k$ be the $k$-th standard basis vector and choose $\mathbf{h} = t\,\mathbf{e}_k$ with $t \neq 0$. Then $\mathbf{g}^\top\mathbf{h} = t\,g_k$ and $\|\mathbf{h}\|_2 = |t|$, so

$$
\frac{f(\mathbf{x} + t\,\mathbf{e}_k) - f(\mathbf{x})}{t} = g_k + \frac{r(t\,\mathbf{e}_k)}{t} \;\longrightarrow\; g_k \qquad \text{as } t \to 0 .
$$

The left-hand side converges to the partial derivative $\frac{\partial f}{\partial x_k}(\mathbf{x})$ by definition. Hence $[\nabla f(\mathbf{x})]_k = g_k$ for every $k$.
:::

A function that has such an expansion is called **differentiable** at $\mathbf{x}$: close to $\mathbf{x}$, it is approximated by a linear function up to an error that vanishes faster than $\|\mathbf{h}\|_2$.

This gives us a recipe for computing gradients:

1. Replace $\mathbf{x}$ by $\mathbf{x} + \mathbf{h}$ and multiply out.
2. Sort the result by powers of $\mathbf{h}$. The term without $\mathbf{h}$ is $f(\mathbf{x})$.
3. Write the term that is linear in $\mathbf{h}$ in the form $\mathbf{g}^\top\mathbf{h}$. Then $\mathbf{g}$ is the gradient.
4. Terms that contain two or more factors of $\mathbf{h}$ belong to the remainder $r(\mathbf{h})$ and can be ignored.

Let us repeat the ridge regression example with this recipe. Using $\|\mathbf{u} + \mathbf{v}\|_2^2 = \|\mathbf{u}\|_2^2 + 2\mathbf{u}^\top\mathbf{v} + \|\mathbf{v}\|_2^2$ twice,

$$
\begin{aligned}
f(\mathbf{w} + \mathbf{h})
&= \frac{1}{2}\|(\mathbf{y} - \mathbf{X}\mathbf{w}) - \mathbf{X}\mathbf{h}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w} + \mathbf{h}\|_2^2 \\
&= f(\mathbf{w}) + \underbrace{\left(-\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda\mathbf{w}\right)^\top}_{\nabla f(\mathbf{w})^\top}\mathbf{h} + \underbrace{\frac{1}{2}\|\mathbf{X}\mathbf{h}\|_2^2 + \frac{\lambda}{2}\|\mathbf{h}\|_2^2}_{r(\mathbf{h})} .
\end{aligned}
$$

The remainder contains two factors of $\mathbf{h}$ in each term. It is bounded by a constant times $\|\mathbf{h}\|_2^2$ and therefore vanishes faster than $\|\mathbf{h}\|_2$. We obtain the gradient in one line, without multiplying out the quadratic form.

## Gradients with respect to a matrix

Many quantities in machine learning are functions of a matrix: the loss of a linear model with a weight matrix $\mathbf{W}$, or the likelihood of a covariance matrix $\mathbf{\Sigma}$.
For a function $f : \mathbb{R}^{m \times n} \to \mathbb{R}$ we define the gradient $\nabla_\mathbf{A} f(\mathbf{A}) \in \mathbb{R}^{m \times n}$ as the matrix of partial derivatives

$$
[\nabla_\mathbf{A} f(\mathbf{A})]_{ij} = \frac{\partial f}{\partial A_{ij}}(\mathbf{A}) .
$$

Nothing new is happening here: a matrix is a vector with $mn$ entries that happen to be arranged in a rectangle.
The recipe above carries over, once we have a convenient way to write the inner product of two matrices.
This is provided by the **trace** $\operatorname{tr}(\mathbf{M}) = \sum_i M_{ii}$ of a square matrix, which we will study in more detail in the section on {doc}`the trace <../chapter_decompositions/trace>`.
For $\mathbf{G}, \mathbf{H} \in \mathbb{R}^{m \times n}$,

$$
\operatorname{tr}(\mathbf{G}^\top\mathbf{H}) = \sum_{i=1}^m\sum_{j=1}^n G_{ij}H_{ij},
$$

which is the inner product of $\mathbf{G}$ and $\mathbf{H}$ read as long vectors. The corresponding norm is the Frobenius norm $\|\mathbf{H}\|_F = \sqrt{\operatorname{tr}(\mathbf{H}^\top\mathbf{H})}$.
The first-order expansion therefore reads

$$
f(\mathbf{A} + \mathbf{H}) = f(\mathbf{A}) + \operatorname{tr}(\mathbf{G}^\top\mathbf{H}) + r(\mathbf{H})
\qquad\text{with}\qquad \lim_{\mathbf{H} \to \mathbf{0}} \frac{r(\mathbf{H})}{\|\mathbf{H}\|_F} = 0 ,
$$

and whenever $f$ has such an expansion, its gradient is $\nabla_\mathbf{A} f(\mathbf{A}) = \mathbf{G}$.

Three properties of the trace do most of the work when we bring the linear term into the form $\operatorname{tr}(\mathbf{G}^\top\mathbf{H})$:

* A scalar is its own trace: $s = \operatorname{tr}(s)$.
* $\operatorname{tr}(\mathbf{M}) = \operatorname{tr}(\mathbf{M}^\top)$.
* $\operatorname{tr}(\mathbf{M}\mathbf{N}) = \operatorname{tr}(\mathbf{N}\mathbf{M})$ whenever both products are defined, because $\sum_i\sum_j M_{ij}N_{ji} = \sum_j\sum_i N_{ji}M_{ij}$. Applied repeatedly, this allows us to rotate the factors of a product cyclically: $\operatorname{tr}(\mathbf{M}\mathbf{N}\mathbf{P}) = \operatorname{tr}(\mathbf{P}\mathbf{M}\mathbf{N})$.

:::{prf:proposition} Gradients with respect to a matrix
:label: prop-matrix-gradients
:nonumber:

In the following, $\mathbf{A}$ and $\mathbf{W}$ are the variables, and all other vectors and matrices are constants of compatible size.

(i) $\nabla_\mathbf{A} \operatorname{tr}(\mathbf{B}^\top\mathbf{A}) = \mathbf{B}$ and $\nabla_\mathbf{A} \operatorname{tr}(\mathbf{A}\mathbf{B}) = \mathbf{B}^\top$.

(ii) $\nabla_\mathbf{A} \left(\mathbf{u}^\top\mathbf{A}\mathbf{v}\right) = \mathbf{u}\mathbf{v}^\top$.

(iii) $\nabla_\mathbf{W}\, \frac{1}{2}\|\mathbf{X}\mathbf{W} - \mathbf{Y}\|_F^2 = \mathbf{X}^\top(\mathbf{X}\mathbf{W} - \mathbf{Y})$.

(iv) If $\mathbf{A}$ is square and invertible, then $\nabla_\mathbf{A} \log|\det(\mathbf{A})| = \mathbf{A}^{-\top}$, where $\mathbf{A}^{-\top} = (\mathbf{A}^{-1})^\top$.

(v) If $\mathbf{A}$ is square and invertible, then $\nabla_\mathbf{A} \operatorname{tr}(\mathbf{A}^{-1}\mathbf{B}) = -\mathbf{A}^{-\top}\mathbf{B}^\top\mathbf{A}^{-\top}$.
:::

:::{prf:proof}
(i) Since $\operatorname{tr}(\mathbf{B}^\top\mathbf{A}) = \sum_{i,j} B_{ij}A_{ij}$, the partial derivative with respect to $A_{ij}$ is $B_{ij}$. The second statement follows from $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A}) = \operatorname{tr}((\mathbf{B}^\top)^\top\mathbf{A})$.

(ii) A scalar is its own trace, and we may rotate the factors cyclically:
$\mathbf{u}^\top\mathbf{A}\mathbf{v} = \operatorname{tr}(\mathbf{u}^\top\mathbf{A}\mathbf{v}) = \operatorname{tr}(\mathbf{v}\mathbf{u}^\top\mathbf{A}) = \operatorname{tr}((\mathbf{u}\mathbf{v}^\top)^\top\mathbf{A})$. Now apply (i).

(iii) Let $\mathbf{R} = \mathbf{X}\mathbf{W} - \mathbf{Y}$. Then

$$
\begin{aligned}
\frac{1}{2}\|\mathbf{X}(\mathbf{W} + \mathbf{H}) - \mathbf{Y}\|_F^2
&= \frac{1}{2}\operatorname{tr}\left((\mathbf{R} + \mathbf{X}\mathbf{H})^\top(\mathbf{R} + \mathbf{X}\mathbf{H})\right) \\
&= \frac{1}{2}\|\mathbf{R}\|_F^2 + \operatorname{tr}(\mathbf{R}^\top\mathbf{X}\mathbf{H}) + \frac{1}{2}\|\mathbf{X}\mathbf{H}\|_F^2 .
\end{aligned}
$$

The linear term is $\operatorname{tr}(\mathbf{R}^\top\mathbf{X}\mathbf{H}) = \operatorname{tr}((\mathbf{X}^\top\mathbf{R})^\top\mathbf{H})$, and the last term contains two factors of $\mathbf{H}$. Hence the gradient is $\mathbf{X}^\top\mathbf{R}$.

(iv) We use two facts about {doc}`determinants <../chapter_decompositions/determinant>`.
First, the cofactor expansion along row $i$,

$$
\det(\mathbf{A}) = \sum_{j=1}^n A_{ij}C_{ij}, \qquad C_{ij} = (-1)^{i+j}\det(\mathbf{A}^{(i,j)}),
$$

where $\mathbf{A}^{(i,j)}$ is obtained from $\mathbf{A}$ by deleting row $i$ and column $j$.
Second, the cofactor formula for the inverse, $\mathbf{A}^{-1} = \frac{1}{\det(\mathbf{A})}\mathbf{C}^\top$, where $\mathbf{C}$ is the matrix of cofactors.
None of the cofactors $C_{i1}, \dots, C_{in}$ contains an entry of row $i$. Therefore the expansion along row $i$ is a linear function of the entry $A_{ij}$ with slope $C_{ij}$:

$$
\frac{\partial \det(\mathbf{A})}{\partial A_{ij}} = C_{ij},
\qquad\text{that is,}\qquad
\nabla_\mathbf{A}\det(\mathbf{A}) = \mathbf{C} = \det(\mathbf{A})\,\mathbf{A}^{-\top} .
$$

Since $\frac{\mathrm{d}}{\mathrm{d}t}\log|t| = \frac{1}{t}$ for $t \neq 0$, the single-variable chain rule gives
$\frac{\partial}{\partial A_{ij}}\log|\det(\mathbf{A})| = \frac{1}{\det(\mathbf{A})}C_{ij} = [\mathbf{A}^{-\top}]_{ij}$.

(v) The determinant is a continuous function of the entries of a matrix, so $\det(\mathbf{A} + \mathbf{H}) \neq 0$ for all sufficiently small $\mathbf{H}$. For such $\mathbf{H}$ the matrix $\mathbf{A} + \mathbf{H}$ is invertible, and by the cofactor formula its inverse depends continuously on $\mathbf{H}$. In particular, $(\mathbf{A} + \mathbf{H})^{-1}$ stays bounded as $\mathbf{H} \to \mathbf{0}$.
Multiplying both sides from the left by $\mathbf{A} + \mathbf{H}$ verifies the identity

$$
(\mathbf{A} + \mathbf{H})^{-1} = \mathbf{A}^{-1} - (\mathbf{A} + \mathbf{H})^{-1}\mathbf{H}\mathbf{A}^{-1} .
$$

Inserting this identity into its own right-hand side yields

$$
(\mathbf{A} + \mathbf{H})^{-1} = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{H}\mathbf{A}^{-1} + \underbrace{(\mathbf{A} + \mathbf{H})^{-1}\mathbf{H}\mathbf{A}^{-1}\mathbf{H}\mathbf{A}^{-1}}_{\text{two factors of } \mathbf{H}} .
$$

Multiplying by $\mathbf{B}$, taking the trace and rotating the factors gives the linear term
$-\operatorname{tr}(\mathbf{A}^{-1}\mathbf{H}\mathbf{A}^{-1}\mathbf{B}) = -\operatorname{tr}(\mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1}\mathbf{H}) = \operatorname{tr}\left((-\mathbf{A}^{-\top}\mathbf{B}^\top\mathbf{A}^{-\top})^\top\mathbf{H}\right)$.
:::

Rule (iii) generalizes the gradient of least squares from a weight vector to a weight matrix.
The proof of (v) contains a formula that is useful in its own right, the first-order expansion of the matrix inverse

$$
(\mathbf{A} + \mathbf{H})^{-1} \approx \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{H}\mathbf{A}^{-1},
$$

which is the matrix version of $\left(\frac{1}{a}\right)' = -\frac{1}{a^2}$.

**A remark on symmetric matrices.** In (iv) and (v) we have treated all entries of $\mathbf{A}$ as independent variables. If $\mathbf{A}$ is restricted to be symmetric, as a covariance matrix is, its entries are tied together.
This causes no trouble when we search for stationary points: a symmetric $\mathbf{A}$ is a stationary point of $f$ restricted to symmetric matrices exactly if $\operatorname{tr}(\mathbf{G}^\top\mathbf{H}) = 0$ for all symmetric $\mathbf{H}$, where $\mathbf{G} = \nabla_\mathbf{A}f(\mathbf{A})$ is the gradient computed as above.
If $\mathbf{G}$ is itself symmetric, choosing $\mathbf{H} = \mathbf{G}$ shows that this is the case exactly if $\mathbf{G} = \mathbf{0}$.

### Example: where we will need these rules

Rules (i) and (iv) are exactly what is needed to fit a Gaussian distribution to data, which we will do in the chapter on probability.
There, the function to be maximized over the symmetric positive definite matrix $\mathbf{\Lambda}$ (the inverse of the covariance matrix) is

$$
\ell(\mathbf{\Lambda}) = \frac{n}{2}\log\det(\mathbf{\Lambda}) - \frac{1}{2}\operatorname{tr}(\mathbf{\Lambda}\mathbf{S}),
$$

where $\mathbf{S}$ is a symmetric matrix computed from the $n$ data points. By (iv) and (i), and because $\mathbf{\Lambda}$ and $\mathbf{S}$ are symmetric,

$$
\nabla_\mathbf{\Lambda}\ell(\mathbf{\Lambda}) = \frac{n}{2}\mathbf{\Lambda}^{-1} - \frac{1}{2}\mathbf{S} .
$$

This gradient is symmetric. By the remark above, the stationary points are therefore the matrices with $\mathbf{\Lambda}^{-1} = \frac{1}{n}\mathbf{S}$.

## Check your gradients numerically

It is easy to lose a transpose or a sign in a derivation, so it is good practice to test every gradient before using it.
The definition of the partial derivative suggests a test that needs nothing but the function itself. For a small step size $\varepsilon$,

$$
\frac{\partial f}{\partial x_k}(\mathbf{x}) \approx \frac{f(\mathbf{x} + \varepsilon\,\mathbf{e}_k) - f(\mathbf{x} - \varepsilon\,\mathbf{e}_k)}{2\varepsilon} .
$$

This **central difference** is considerably more accurate than the one-sided difference $\frac{f(\mathbf{x} + \varepsilon\mathbf{e}_k) - f(\mathbf{x})}{\varepsilon}$, as the experiment at the end of this section shows.
The following function computes it for every entry of a vector or matrix.

```{code-cell} ipython3
import numpy as np

def numerical_gradient(f, A, eps=1e-6):
    """Approximate the gradient of f at A by central differences.

    f maps a vector or a matrix to a number.
    The result has the same shape as A."""
    A = np.asarray(A, dtype=float)
    G = np.zeros_like(A)
    for idx in np.ndindex(A.shape):
        E = np.zeros_like(A)
        E[idx] = eps
        G[idx] = (f(A + E) - f(A - E)) / (2 * eps)
    return G
```

We compare it with the formulas of this section at randomly chosen points.

```{code-cell} ipython3
rng = np.random.default_rng(0)
n, d, k = 20, 4, 3
X = rng.normal(size=(n, d))
y = rng.normal(size=n)
Y = rng.normal(size=(n, k))
w = rng.normal(size=d)
W = rng.normal(size=(d, k))
lam = 0.5
A = rng.normal(size=(d, d)) + 3 * np.eye(d)   # invertible, not symmetric
B = rng.normal(size=(d, d))
u, v = rng.normal(size=d), rng.normal(size=d)
A_inv = np.linalg.inv(A)

def ridge(w):
    return 0.5 * np.sum((y - X @ w)**2) + 0.5 * lam * np.sum(w**2)

def least_squares(W):
    return 0.5 * np.sum((X @ W - Y)**2)

# (name, function, point, gradient formula evaluated at the point)
checks = [
    ("ridge objective", ridge, w, -X.T @ (y - X @ w) + lam * w),
    ("tr(A B)", lambda A: np.trace(A @ B), A, B.T),
    ("u^T A v", lambda A: u @ A @ v, A, np.outer(u, v)),
    ("1/2 ||X W - Y||_F^2", least_squares, W, X.T @ (X @ W - Y)),
    ("log |det A|", lambda A: np.linalg.slogdet(A)[1], A, A_inv.T),
    ("tr(A^{-1} B)", lambda A: np.trace(np.linalg.inv(A) @ B), A,
     -A_inv.T @ B.T @ A_inv.T),
]

print(f"{'function':22s}max. abs. difference")
for name, f, point, formula in checks:
    difference = np.max(np.abs(numerical_gradient(f, point) - formula))
    print(f"{name:22s}{difference:.1e}")
```

All formulas agree with the numerical gradients up to the accuracy of the finite differences.
A wrong formula shows up immediately. For example, the simplified rule $\nabla_\mathbf{x}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = 2\mathbf{A}\mathbf{x}$ is only valid for symmetric matrices:

```{code-cell} ipython3
x = rng.normal(size=d)
quadratic_form = lambda x: x @ A @ x
numerical = numerical_gradient(quadratic_form, x)
error_correct = np.max(np.abs(numerical - (A + A.T) @ x))
error_wrong = np.max(np.abs(numerical - 2 * A @ x))
print(f"max. abs. difference to (A + A^T) x : {error_correct:.1e}")
print(f"max. abs. difference to 2 A x       : {error_wrong:.1e}")
```

How should the step size $\varepsilon$ be chosen? If $\varepsilon$ is too large, the difference quotient is a poor approximation of the derivative. If $\varepsilon$ is too small, $f(\mathbf{x} + \varepsilon\mathbf{e}_k)$ and $f(\mathbf{x} - \varepsilon\mathbf{e}_k)$ agree in almost all of their digits, and rounding errors dominate their difference.
The following plot shows both effects for the function $f(\mathbf{w}) = \sum_{i=1}^n \log(1 + \exp(\mathbf{x}_i^\top\mathbf{w}))$, which appears in logistic regression and has the gradient $\nabla f(\mathbf{w}) = \sum_{i=1}^n \frac{1}{1 + \exp(-\mathbf{x}_i^\top\mathbf{w})}\,\mathbf{x}_i$.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt

f = lambda w: np.sum(np.log1p(np.exp(X @ w)))
exact = X.T @ (1 / (1 + np.exp(-X @ w)))

eps_values = np.logspace(-14, 0, 57)
error_forward, error_central = [], []
for eps in eps_values:
    steps = eps * np.eye(d)
    forward = np.array([(f(w + h) - f(w)) / eps for h in steps])
    central = np.array([(f(w + h) - f(w - h)) / (2 * eps) for h in steps])
    error_forward.append(np.max(np.abs(forward - exact)))
    error_central.append(np.max(np.abs(central - exact)))

plt.figure(figsize=(7, 4))
plt.loglog(eps_values, error_forward, label="one-sided difference")
plt.loglog(eps_values, error_central, label="central difference")
plt.xlabel(r"step size $\varepsilon$")
plt.ylabel("max. error of the numerical gradient")
plt.title("Accuracy of finite differences")
plt.grid(True, which="major", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()
```

On the right of each minimum the approximation error dominates. It grows like $\varepsilon$ for the one-sided and like $\varepsilon^2$ for the central difference. On the left the rounding error dominates, which grows like $1/\varepsilon$.
For the central difference, step sizes around $10^{-6}$ to $10^{-5}$ are a good default for functions whose values are of order one.

Finite differences need two function evaluations per entry of the variable, so they are far too expensive to train a model with many parameters.
We use them to *test* gradients, not to compute them.
Automatic differentiation libraries such as PyTorch or JAX compute exact gradients at a cost comparable to a few function evaluations, no matter how many parameters there are. They apply the chain rule, which is the topic of the next sections.

## Summary

| Function | Gradient | Remark |
| :--- | :--- | :--- |
| $\mathbf{a}^\top\mathbf{x}$ | $\mathbf{a}$ | |
| $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | $2\mathbf{A}\mathbf{x}$ if $\mathbf{A}$ is symmetric |
| $\frac{1}{2}\Vert\mathbf{X}\mathbf{w} - \mathbf{y}\Vert_2^2$ | $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | least squares |
| $\operatorname{tr}(\mathbf{A}\mathbf{B})$ | $\mathbf{B}^\top$ | with respect to $\mathbf{A}$ |
| $\mathbf{u}^\top\mathbf{A}\mathbf{v}$ | $\mathbf{u}\mathbf{v}^\top$ | with respect to $\mathbf{A}$ |
| $\frac{1}{2}\Vert\mathbf{X}\mathbf{W} - \mathbf{Y}\Vert_F^2$ | $\mathbf{X}^\top(\mathbf{X}\mathbf{W} - \mathbf{Y})$ | with respect to $\mathbf{W}$ |
| $\log\vert\det(\mathbf{A})\vert$ | $\mathbf{A}^{-\top}$ | $\mathbf{A}^{-1}$ if $\mathbf{A}$ is symmetric |
| $\operatorname{tr}(\mathbf{A}^{-1}\mathbf{B})$ | $-\mathbf{A}^{-\top}\mathbf{B}^\top\mathbf{A}^{-\top}$ | with respect to $\mathbf{A}$ |

Two things to keep in mind:

* The recipe behind all of these rules is the same. Replace the variable by variable plus perturbation, keep the terms that are linear in the perturbation, and bring them into the form $\mathbf{g}^\top\mathbf{h}$ or $\operatorname{tr}(\mathbf{G}^\top\mathbf{H})$.
* Conventions differ between books. We arrange the gradient in the shape of the variable. Other authors use the transposed arrangement, in which the derivative of a scalar with respect to a column vector is a row vector. When you take a formula from a paper or from a reference such as *The Matrix Cookbook* (Petersen and Pedersen), compare the shapes first, and then check the formula numerically.
