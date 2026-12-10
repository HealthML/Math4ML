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
# Functions of Random Vectors

Just as a function applied to a univariate random variable results in a new random variable, applying a function to a random **vector** yields a new random **variable** (or vector).

Let $\mathbf{X} \in \mathbb{R}^n$ be a random vector, and let $f : \mathbb{R}^n \to \mathbb{R}^m$ be a measurable function. 

Then the composition

$$
\mathbf{Y} = f(\mathbf{X})
$$

defines a new random vector $\mathbf{Y} \in \mathbb{R}^m$.

## Scalar-Valued Functions

If $f : \mathbb{R}^n \to \mathbb{R}$, then $Y = f(\mathbf{X})$ is a scalar random variable.


### Example: Sum of Dice Rolls

Let $\mathbf{X} = \begin{bmatrix} X_1 \\ X_2 \end{bmatrix}$, where $X_1, X_2$ are the results of rolling two fair six-sided dice. 

Each component has values in $\{1, 2, 3, 4, 5, 6\}$.

Define a new random variable:

$$
Y = f(\mathbf{X}) = X_1 + X_2
$$

Then $Y$ is a random variable whose possible values are $\{2, 3, \dots, 12\}$, and the distribution of $Y$ can be computed by **counting** all combinations $(x_1, x_2)$ such that $x_1 + x_2 = y$. 

For example:

* $\mathbb{P}(Y=2) = \mathbb{P}(X_1=1, X_2=1) = \frac{1}{36}$
* $\mathbb{P}(Y=7) = \frac{6}{36}$
* $\mathbb{P}(Y=12) = \frac{1}{36}$

So even though $Y$ is not a component of $\mathbf{X}$, it is still a random variable **induced by** a function of $\mathbf{X}$.

## Vector-Valued Functions

If $f : \mathbb{R}^n \to \mathbb{R}^m$, then $f(\mathbf{X})$ is a random vector in $\mathbb{R}^m$.

This is especially useful when modeling **nonlinear transformations** of multivariate data.


---

### Example: Vector-Valued Transformation

Let $\mathbf{X} = \begin{bmatrix} X_1 \\ X_2 \end{bmatrix}$, where $X_1$ and $X_2$ are independent random variables uniformly distributed on $[0,1]$. 

Define a function:

$$
f(\mathbf{x}) = \begin{bmatrix} x_1 + x_2 \\ x_1 \cdot x_2 \end{bmatrix}
$$

Then $\mathbf{Y} = f(\mathbf{X})$ is a **random vector** in $\mathbb{R}^2$, whose first component is the **sum** of $X_1$ and $X_2$, and whose second component is the **product**. 

The distribution of $\mathbf{Y}$ is induced by pushing forward the joint distribution of $(X_1, X_2)$ through $f$.

## Change of Variables

In one dimension, the {prf:ref}`change of variable formula <change-of-variable-formula>` gives the density of $Y = f(X)$. Its factor $\left|\frac{d}{dy}f^{-1}(y)\right|$ accounts for how much $f$ stretches or compresses the real line. In several dimensions the Jacobian takes the place of the derivative, and the factor becomes the Jacobian determinant, the {doc}`local change of volume <../chapter_calculus/jacobian>`.

The function has to be one-to-one, with a well-behaved inverse. A function $f : \mathbb{R}^n \to \mathbb{R}^n$ is called a **diffeomorphism** if it is bijective and both $f$ and $f^{-1}$ are continuously differentiable. Applying the chain rule to $f^{-1}(f(\mathbf{x})) = \mathbf{x}$ shows that the Jacobians of $f$ and $f^{-1}$ are inverse to each other,

$$
\mathbf{J}_{f^{-1}}(f(\mathbf{x}))\,\mathbf{J}_f(\mathbf{x}) = \mathbf{I} ,
$$

so $\mathbf{J}_f(\mathbf{x})$ is invertible at every point.

:::{prf:theorem} Change of variables for random vectors
:label: thm-change-of-variables
:nonumber:

Let $\mathbf{X}$ be a random vector in $\mathbb{R}^n$ with density $p_{\mathbf{X}}$, and let $f : \mathbb{R}^n \to \mathbb{R}^n$ be a diffeomorphism. Then $\mathbf{Y} = f(\mathbf{X})$ has the density

$$
p_{\mathbf{Y}}(\mathbf{y}) = p_{\mathbf{X}}(f^{-1}(\mathbf{y}))\,\left|\det \mathbf{J}_{f^{-1}}(\mathbf{y})\right| = \frac{p_{\mathbf{X}}(\mathbf{x})}{\left|\det \mathbf{J}_f(\mathbf{x})\right|}, \qquad\text{where } \mathbf{x} = f^{-1}(\mathbf{y}) .
$$
:::

:::{prf:proof}
We prove the theorem for an affine function $f(\mathbf{x}) = \mathbf{A}\mathbf{x} + \mathbf{b}$ with an invertible matrix $\mathbf{A}$. For a region $B \subset \mathbb{R}^n$, the event $\mathbf{Y} \in B$ is the same as the event $\mathbf{X} \in f^{-1}(B)$, hence

$$
\mathbb{P}(\mathbf{Y} \in B) = \int_{f^{-1}(B)} p_{\mathbf{X}}(\mathbf{x})\operatorname{d}{\mathbf{x}} .
$$

We substitute $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{y} - \mathbf{b})$. This affine map multiplies all volumes by $|\det(\mathbf{A}^{-1})| = |\det(\mathbf{A})|^{-1}$, as we have seen in the section on the {doc}`determinant <../chapter_decompositions/determinant>`. Therefore

$$
\mathbb{P}(\mathbf{Y} \in B) = \int_{B} p_{\mathbf{X}}\big(\mathbf{A}^{-1}(\mathbf{y} - \mathbf{b})\big)\,\frac{1}{|\det(\mathbf{A})|}\operatorname{d}{\mathbf{y}} .
$$

This holds for every region $B$, so the integrand is the density of $\mathbf{Y}$. It is the claimed expression, because $\mathbf{J}_f = \mathbf{A}$ at every point.

For a general diffeomorphism the argument is the same, with the substitution rule for integrals in several variables in place of the affine substitution:

$$
\int_{f^{-1}(B)} p_{\mathbf{X}}(\mathbf{x})\operatorname{d}{\mathbf{x}} = \int_{B} p_{\mathbf{X}}(f^{-1}(\mathbf{y}))\,\left|\det \mathbf{J}_{f^{-1}}(\mathbf{y})\right|\operatorname{d}{\mathbf{y}} .
$$

We do not prove this rule here. It expresses that $f^{-1}$ is approximately affine near every point, with the matrix $\mathbf{J}_{f^{-1}}(\mathbf{y})$.
:::

The theorem is a statement about the conservation of probability mass. A small region around $\mathbf{x}$ with volume $V$ carries the probability $p_{\mathbf{X}}(\mathbf{x})\,V$. The function $f$ maps it to a region around $\mathbf{y}$ with volume $|\det \mathbf{J}_f(\mathbf{x})|\,V$ that carries the same probability. If the volume grows, the density has to drop by the same factor.

### Log-densities and compositions

In practice we work with logarithms, which turn the factor into a sum:

$$
\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}(\mathbf{x}) - \log\left|\det \mathbf{J}_f(\mathbf{x})\right|, \qquad \mathbf{x} = f^{-1}(\mathbf{y}) .
$$

Solving for the other density gives an equivalent form, in which nothing has to be inverted:

$$
\log p_{\mathbf{X}}(\mathbf{x}) = \log p_{\mathbf{Y}}(f(\mathbf{x})) + \log\left|\det \mathbf{J}_f(\mathbf{x})\right| .
$$

:::{prf:corollary} Log-determinant of a composition
:label: cor-change-of-variables-composition
:nonumber:

Let $f = f_K \circ \dots \circ f_1$ be a composition of diffeomorphisms of $\mathbb{R}^n$, and let $\mathbf{x}_0 = \mathbf{x}$ and $\mathbf{x}_k = f_k(\mathbf{x}_{k-1})$. Then $f$ is a diffeomorphism, and

$$
\log\left|\det \mathbf{J}_f(\mathbf{x})\right| = \sum_{k=1}^K \log\left|\det \mathbf{J}_{f_k}(\mathbf{x}_{k-1})\right| .
$$
:::

:::{prf:proof}
The inverse of $f$ is the composition of the inverses in reverse order, which is continuously differentiable. By the {prf:ref}`chain rule <chain-rule>`, $\mathbf{J}_f(\mathbf{x}) = \mathbf{J}_{f_K}(\mathbf{x}_{K-1})\cdots\mathbf{J}_{f_1}(\mathbf{x}_0)$. The determinant of a product is the product of the determinants, and the logarithm turns the product into a sum.
:::

### Example: the Gaussian density

Let $\mathbf{Z}$ be a random vector in $\mathbb{R}^n$ whose components are independent standard normal random variables, so that its density is the product $p_{\mathbf{Z}}(\mathbf{z}) = (2\pi)^{-n/2}\exp\left(-\frac{1}{2}\|\mathbf{z}\|_2^2\right)$. In the section on {doc}`random vectors <random_vectors>` we saw that

$$
\mathbf{X} = \boldsymbol{\mu} + \mathbf{L}\mathbf{Z}
$$

has mean $\boldsymbol{\mu}$ and covariance matrix $\mathbf{\Sigma} = \mathbf{L}\mathbf{L}^{\!\top\!}$. If $\mathbf{L}$ is invertible, we now also get its density. The inverse map is $\mathbf{z} = \mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu})$ with the constant Jacobian $\mathbf{L}^{-1}$, so

$$
\begin{aligned}
p_{\mathbf{X}}(\mathbf{x}) &= \frac{1}{|\det(\mathbf{L})|}\,p_{\mathbf{Z}}\big(\mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu})\big) \\
&= \frac{1}{\sqrt{(2\pi)^n\det(\mathbf{\Sigma})}}\exp\left(-\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^{\!\top\!}\mathbf{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})\right),
\end{aligned}
$$

where we have used $\mathbf{L}^{-\top}\mathbf{L}^{-1} = \mathbf{\Sigma}^{-1}$ and $\det(\mathbf{\Sigma}) = \det(\mathbf{L})^2$. This is the density of the {doc}`multivariate Gaussian distribution <gaussian>`. Its normalization constant, with the determinant of the covariance matrix, is the change of volume under the map $\mathbf{z} \mapsto \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$.

Read in the other direction, the whitening map $\mathbf{z} = \mathbf{L}^{-1}(\mathbf{x} - \boldsymbol{\mu})$ turns a Gaussian random vector into standard normal noise. It is the simplest example of a map that *normalizes* a distribution.

### Example: a nonlinear map

Let $\mathbf{X}$ be standard normal in $\mathbb{R}^2$, and

$$
f(\mathbf{x}) = \begin{bmatrix} x_1 \\ x_2\,e^{a x_1} + b\,x_1^2 \end{bmatrix}
\qquad\text{with}\qquad
\mathbf{J}_f(\mathbf{x}) = \begin{bmatrix} 1 & 0 \\ a\,x_2\,e^{a x_1} + 2b\,x_1 & e^{a x_1} \end{bmatrix}
$$

and $\det \mathbf{J}_f(\mathbf{x}) = e^{a x_1}$.

The first component is left alone. The second one is rescaled and shifted by amounts that depend on the first. Such a map is easy to invert: $x_1 = y_1$ and $x_2 = (y_2 - b\,y_1^2)\,e^{-a y_1}$. The Jacobian is triangular, so its determinant is the product of the diagonal entries, and the theorem gives

$$
\log p_{\mathbf{Y}}(\mathbf{y}) = \log p_{\mathbf{X}}\big(y_1,\ (y_2 - b\,y_1^2)\,e^{-a y_1}\big) - a\,y_1 .
$$

The plot shows samples of $\mathbf{X}$ and of $\mathbf{Y} = f(\mathbf{X})$ for $a = 0.6$ and $b = 0.5$, together with the contour lines of this density.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt

a, b = 0.6, 0.5

def f(x):
    x1, x2 = x[:, 0], x[:, 1]
    return np.column_stack([x1, x2 * np.exp(a * x1) + b * x1**2])

def f_inv(y):
    y1, y2 = y[:, 0], y[:, 1]
    return np.column_stack([y1, (y2 - b * y1**2) * np.exp(-a * y1)])

log_p_x = lambda x: -0.5 * np.sum(x**2, axis=1) - np.log(2 * np.pi)
log_p_y = lambda y: log_p_x(f_inv(y)) - a * y[:, 0]

rng = np.random.default_rng(0)
x = rng.normal(size=(200_000, 2))
y = f(x)

# midpoints of a fine grid that covers nearly all of the probability mass
h1, h2 = 0.02, 0.025
g1, g2 = np.meshgrid(-5 + h1 * (np.arange(500) + 0.5),
                     -25 + h2 * (np.arange(2400) + 0.5))
grid = np.column_stack([g1.ravel(), g2.ravel()])
cell = h1 * h2
density = np.exp(log_p_y(grid)).reshape(g1.shape)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
axs[0].scatter(x[:3000, 0], x[:3000, 1], s=3, alpha=0.4)
axs[0].set_title(r"samples of $\mathbf{X}$")
axs[0].set_aspect("equal")
axs[1].scatter(y[:3000, 0], y[:3000, 1], s=3, alpha=0.4)
fractions = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9])
levels = density.max() * fractions
axs[1].contour(g1, g2, density, levels=levels, colors="k", linewidths=0.8)
axs[1].set_title(r"samples of $\mathbf{Y}$, contours of $p_{\mathbf{Y}}$")
axs[1].set_xlim(-3.5, 3.5)
axs[1].set_ylim(-4, 9)
for ax, name in zip(axs, ["x", "y"]):
    ax.set_xlabel(f"${name}_1$")
    ax.set_ylabel(f"${name}_2$")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

in_box = (y[:, 0] > 0.5) & (y[:, 0] < 1.5) & (y[:, 1] > 0) & (y[:, 1] < 2)
box = (g1 > 0.5) & (g1 < 1.5) & (g2 > 0) & (g2 < 2)
total, mass = density.sum() * cell, density[box].sum() * cell
print(f"integral of p_Y over the grid                : {total:.4f}")
print(f"integral of p_Y over the box [0.5,1.5]x[0,2] : {mass:.4f}")
fraction = in_box.mean()
print(f"fraction of samples of Y in this box         : {fraction:.4f}")
```

The density from the formula integrates to one, and it assigns to a box the fraction of samples that fall into it.
Maps of this kind, which change one group of variables by an amount that depends on the other group, are the building blocks of {doc}`normalizing flows <../chapter_generative/normalizing_flows>`.

## When the Function Is Not One-to-One

The theorem requires $f$ to be one-to-one. If several points $\mathbf{x}$ are mapped to the same $\mathbf{y}$, each of them contributes, and the contributions add up:

$$
p_{\mathbf{Y}}(\mathbf{y}) = \sum_{\mathbf{x}\,:\,f(\mathbf{x}) = \mathbf{y}} \frac{p_{\mathbf{X}}(\mathbf{x})}{\left|\det \mathbf{J}_f(\mathbf{x})\right|}
$$

The example from above, $\mathbf{Y} = f(\mathbf{X}) = \begin{bmatrix} X_1 + X_2 \\ X_1 \cdot X_2 \end{bmatrix}$, is of this kind: exchanging $x_1$ and $x_2$ changes neither the sum nor the product, so every $\mathbf{y}$ has two preimages. Let us compute the density of $\mathbf{Y}$.

### Step 1: Define the input distribution

Let $X_1, X_2 \sim \text{Uniform}[0,1]$, and independent.

Then the joint density of $\mathbf{X} = (X_1, X_2)$ is

$$
p_{\mathbf{X}}(x_1, x_2) = 1 \quad \text{for } 0 \le x_1, x_2 \le 1
$$

---

### Step 2: Define the transformation

Let:

$$
\begin{aligned}
Y_1 &= f_1(x_1, x_2) = x_1 + x_2 \\
Y_2 &= f_2(x_1, x_2) = x_1 x_2
\end{aligned}
$$

We need to find the joint density $p_{\mathbf{Y}}(y_1, y_2)$. 

To do so, we must:

1. Express $(x_1, x_2)$ in terms of $(y_1, y_2)$
2. Compute the determinant of the Jacobian of the inverse transformation

---

### Step 3: Invert the transformation

We solve for $x_1, x_2$ from:

$$
\begin{aligned}
y_1 &= x_1 + x_2 \\
y_2 &= x_1 x_2
\end{aligned}
$$

This gives the quadratic equation:

$$
x^2 - y_1 x + y_2 = 0
$$

with solutions:

$$
x_1, x_2 = \frac{y_1 \pm \sqrt{y_1^2 - 4y_2}}{2}
$$

This only yields real values if $y_1^2 \ge 4y_2$. 

Let’s denote the roots as:

$$
x_1 = \frac{y_1 + \sqrt{y_1^2 - 4y_2}}{2}, \quad x_2 = \frac{y_1 - \sqrt{y_1^2 - 4y_2}}{2}
$$

or vice versa (symmetry doesn't matter since the Jacobian determinant will handle it).

---

### Step 4: Jacobian determinant

We compute the Jacobian matrix of $f$:

$$
J_f =
\begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2}
\end{bmatrix}
=
\begin{bmatrix}
1 & 1 \\
x_2 & x_1
\end{bmatrix}
$$

So the determinant is:

$$
\det J_f = x_1 - x_2
$$

We then get the change-of-variables density:

$$
p_{\mathbf{Y}}(y_1, y_2) = \sum_{\text{roots}} p_{\mathbf{X}}(x_1, x_2) \cdot \left| \det J_f(x_1, x_2) \right|^{-1}
$$

Because $p_{\mathbf{X}}(x_1, x_2) = 1$ in the domain $[0,1]^2$, we must restrict to the region where both $x_1, x_2 \in [0,1]$, and hence where $y_1 \in [0,2]$, $y_2 \in [0,1]$, and $y_1^2 \ge 4 y_2$.

Thus, the final density is:

$$
p_{\mathbf{Y}}(y_1, y_2) =
\begin{cases}
\frac{1}{|x_1 - x_2|}, & \text{if } 0 \le x_1, x_2 \le 1 \text{ and } x_1 + x_2 = y_1,\ x_1 x_2 = y_2 \\
0, & \text{otherwise}
\end{cases}
$$

We can now write this entirely in terms of $y_1$ and $y_2$, using:

$$
|x_1 - x_2| = \sqrt{y_1^2 - 4y_2}
$$

So:

$$
p_{\mathbf{Y}}(y_1, y_2) =
\begin{cases}
\frac{2}{\sqrt{y_1^2 - 4y_2}}, & \text{if } 0 \le x_1, x_2 \le 1 \text{ and } y_1^2 \ge 4 y_2 \\
0, & \text{otherwise}
\end{cases}
$$

The factor 2 accounts for the two symmetric roots (since $(x_1,x_2)$ and $(x_2,x_1)$ both map to the same $(y_1,y_2)$).

Both roots lie in $[0, 1]$ exactly if $0 \le y_1 \le 2$ and $\max(0,\, y_1 - 1) \le y_2 \le \frac{1}{4}y_1^2$, which describes the region of positive density in terms of $\mathbf{y}$ alone. As a check, integrating the density over $y_2$ gives $y_1$ for $y_1 \le 1$ and $2 - y_1$ for $y_1 \ge 1$. This is the triangular density of the sum of two independent uniform random variables, and it integrates to one.
