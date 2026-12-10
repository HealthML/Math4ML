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
# Lagrange multipliers

Up to now we have minimized functions over all of $\mathbb{R}^d$, where a minimizer has to satisfy the {prf:ref}`first-order condition <thm-first-order-condition>` $\nabla f(\mathbf{x}) = \mathbf{0}$. Many problems come with a constraint: we look for the *unit vector* along which data vary most, or for the *probability vector* that is best in some sense. This section extends the first-order condition to problems of the form

$$
\text{minimize } f(\mathbf{x}) \qquad\text{subject to}\qquad g(\mathbf{x}) = 0 ,
$$

where $f, g : \mathbb{R}^d \to \mathbb{R}$ are continuously differentiable. Maximization problems are covered as well, since maximizing $f$ means minimizing $-f$.

## The idea

The points that satisfy the constraint form a curve in $\mathbb{R}^2$ or a surface in higher dimensions, the level set $\{\mathbf{x} : g(\mathbf{x}) = 0\}$. At a minimizer $\mathbf{x}^*$ on this surface the gradient of $f$ need not vanish. What must hold is weaker: $f$ must not decrease, to first order, when we move *along the surface*.

Which directions lead along the surface? From the first-order expansion $g(\mathbf{x}^* + \mathbf{h}) \approx g(\mathbf{x}^*) + \nabla g(\mathbf{x}^*)^{\!\top\!}\mathbf{h}$ we see that $g$ stays at zero, to first order, exactly for the steps $\mathbf{h}$ that are orthogonal to $\nabla g(\mathbf{x}^*)$. If $\nabla f(\mathbf{x}^*)$ had a component in one of these directions, a small step against it would decrease $f$ without leaving the surface. So $\nabla f(\mathbf{x}^*)$ must be orthogonal to all of them, which leaves only one possibility: it is a multiple of $\nabla g(\mathbf{x}^*)$.

:::{prf:theorem} Lagrange multipliers
:label: thm-lagrange-multipliers
:nonumber:

Let $f, g : \mathbb{R}^d \to \mathbb{R}$ be continuously differentiable, and let $\mathbf{x}^*$ be a local minimizer or maximizer of $f$ on the set $\{\mathbf{x} : g(\mathbf{x}) = 0\}$. If $\nabla g(\mathbf{x}^*) \neq \mathbf{0}$, then there is a number $\lambda$ such that

$$
\nabla f(\mathbf{x}^*) + \lambda\,\nabla g(\mathbf{x}^*) = \mathbf{0} .
$$

The number $\lambda$ is called a **Lagrange multiplier**.
:::

:::{prf:proof}
We give the argument up to one step that we take from analysis. Let $\mathbf{h}$ be a direction with $\nabla g(\mathbf{x}^*)^{\!\top\!}\mathbf{h} = 0$. Because $\nabla g(\mathbf{x}^*) \neq \mathbf{0}$, the implicit function theorem provides a differentiable curve $\gamma(t)$ that stays in the set $\{g = 0\}$, passes through $\gamma(0) = \mathbf{x}^*$ and has the velocity $\gamma'(0) = \mathbf{h}$ there. The function $t \mapsto f(\gamma(t))$ of one variable has a local extremum at $t = 0$, so its derivative vanishes, and by the {prf:ref}`chain rule <chain-rule-scalar>` this derivative is $\nabla f(\mathbf{x}^*)^{\!\top\!}\mathbf{h}$.

Hence $\nabla f(\mathbf{x}^*)$ is orthogonal to every vector that is orthogonal to $\nabla g(\mathbf{x}^*)$. The vectors orthogonal to $\nabla g(\mathbf{x}^*)$ form a subspace of dimension $d - 1$, and the vectors orthogonal to this subspace form the line spanned by $\nabla g(\mathbf{x}^*)$. So $\nabla f(\mathbf{x}^*)$ lies on this line.
:::

In practice we use the theorem through the **Lagrangian**

$$
\mathcal{L}(\mathbf{x}, \lambda) = f(\mathbf{x}) + \lambda\,g(\mathbf{x}) .
$$

Setting its partial derivatives with respect to $\mathbf{x}$ to zero is the condition of the theorem, and setting the derivative with respect to $\lambda$ to zero gives back the constraint $g(\mathbf{x}) = 0$. These are $d + 1$ equations for the $d + 1$ unknowns $\mathbf{x}$ and $\lambda$. As in the unconstrained case, the condition is necessary but not sufficient: its solutions are candidates, among which we still have to identify the minimizer.

With several constraints $g_1(\mathbf{x}) = 0, \dots, g_m(\mathbf{x}) = 0$ whose gradients are linearly independent at $\mathbf{x}^*$, each constraint gets its own multiplier, and the condition reads $\nabla f(\mathbf{x}^*) + \sum_{j=1}^m \lambda_j\nabla g_j(\mathbf{x}^*) = \mathbf{0}$.

## Example: the largest value of a quadratic form

Let $\mathbf{A}$ be a symmetric matrix. We look for the unit vector that maximizes the quadratic form $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}$, that is, we use the constraint $g(\mathbf{x}) = 1 - \mathbf{x}^{\!\top\!}\mathbf{x} = 0$. The Lagrangian and its gradient are

$$
\mathcal{L}(\mathbf{x}, \lambda) = \mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} + \lambda\,(1 - \mathbf{x}^{\!\top\!}\mathbf{x}), \qquad \nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = 2\mathbf{A}\mathbf{x} - 2\lambda\mathbf{x} .
$$

The condition $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$ is the eigenvalue equation $\mathbf{A}\mathbf{x} = \lambda\mathbf{x}$. The candidates are exactly the unit eigenvectors of $\mathbf{A}$, and the multiplier is the eigenvalue. At a candidate the objective is $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x} = \lambda\,\mathbf{x}^{\!\top\!}\mathbf{x} = \lambda$, so the maximum is the largest eigenvalue and the minimum is the smallest one. We will derive the same result in a different way in the section on {doc}`Rayleigh quotients <../chapter_decompositions/Rayleigh_quotients>`. If $\mathbf{A}$ is a covariance matrix, the maximizer is the direction of largest variance, the first principal direction.

The plot shows the contour lines of $\mathbf{x}^{\!\top\!}\mathbf{A}\mathbf{x}$ for a $2 \times 2$ matrix together with the unit circle. At the maximizer and at the minimizer, a contour line touches the circle and the two gradients are parallel. At any other point of the circle they are not, and we can improve by moving along the circle.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2.0, 0.8], [0.8, 1.0]])
eigenvalues, eigenvectors = np.linalg.eigh(A)

side = np.linspace(-1.7, 1.7, 300)
g1, g2 = np.meshgrid(side, side)
values = A[0, 0] * g1**2 + 2 * A[0, 1] * g1 * g2 + A[1, 1] * g2**2
angles = np.linspace(0, 2 * np.pi, 400)
levels = [0.25, eigenvalues[0], 1.2, 1.8, eigenvalues[1], 3.2, 4.2]

fig, ax = plt.subplots(figsize=(6.2, 6.2))
ax.contour(g1, g2, values, levels=levels, colors="gray", linewidths=0.8)
ax.plot(np.cos(angles), np.sin(angles), color="k", lw=2,
        label=r"constraint $\mathbf{x}^\top\mathbf{x} = 1$")

other = np.array([np.cos(2.2), np.sin(2.2)])
points = [(eigenvectors[:, 1], "tab:red", "maximizer"),
          (eigenvectors[:, 0], "tab:blue", "minimizer"),
          (other, "tab:green", "another point")]
for x, color, name in points:
    # gradients of x^T A x and of 1 - x^T x
    grad_f, grad_g = 2 * A @ x, -2 * x
    ax.plot(*x, "o", color=color, label=name)
    ax.arrow(*x, *(0.22 * grad_f), color=color, width=0.012,
             length_includes_head=True)
    ax.arrow(*x, *(0.22 * grad_g), color="k", width=0.006,
             length_includes_head=True)
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_title(r"colored arrows: $\nabla f$, black arrows: $\nabla g$")
ax.legend(loc="upper right", fontsize=9)
plt.show()
```

## Example: maximum entropy and the softmax

Consider $K$ outcomes with scores $s_1, \dots, s_K$. Among all probability vectors $\mathbf{p}$ that have a prescribed average score $\sum_k p_k s_k = c$, which one is the most uncertain? As a measure of uncertainty we use the entropy $H(\mathbf{p}) = -\sum_k p_k\log p_k$, which we will study in the section on {doc}`entropy and the KL divergence <../chapter_probability/kl_divergence>`.

There are two constraints: the average score, and the fact that probabilities sum to one. The Lagrangian is

$$
\mathcal{L}(\mathbf{p}, \lambda_0, \lambda_1) = -\sum_{k=1}^K p_k\log p_k + \lambda_0\left(\sum_{k=1}^K p_k - 1\right) + \lambda_1\left(\sum_{k=1}^K p_k s_k - c\right) .
$$

Setting the derivative with respect to $p_k$ to zero gives

$$
-\log p_k - 1 + \lambda_0 + \lambda_1 s_k = 0, \qquad\text{that is,}\qquad p_k = e^{\lambda_0 - 1}\,e^{\lambda_1 s_k} .
$$

The first factor is the same for all $k$, and the first constraint determines it:

$$
p_k = \frac{e^{\lambda_1 s_k}}{\sum_{j=1}^K e^{\lambda_1 s_j}} .
$$

This is the **softmax** function, applied to the scores multiplied by $\lambda_1$. The value of $\lambda_1$ follows from the prescribed average $c$. We have not imposed that the probabilities are nonnegative, but the solution is positive by itself. Since the entropy is a concave function and the constraints are linear, this candidate is the maximizer.

The softmax function, which turns the scores of a classifier into probabilities, is therefore not an arbitrary choice. It is the least committed distribution that is consistent with a given average score. The following code confirms the result with a numerical optimizer.

```{code-cell} ipython3
from scipy.optimize import minimize

s = np.array([0.3, -1.0, 2.0, 0.7])    # scores
c = 0.9                                # prescribed average score

negative_entropy = lambda p: np.sum(p * np.log(p))
constraints = [{"type": "eq", "fun": lambda p: np.sum(p) - 1},
               {"type": "eq", "fun": lambda p: p @ s - c}]
result = minimize(negative_entropy, np.full(4, 0.25),
                  constraints=constraints, bounds=[(1e-9, 1)] * 4)
p = result.x

# lambda_1 is the slope of log p_k as a function of s_k
lam = np.polyfit(s, np.log(p), deg=1)[0]
softmax = np.exp(lam * s) / np.sum(np.exp(lam * s))
print("numerical maximizer  :", np.round(p, 4))
print("softmax(lambda_1 * s):", np.round(softmax, 4))
print(f"with lambda_1 = {lam:.3f}")
```

The method of this section also works when the unknown is not a vector but a function, for example a probability density. We take this step in the section on the {doc}`calculus of variations <../chapter_generative/calculus_of_variations>`.

**Further reading.** Constraints in the form of inequalities lead to the Karush-Kuhn-Tucker conditions, which are the basis of support vector machines. See S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004, chapter 5.
