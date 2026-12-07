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
# The Multivariate Chain Rule

The {doc}`chain rule <../chapter_calculus/chain_rule>` for functions of several variables says that the Jacobian of a composition is the product of the Jacobians.
The main text only gives the idea of the proof. Here we prove the theorem in full.

The proof cannot simply apply the {doc}`scalar chain rule <scalar-scalar_chain_rule>` to each coordinate.
The scalar rule tells us what happens if a *single* input of a function changes.
In a composition $f(g(\mathbf{x}))$, however, changing one coordinate $x_j$ changes *all* $m$ entries of $g(\mathbf{x})$ at the same time.
To control this, we need a notion of differentiability that describes how a function behaves along every direction at once.

Throughout this section, $\|\cdot\|$ is the Euclidean norm.

## Differentiability in several variables

A function of one variable is differentiable at $x$ if it is well approximated by a line near $x$.
For a function of several variables, the line is replaced by a linear map, that is, by a matrix.

:::{prf:definition} Differentiability
:label: def-differentiable-appendix
:nonumber:

A function $f : \mathbb{R}^n \to \mathbb{R}^m$ is **differentiable at $\mathbf{x} \in \mathbb{R}^n$** if there is a matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ such that

$$
\lim_{\mathbf{h} \to \mathbf{0}}
\frac{\|f(\mathbf{x} + \mathbf{h}) - f(\mathbf{x}) - \mathbf{A}\mathbf{h}\|}{\|\mathbf{h}\|} = 0 .
$$
:::

In words: the error of the linear approximation $f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \mathbf{A}\mathbf{h}$ shrinks faster than $\|\mathbf{h}\|$.
We will use the definition in the following form. If we call the error of the approximation

$$
r(\mathbf{h}) = f(\mathbf{x} + \mathbf{h}) - f(\mathbf{x}) - \mathbf{A}\mathbf{h},
$$

then

$$
f(\mathbf{x} + \mathbf{h}) = f(\mathbf{x}) + \mathbf{A}\mathbf{h} + r(\mathbf{h})
\qquad\text{with}\qquad
\lim_{\mathbf{h} \to \mathbf{0}} \frac{\|r(\mathbf{h})\|}{\|\mathbf{h}\|} = 0 .
$$

For $n = m = 1$ this is the usual definition of the derivative, because

$$
\frac{|f(x + h) - f(x) - a h|}{|h|} = \left|\frac{f(x + h) - f(x)}{h} - a\right|
$$

tends to zero exactly if the difference quotient converges to $a$, that is, if $f'(x) = a$.

The matrix $\mathbf{A}$ in the definition is nothing new. It is the Jacobian.

:::{prf:lemma} The derivative is the Jacobian
:label: lem-derivative-is-jacobian-appendix
:nonumber:

Let $f : \mathbb{R}^n \to \mathbb{R}^m$ be differentiable at $\mathbf{x}$ with matrix $\mathbf{A}$.
Then all partial derivatives of $f$ exist at $\mathbf{x}$ and

$$
A_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}),
\qquad\text{that is,}\qquad \mathbf{A} = \mathbf{J}_f(\mathbf{x}).
$$

In particular, the matrix $\mathbf{A}$ is unique.
:::

:::{prf:proof}
We choose a displacement along the $j$-th coordinate axis, $\mathbf{h} = t\,\mathbf{e}_j$ with $t \neq 0$.
Then $\|\mathbf{h}\| = |t|$ and $\mathbf{A}\mathbf{h} = t\,\mathbf{A}\mathbf{e}_j$ is $t$ times the $j$-th column of $\mathbf{A}$.
The absolute value of a single entry of a vector is at most the norm of the vector, so for every $i$

$$
\begin{aligned}
\left|\frac{f_i(\mathbf{x} + t\,\mathbf{e}_j) - f_i(\mathbf{x})}{t} - A_{ij}\right|
&= \frac{|f_i(\mathbf{x} + t\,\mathbf{e}_j) - f_i(\mathbf{x}) - t A_{ij}|}{|t|} \\
&\le \frac{\|f(\mathbf{x} + \mathbf{h}) - f(\mathbf{x}) - \mathbf{A}\mathbf{h}\|}{\|\mathbf{h}\|} .
\end{aligned}
$$

The right-hand side tends to zero as $t \to 0$.
Hence the difference quotient on the left converges to $A_{ij}$, which is the definition of $\frac{\partial f_i}{\partial x_j}(\mathbf{x}) = A_{ij}$.
:::

The converse of the lemma is false: a function can have all partial derivatives at a point without being differentiable there, and for such functions the chain rule fails.

:::{prf:example} Partial derivatives are not enough
:label: ex-partial-derivatives-not-enough-appendix
:nonumber:

Let

$$
f(u_1, u_2) = \begin{cases} \dfrac{u_1 u_2}{u_1^2 + u_2^2}, & (u_1, u_2) \neq (0, 0), \\[2mm] 0, & (u_1, u_2) = (0, 0), \end{cases}
\qquad\text{and}\qquad
g(t) = \begin{pmatrix} t \\ t \end{pmatrix}.
$$

The function $f$ is zero on both coordinate axes, so both partial derivatives exist at the origin and are zero: $\mathbf{J}_f(\mathbf{0}) = \begin{pmatrix} 0 & 0 \end{pmatrix}$.
With $\mathbf{J}_g(0) = \begin{pmatrix} 1 & 1 \end{pmatrix}^{\!\top}$, the formula of the chain rule would give $(f \circ g)'(0) = \mathbf{J}_f(\mathbf{0})\,\mathbf{J}_g(0) = 0$.

But $(f \circ g)(t) = \frac{t^2}{2t^2} = \frac{1}{2}$ for all $t \neq 0$, while $(f \circ g)(0) = 0$.
The composition is not even continuous at $0$, so it has no derivative there.

There is no contradiction to the chain rule, because $f$ is not differentiable at the origin: the partial derivatives only see the two coordinate axes, and $g$ approaches the origin along the diagonal.
:::

The second ingredient of the proof is a bound on how much a matrix can stretch a vector.

:::{prf:lemma} Matrices are bounded
:label: lem-matrix-bounded-appendix
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{m \times n}$ and let $\|\mathbf{A}\|_F = \sqrt{\sum_{i=1}^m\sum_{j=1}^n A_{ij}^2}$ be its Frobenius norm. Then for all $\mathbf{h} \in \mathbb{R}^n$

$$
\|\mathbf{A}\mathbf{h}\| \le \|\mathbf{A}\|_F\,\|\mathbf{h}\| .
$$
:::

:::{prf:proof}
Let $\mathbf{a}_i^{\!\top}$ be the $i$-th row of $\mathbf{A}$. The $i$-th entry of $\mathbf{A}\mathbf{h}$ is $\mathbf{a}_i^{\!\top}\mathbf{h}$, and by the {doc}`Cauchy–Schwarz inequality <../chapter_spaces/inner_product_spaces>` $|\mathbf{a}_i^{\!\top}\mathbf{h}| \le \|\mathbf{a}_i\|\,\|\mathbf{h}\|$. Therefore

$$
\|\mathbf{A}\mathbf{h}\|^2 = \sum_{i=1}^m (\mathbf{a}_i^{\!\top}\mathbf{h})^2
\le \sum_{i=1}^m \|\mathbf{a}_i\|^2\,\|\mathbf{h}\|^2 = \|\mathbf{A}\|_F^2\,\|\mathbf{h}\|^2 .
$$

Taking the square root gives the claim.
:::

## The theorem and its proof

:::{prf:theorem} Multivariate Chain Rule
:label: thm-multivariate-chain-rule-appendix
:nonumber:

Suppose $f : \mathbb{R}^m \to \mathbb{R}^k$ and $g : \mathbb{R}^n \to \mathbb{R}^m$, where $g$ is differentiable at $\mathbf{x}$ and $f$ is differentiable at $g(\mathbf{x})$.

Then $f \circ g : \mathbb{R}^n \to \mathbb{R}^k$ is differentiable at $\mathbf{x}$ and

$$\mathbf{J}_{f \circ g}(\mathbf{x}) = \mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x}) .$$
:::

:::{prf:proof}
We abbreviate

$$
\mathbf{u} = g(\mathbf{x}) \in \mathbb{R}^m, \qquad
\mathbf{B} = \mathbf{J}_g(\mathbf{x}) \in \mathbb{R}^{m \times n}, \qquad
\mathbf{A} = \mathbf{J}_f(\mathbf{u}) \in \mathbb{R}^{k \times m} .
$$

We have to show that $f \circ g$ is differentiable at $\mathbf{x}$ with the matrix $\mathbf{A}\mathbf{B}$.
Since {prf:ref}`the derivative is the Jacobian <lem-derivative-is-jacobian-appendix>`, $\mathbf{A}\mathbf{B}$ is then the Jacobian of $f \circ g$ at $\mathbf{x}$.

**Step 1: write both functions as linear map plus error.**
By assumption, and since {prf:ref}`the derivative is the Jacobian <lem-derivative-is-jacobian-appendix>`, $g$ is differentiable at $\mathbf{x}$ with matrix $\mathbf{B}$ and $f$ is differentiable at $\mathbf{u}$ with matrix $\mathbf{A}$. With the errors

$$
r(\mathbf{h}) = g(\mathbf{x} + \mathbf{h}) - g(\mathbf{x}) - \mathbf{B}\mathbf{h}
\qquad\text{and}\qquad
s(\mathbf{v}) = f(\mathbf{u} + \mathbf{v}) - f(\mathbf{u}) - \mathbf{A}\mathbf{v}
$$

this means

$$
\lim_{\mathbf{h} \to \mathbf{0}} \frac{\|r(\mathbf{h})\|}{\|\mathbf{h}\|} = 0
\qquad\text{and}\qquad
\lim_{\mathbf{v} \to \mathbf{0}} \frac{\|s(\mathbf{v})\|}{\|\mathbf{v}\|} = 0 .
$$

**Step 2: expand the composition.**
A displacement $\mathbf{h}$ of the input moves the intermediate point $g(\mathbf{x})$ by

$$
\mathbf{v}(\mathbf{h}) = g(\mathbf{x} + \mathbf{h}) - g(\mathbf{x}) = \mathbf{B}\mathbf{h} + r(\mathbf{h}) .
$$

Inserting $g(\mathbf{x} + \mathbf{h}) = \mathbf{u} + \mathbf{v}(\mathbf{h})$ into $f$ gives

$$
\begin{aligned}
f(g(\mathbf{x} + \mathbf{h})) - f(g(\mathbf{x}))
&= f(\mathbf{u} + \mathbf{v}(\mathbf{h})) - f(\mathbf{u}) \\
&= \mathbf{A}\,\mathbf{v}(\mathbf{h}) + s(\mathbf{v}(\mathbf{h})) \\
&= \mathbf{A}\mathbf{B}\mathbf{h} + \underbrace{\mathbf{A}\,r(\mathbf{h}) + s(\mathbf{v}(\mathbf{h}))}_{=:\,R(\mathbf{h})} .
\end{aligned}
$$

So $R(\mathbf{h})$ is the error of approximating $f \circ g$ by the linear map $\mathbf{A}\mathbf{B}$, and it remains to show that $\|R(\mathbf{h})\| / \|\mathbf{h}\| \to 0$ as $\mathbf{h} \to \mathbf{0}$.
By the triangle inequality, $\|R(\mathbf{h})\| \le \|\mathbf{A}\,r(\mathbf{h})\| + \|s(\mathbf{v}(\mathbf{h}))\|$, and we treat the two terms separately.

**Step 3: the first term.**
Since {prf:ref}`matrices are bounded <lem-matrix-bounded-appendix>`,

$$
\frac{\|\mathbf{A}\,r(\mathbf{h})\|}{\|\mathbf{h}\|} \le \|\mathbf{A}\|_F\,\frac{\|r(\mathbf{h})\|}{\|\mathbf{h}\|} \longrightarrow 0
\qquad\text{as } \mathbf{h} \to \mathbf{0} .
$$

**Step 4: the second term.**
Let $\eta > 0$ be arbitrary.

1. Since $\|s(\mathbf{v})\| / \|\mathbf{v}\| \to 0$, there is a $\rho > 0$ such that

   $$
   \|s(\mathbf{v})\| \le \eta\,\|\mathbf{v}\| \qquad\text{for all } \|\mathbf{v}\| < \rho .
   $$

   This also holds for $\mathbf{v} = \mathbf{0}$, because $s(\mathbf{0}) = \mathbf{0}$.

2. Since $\|r(\mathbf{h})\| / \|\mathbf{h}\| \to 0$, there is a $\delta_1 > 0$ such that $\|r(\mathbf{h})\| \le \|\mathbf{h}\|$ for all $\|\mathbf{h}\| < \delta_1$. For these $\mathbf{h}$, the intermediate point moves at most proportionally to $\|\mathbf{h}\|$:

   $$
   \|\mathbf{v}(\mathbf{h})\| \le \|\mathbf{B}\mathbf{h}\| + \|r(\mathbf{h})\| \le C\,\|\mathbf{h}\|
   \qquad\text{with}\qquad C = \|\mathbf{B}\|_F + 1 .
   $$

3. Now let $0 < \|\mathbf{h}\| < \delta$ with $\delta = \min(\delta_1, \rho / C)$. Then $\|\mathbf{v}(\mathbf{h})\| \le C\,\|\mathbf{h}\| < \rho$, so both bounds apply and

   $$
   \frac{\|s(\mathbf{v}(\mathbf{h}))\|}{\|\mathbf{h}\|}
   \le \frac{\eta\,\|\mathbf{v}(\mathbf{h})\|}{\|\mathbf{h}\|}
   \le C\,\eta .
   $$

The constant $C$ does not depend on $\eta$, and $\eta$ was arbitrary. Hence $\|s(\mathbf{v}(\mathbf{h}))\| / \|\mathbf{h}\| \to 0$ as $\mathbf{h} \to \mathbf{0}$.

**Step 5: conclusion.**
Steps 3 and 4 together give

$$
\lim_{\mathbf{h} \to \mathbf{0}}
\frac{\|f(g(\mathbf{x} + \mathbf{h})) - f(g(\mathbf{x})) - \mathbf{A}\mathbf{B}\mathbf{h}\|}{\|\mathbf{h}\|}
= \lim_{\mathbf{h} \to \mathbf{0}} \frac{\|R(\mathbf{h})\|}{\|\mathbf{h}\|} = 0 .
$$

Thus $f \circ g$ is differentiable at $\mathbf{x}$ with the matrix $\mathbf{A}\mathbf{B}$, and since {prf:ref}`the derivative is the Jacobian <lem-derivative-is-jacobian-appendix>`,

$$
\mathbf{J}_{f \circ g}(\mathbf{x}) = \mathbf{A}\mathbf{B} = \mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x}) .
$$
:::

Three remarks on the proof.

- **Where the two hypotheses enter.** Differentiability of $f$ at $g(\mathbf{x})$ is used in step 4.1. Differentiability of $g$ at $\mathbf{x}$ is used twice: for the first term in step 3, and in step 4.2 to make sure that a small $\mathbf{h}$ leads to a small $\mathbf{v}(\mathbf{h})$.
- **No division by $\|\mathbf{v}(\mathbf{h})\|$.** It is tempting to write $\frac{\|s(\mathbf{v})\|}{\|\mathbf{h}\|} = \frac{\|s(\mathbf{v})\|}{\|\mathbf{v}\|}\cdot\frac{\|\mathbf{v}\|}{\|\mathbf{h}\|}$. This is not allowed, because $\mathbf{v}(\mathbf{h})$ can be zero for $\mathbf{h} \neq \mathbf{0}$, for example if $g$ is constant. The inequality in step 4.1 avoids the division.
- **The scalar chain rule is a special case.** For $n = m = k = 1$ the Jacobians are the $1 \times 1$ matrices $f'(g(x))$ and $g'(x)$, and the theorem becomes the scalar chain rule $(f \circ g)'(x) = f'(g(x))\,g'(x)$. The proof above does not use the scalar rule, and it only needs $g$ to be differentiable at the point $x$ and $f$ at the point $g(x)$.

## Numerical check

We check the theorem on the example from the main text,

$$
g(\mathbf{x}) = \begin{pmatrix} x_1 + x_2^2 \\ \tfrac{1}{2}x_2 + \tfrac{1}{2}\sin(2x_1) \end{pmatrix},
\qquad
f(\mathbf{u}) = \begin{pmatrix} u_1\cos u_2 \\ u_1\sin u_2 \end{pmatrix},
$$

at the point $\mathbf{x} = (1, 0.5)^{\!\top}$.
First we compare the product of the two Jacobians with a finite-difference approximation of the Jacobian of $f \circ g$.

```{code-cell} ipython3
import numpy as np

def g(x):
    x1, x2 = x
    return np.array([x1 + x2**2, 0.5 * x2 + 0.5 * np.sin(2 * x1)])

def J_g(x):
    x1, x2 = x
    return np.array([[1.0,            2 * x2],
                     [np.cos(2 * x1), 0.5]])

def f(u):
    u1, u2 = u
    return np.array([u1 * np.cos(u2), u1 * np.sin(u2)])

def J_f(u):
    u1, u2 = u
    return np.array([[np.cos(u2), -u1 * np.sin(u2)],
                     [np.sin(u2),  u1 * np.cos(u2)]])

def numerical_jacobian(func, x, eps=1e-6):
    """Central finite differences, one column per input coordinate."""
    columns = []
    for j in range(len(x)):
        step = np.zeros(len(x))
        step[j] = eps
        columns.append((func(x + step) - func(x - step)) / (2 * eps))
    return np.stack(columns, axis=1)

x = np.array([1.0, 0.5])
# chain rule
J_chain = J_f(g(x)) @ J_g(x)
# finite differences
J_numeric = numerical_jacobian(lambda z: f(g(z)), x)

print("chain rule J_f(g(x)) J_g(x):\n", J_chain)
print("finite differences:\n", J_numeric)
print("largest absolute difference:", np.abs(J_chain - J_numeric).max())
```

The definition of differentiability asks for more than matching partial derivatives: the error of the linear approximation, divided by $\|\mathbf{h}\|$, has to vanish along *all* directions $\mathbf{h}$.
The plot below shows the largest relative error over 360 directions as a function of the length $r = \|\mathbf{h}\|$ of the displacement.

For comparison we include a typical mistake: evaluating the Jacobian of $f$ at $\mathbf{x}$ instead of at $g(\mathbf{x})$.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt

# 360 unit vectors, shape (2, 360)
theta = np.linspace(0, 2 * np.pi, 360, endpoint=False)
directions = np.stack([np.cos(theta), np.sin(theta)])
radii = np.logspace(-5, 0, 60)

J, x_ = r"\mathbf{J}", r"\mathbf{x}"
candidates = [   # (label, matrix M, color, line style)
    (rf"chain rule: $\mathbf{{M}} = {J}_f(g({x_}))\,{J}_g({x_})$",
     J_f(g(x)) @ J_g(x), "#257de0", "-"),
    (rf"mistake: $\mathbf{{M}} = {J}_f({x_})\,{J}_g({x_})$",
     J_f(x) @ J_g(x), "#f47230", "--"),
]

fig, ax = plt.subplots(figsize=(7, 4.2))
for label, M, color, style in candidates:
    worst = []
    for radius in radii:
        H = radius * directions
        error = f(g(x[:, None] + H)) - f(g(x))[:, None] - M @ H
        worst.append(np.linalg.norm(error, axis=0).max() / radius)
    ax.loglog(radii, worst, color=color, ls=style, lw=2, label=label)

ax.set_xlabel(r"length of the displacement $r = \|\mathbf{h}\|$")
ax.set_ylabel("largest relative error")
ax.set_title(
    r"$\max_{\|\mathbf{h}\| = r}\ \|f(g(\mathbf{x}+\mathbf{h}))"
    r" - f(g(\mathbf{x})) - \mathbf{M}\mathbf{h}\|\,/\,r$",
    fontsize=11)
ax.grid(True, which="major", alpha=0.3)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
```

For the matrix of the chain rule, the relative error goes to zero proportionally to $r$.
For the wrong matrix it levels off at a positive value, so that matrix is not the derivative of $f \circ g$.
The derivative is unique: no other matrix than $\mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})$ can make the relative error vanish.
