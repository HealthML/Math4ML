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
# The chain rule

Most functions that we wish to optimize are not completely arbitrary
functions, but rather are composed of simpler functions which we know
how to handle. The chain rule gives us a way to calculate derivatives
for a composite function in terms of the derivatives of the simpler
functions that make it up.

The chain rule from single-variable calculus should be familiar:

Let $f: \mathbb{R} \to \mathbb{R}$ and $g: \mathbb{R} \to \mathbb{R}$ be differentiable functions. If $f$ is differentiable at $u_0 = g(x_0)$ and $g$ is differentiable at $x_0$, then the composition $( f \circ g)(x) = f\bigl(g(x)\bigr)$ is differentiable at $x_0$, and we have

$$
( f \circ g)'(x_0) = f'(g(x_0)) \cdot g'(x_0).
$$

where $\circ$ denotes function composition.
A proof of the single-variable chain rule is in the {doc}`Appendix <../appendix/scalar-scalar_chain_rule>`.

There is a natural generalization of this rule to multivariate functions.

:::{prf:theorem} Multivariate Chain Rule
:label: chain-rule
:nonumber:
Suppose $f : \mathbb{R}^m \to \mathbb{R}^k$ and
$g : \mathbb{R}^n \to \mathbb{R}^m$, where $g$ is differentiable at $\mathbf{x}$ and $f$ is differentiable at $g(\mathbf{x})$.

Then $f \circ g : \mathbb{R}^n \to \mathbb{R}^k$ is differentiable at $\mathbf{x}$ and

$$\mathbf{J}_{f \circ g}(\mathbf{x}) = \mathbf{J}_f(g(\mathbf{x}))\mathbf{J}_g(\mathbf{x})$$
:::


**Idea of the proof.** A function is differentiable at a point if, close to that point, it is well approximated by a linear map, and the matrix of that linear map is the Jacobian. For small displacements $\mathbf{h} \in \mathbb{R}^n$ and $\mathbf{v} \in \mathbb{R}^m$,

$$
g(\mathbf{x} + \mathbf{h}) \approx g(\mathbf{x}) + \mathbf{J}_g(\mathbf{x})\,\mathbf{h}
\qquad\text{and}\qquad
f(g(\mathbf{x}) + \mathbf{v}) \approx f(g(\mathbf{x})) + \mathbf{J}_f(g(\mathbf{x}))\,\mathbf{v} .
$$

Moving the input by $\mathbf{h}$ moves the intermediate point $g(\mathbf{x})$ by $\mathbf{v} = g(\mathbf{x} + \mathbf{h}) - g(\mathbf{x}) \approx \mathbf{J}_g(\mathbf{x})\,\mathbf{h}$. Inserting this into the approximation of $f$ gives

$$
f(g(\mathbf{x} + \mathbf{h})) \approx f(g(\mathbf{x})) + \mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})\,\mathbf{h} .
$$

The linear approximation of the composition is the composition of the linear approximations, and composing two linear maps means multiplying their matrices.

To turn this into a proof, we have to show that the errors hidden in the two "$\approx$" remain negligible after they have been combined. The full proof is in the {doc}`Appendix <../appendix/multivariate_chain_rule>`.

Written out for a single entry, the matrix product reads

$$
\frac{\partial (f\circ g)_i}{\partial x_j}(\mathbf{x})
=\sum_{\ell=1}^m
\frac{\partial f_i}{\partial u_\ell}\bigl(g(\mathbf{x})\bigr)
\;\cdot\;
\frac{\partial g_\ell}{\partial x_j}(\mathbf{x}),
$$

where $u_1, \dots, u_m$ denote the inputs of $f$.
The input $x_j$ influences the output $(f \circ g)_i$ through each of the $m$ intermediate values $g_1(\mathbf{x}), \dots, g_m(\mathbf{x})$, and the chain rule adds up the contributions of these $m$ paths.
Why they are added, and not combined in some other way, is the topic of the section {ref}`chain-rule-additive` below.

Note that the theorem requires $f$ and $g$ to be differentiable, which is more than the existence of all partial derivatives. The {doc}`Appendix <../appendix/multivariate_chain_rule>` contains an example where the partial derivatives exist and the formula fails.

In the special case $k = 1$ we have the following corollary since
$\nabla f = \mathbf{J}_f^{\!\top\!}$.

:::{prf:corollary} Chain Rule for Scalar-Valued Functions
:label: chain-rule-scalar
:nonumber:
Suppose $f : \mathbb{R}^m \to \mathbb{R}$ and
$g : \mathbb{R}^n \to \mathbb{R}^m$. Then
$f \circ g : \mathbb{R}^n \to \mathbb{R}$ and

$$\nabla (f \circ g)(\mathbf{x}) = \mathbf{J}_g(\mathbf{x})^{\!\top\!} \nabla f(g(\mathbf{x}))$$
:::

:::{prf:proof} **Proof of the Scalar‐Valued Chain Rule.**  

When $k=1$, $f\colon\mathbb{R}^m\to\mathbb{R}$ has Jacobian $\mathbf J_f(u)$ which is a $1\times m$ row vector, and its gradient is $\nabla f(u)=\mathbf J_f(u)^{\!\top}$.  Applying the matrix‐chain result:

$$
\mathbf J_{f\circ g}(x)
= \mathbf J_f\bigl(g(x)\bigr)\,\mathbf J_g(x)
\quad\Longrightarrow\quad
\nabla(f\circ g)(x)
=\bigl[\mathbf J_{f\circ g}(x)\bigr]^{\!\top}
=\mathbf J_g(x)^{\!\top}\,
\bigl[\mathbf J_f\bigl(g(x)\bigr)\bigr]^{\!\top}
=\mathbf J_g(x)^{\!\top}\,\nabla f\bigl(g(x)\bigr).
$$
Thus

$$
\boxed{
\nabla(f\circ g)(x)
= \mathbf J_g(x)^{\!\top}\,\nabla f\bigl(g(x)\bigr).
}
$$
◻
:::

## Visualizing the chain rule

The chain rule is a statement about what a composition does to a small neighborhood of $\mathbf{x}$. We can look at this directly for two functions from $\mathbb{R}^2$ to $\mathbb{R}^2$,

$$
g(\mathbf{x}) = \begin{pmatrix} x_1 + x_2^2 \\ \tfrac{1}{2}x_2 + \tfrac{1}{2}\sin(2x_1) \end{pmatrix},
\qquad
f(\mathbf{u}) = \begin{pmatrix} u_1\cos u_2 \\ u_1\sin u_2 \end{pmatrix},
$$

with the Jacobians

$$
\mathbf{J}_g(\mathbf{x}) = \begin{pmatrix} 1 & 2x_2 \\ \cos(2x_1) & \tfrac{1}{2} \end{pmatrix},
\qquad
\mathbf{J}_f(\mathbf{u}) = \begin{pmatrix} \cos u_2 & -u_1\sin u_2 \\ \sin u_2 & u_1\cos u_2 \end{pmatrix}.
$$

We draw a circle of radius $r$ around the point $\mathbf{x} = (1, 0.5)^{\!\top}$ and follow it through the composition: first through $g$, then through $f$.
Next to the exact image of the circle we draw what the Jacobians predict.
A matrix maps a circle to an ellipse, so the prediction after $g$ is the ellipse $g(\mathbf{x}) + \mathbf{J}_g(\mathbf{x})\,\mathbf{h}$, and the prediction of the chain rule after $f \circ g$ is the ellipse $f(g(\mathbf{x})) + \mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})\,\mathbf{h}$, where $\mathbf{h}$ runs over all vectors of length $r$.

```{code-cell} ipython3
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# inner function g: R^2 -> R^2 and its Jacobian
def g(x):
    x1, x2 = x
    return np.array([x1 + x2**2, 0.5 * x2 + 0.5 * np.sin(2 * x1)])

def J_g(x):
    x1, x2 = x
    return np.array([[1.0,            2 * x2],
                     [np.cos(2 * x1), 0.5]])

# outer function f: R^2 -> R^2 and its Jacobian
def f(u):
    u1, u2 = u
    return np.array([u1 * np.cos(u2), u1 * np.sin(u2)])

def J_f(u):
    u1, u2 = u
    return np.array([[np.cos(u2), -u1 * np.sin(u2)],
                     [np.sin(u2),  u1 * np.cos(u2)]])

x0 = np.array([1.0, 0.5])
u0 = g(x0)
y0 = f(u0)
B = J_g(x0)        # Jacobian of g at x
A = J_f(u0)        # Jacobian of f at g(x)

blue, orange, ink, muted = "#257de0", "#f47230", "#191919", "#666666"
theta = np.linspace(0, 2 * np.pi, 400)
circle = np.stack([np.cos(theta), np.sin(theta)])   # unit circle
radii = [0.5, 0.15, 0.04]

fig, axs = plt.subplots(3, 3, figsize=(9, 8.9))
for row, radius in enumerate(radii):
    H = radius * circle             # displacements h of length r
    X = x0[:, None] + H             # circle around x
    # (center, exact image of the circle, matrix of the prediction)
    panels = [
        (x0, X,       np.eye(2)),
        (u0, g(X),    B),
        (y0, f(g(X)), A @ B),
    ]
    for col, (center, exact, M) in enumerate(panels):
        ax = axs[row, col]
        ax.plot(*exact, color=blue, lw=2)
        if col > 0:
            ellipse = center[:, None] + M @ H
            ax.plot(*ellipse, color=orange, lw=2, ls="--")
        # predicted images of h = r e_1 (solid) and h = r e_2 (dotted)
        for j, style in enumerate(["-", ":"]):
            arrow = dict(arrowstyle="-|>", color=ink, lw=1.3, ls=style)
            ax.annotate("", xy=center + radius * M[:, j], xytext=center,
                        arrowprops=arrow)
        ax.plot(*center, "o", color=ink, ms=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=9, colors=muted)
    axs[row, 0].set_ylabel(rf"radius $r = {radius}$", fontsize=12)

x_, h_ = r"\mathbf{x}", r"\mathbf{h}"
titles = [rf"input: circle ${x_} + {h_}$",
          rf"after $g$:  $g({x_} + {h_})$",
          rf"after $f \circ g$:  $f(g({x_} + {h_}))$"]
for ax, title in zip(axs[0], titles):
    ax.set_title(title, fontsize=12)

handles = [
    Line2D([], [], color=blue, lw=2, label="exact image of the circle"),
    Line2D([], [], color=orange, lw=2, ls="--",
           label="prediction of the Jacobians (ellipse)"),
    Line2D([], [], color=ink, lw=1.3,
           label=rf"${h_} = r\,\mathbf{{e}}_1$ and its predicted image"),
    Line2D([], [], color=ink, lw=1.3, ls=":",
           label=rf"${h_} = r\,\mathbf{{e}}_2$ and its predicted image"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
           fontsize=11)
fig.tight_layout(rect=[0, 0.07, 1, 1])
plt.show()
```

Each row shows a different radius, and the axes zoom in from row to row.
For the large circle in the first row the two functions are visibly nonlinear, and the exact image (blue) is far from the ellipse (orange, dashed).
As the radius shrinks, the exact image and the ellipse become indistinguishable, both after $g$ and after $f \circ g$.
This is what differentiability means, and it is what the chain rule claims for the composition: near $\mathbf{x}$, moving the input by $\mathbf{h}$ changes the output of $f \circ g$ by approximately $\mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})\,\mathbf{h}$.

The arrows show the two columns of the respective matrix, scaled by $r$.
In the right column they are the columns of the product $\mathbf{J}_f(g(\mathbf{x}))\,\mathbf{J}_g(\mathbf{x})$, obtained by applying $\mathbf{J}_f(g(\mathbf{x}))$ to the arrows of the middle column.

(chain-rule-additive)=
## Why the chain rule is additive

The entry-wise formula combines derivatives in two ways.
Along one path $x_j \to u_\ell \to (f \circ g)_i$ the two derivatives are *multiplied*, as in the single-variable chain rule.
The contributions of the $m$ paths are then *added*.

The sum needs an explanation.
When $x_j$ moves, all intermediate values $u_1, \dots, u_m$ move at the same time, and the effect of moving two inputs of $f$ together is in general not the sum of the effects of moving each of them alone.
The chain rule is additive anyway, because the difference between the two is too small to show up in a derivative.

### One input, two paths

We look at the smallest case in which there is something to add: one input $t$, two intermediate values and one output,

$$
\varphi(t) = f\bigl(g_1(t),\, g_2(t)\bigr) .
$$

Let $\mathbf{u} = (u_1, u_2)^{\!\top} = g(t)$.
A step from $t$ to $t + h$ moves the intermediate values by $v_1 = g_1(t + h) - g_1(t)$ and $v_2 = g_2(t + h) - g_2(t)$.
We compare three changes of $f$:

$$
\begin{aligned}
\Delta_1 &= f(u_1 + v_1,\, u_2) - f(u_1, u_2) && \text{(only } u_1 \text{ moves)} \\
\Delta_2 &= f(u_1,\, u_2 + v_2) - f(u_1, u_2) && \text{(only } u_2 \text{ moves)} \\
\Delta &= f(u_1 + v_1,\, u_2 + v_2) - f(u_1, u_2) && \text{(both move)}
\end{aligned}
$$

The last one is the change that we want to understand, $\Delta = \varphi(t + h) - \varphi(t)$.
We call the part of it that the two single changes do not explain the *interaction* $I = \Delta - \Delta_1 - \Delta_2$, so that

$$
\varphi(t + h) - \varphi(t) = \Delta_1 + \Delta_2 + I .
$$

This holds for every $f$ and every $h$, because it only restates the definition of $I$.
The question is what happens to the three parts when we divide by $h$ and let $h \to 0$.

### The area of a rectangle

All three parts are visible if $f(u_1, u_2) = u_1 u_2$ is the area of a rectangle with the side lengths $u_1 = g_1(t)$ and $u_2 = g_2(t)$.
If the sides grow by $v_1$ and $v_2$, the area grows by two strips and a corner:

$$
\Delta_1 = v_1 u_2, \qquad \Delta_2 = u_1 v_2, \qquad I = v_1 v_2 .
$$

The figure shows a rectangle with the sides $u_1 = 2$ and $u_2 = 1.25$, which grow by $v_1 = h$ and $v_2 = h/2$.

```{code-cell} ipython3
:tags: [hide-input]
from matplotlib.patches import Patch, Rectangle

gray = "#9a9a9a"            # blue, orange, ink, muted: see the cell above
u1, u2 = 2.0, 1.25          # side lengths g_1(t) and g_2(t)
rate1, rate2 = 1.0, 0.5     # growth rates g_1'(t) and g_2'(t)

fig, axs = plt.subplots(1, 3, figsize=(9, 3.3), sharex=True, sharey=True)
for ax, h in zip(axs, [0.8, 0.4, 0.2]):
    v1, v2 = rate1 * h, rate2 * h       # growth of the two sides
    pieces = [   # (lower left corner, width, height, color)
        ((0, 0),   u1, u2, "#e6e6e6"),  # the old rectangle
        ((u1, 0),  v1, u2, blue),       # only side 1 grows
        ((0, u2),  u1, v2, orange),     # only side 2 grows
        ((u1, u2), v1, v2, gray),       # both grow: the interaction
    ]
    for corner, width, height, color in pieces:
        ax.add_patch(Rectangle(corner, width, height, facecolor=color,
                               edgecolor="white", lw=1.5))
    ax.text(u1 / 2, u2 / 2, r"$u_1 u_2$", ha="center", va="center",
            fontsize=12, color=ink)
    change = u2 * v1 + u1 * v2 + v1 * v2
    share = 100 * v1 * v2 / change
    title = rf"$h = {h}$" + "\n" + f"corner: {share:.0f}% of the change"
    ax.set_title(title, fontsize=11)
    ax.set_xlim(-0.05, 2.95)
    ax.set_ylim(-0.05, 1.8)
    ax.set_aspect("equal")
    ax.set_xlabel(r"side $u_1 + v_1$", fontsize=10, color=muted)
    ax.tick_params(labelsize=9, colors=muted)
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel(r"side $u_2 + v_2$", fontsize=10, color=muted)

labels = [r"$\Delta_1 = v_1 u_2$  (only $u_1$ changes)",
          r"$\Delta_2 = u_1 v_2$  (only $u_2$ changes)",
          r"$I = v_1 v_2$  (interaction)"]
handles = [Patch(color=color, label=label)
           for color, label in zip([blue, orange, gray], labels)]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
           fontsize=10.5)
fig.tight_layout(rect=[0, 0.1, 1, 1])
plt.show()
```

Each strip has one side that shrinks with $h$. The corner has two.
From one panel to the next, $h$ is halved: the strips are halved as well, but the corner is divided by four.
After dividing by $h$ and letting $h \to 0$, the strips survive and the corner does not:

$$
\begin{aligned}
\frac{\Delta_1}{h} &= \frac{v_1}{h}\,u_2 \;\to\; g_1'(t)\,g_2(t), \\
\frac{\Delta_2}{h} &= u_1\,\frac{v_2}{h} \;\to\; g_1(t)\,g_2'(t), \\
\frac{I}{h} &= \frac{v_1}{h}\,v_2 \;\to\; g_1'(t) \cdot 0 = 0 .
\end{aligned}
$$

The sum of the three limits is $\varphi'(t) = g_1'(t)\,g_2(t) + g_1(t)\,g_2'(t)$.
This is the product rule. It is the chain rule for the function $f(u_1, u_2) = u_1 u_2$, whose partial derivatives are $\frac{\partial f}{\partial u_1} = u_2$ and $\frac{\partial f}{\partial u_2} = u_1$.

### A general outer function

For a general differentiable $f$ the three parts are no longer areas, but in the limit they behave in the same way.

- $\Delta_1$ is the change of the function $\tau \mapsto f(g_1(\tau), u_2)$ between $\tau = t$ and $\tau = t + h$, where $u_2$ is held fixed.
  Only one variable moves, so the single-variable chain rule applies: $\frac{\Delta_1}{h} \to \frac{\partial f}{\partial u_1}(\mathbf{u})\,g_1'(t)$.
  This is the contribution of the path through $u_1$, a product of two derivatives.
- In the same way, $\frac{\Delta_2}{h} \to \frac{\partial f}{\partial u_2}(\mathbf{u})\,g_2'(t)$ is the contribution of the path through $u_2$.
- For the interaction we use that $f$ is differentiable at $\mathbf{u}$: its change is linear in the displacement $\mathbf{v}$, up to an error $s(\mathbf{v})$ that vanishes faster than $\|\mathbf{v}\|$,

  $$
  f(\mathbf{u} + \mathbf{v}) - f(\mathbf{u})
  = \frac{\partial f}{\partial u_1}(\mathbf{u})\,v_1 + \frac{\partial f}{\partial u_2}(\mathbf{u})\,v_2 + s(\mathbf{v}) .
  $$

  We write this down for the three displacements $(v_1, v_2)$, $(v_1, 0)$ and $(0, v_2)$ and subtract the second and the third line from the first. The linear terms cancel, and

  $$
  I = s(v_1, v_2) - s(v_1, 0) - s(0, v_2) .
  $$

  The interaction consists of errors of the linear approximation and of nothing else.
  The three displacements are at most as long as $\mathbf{v} = g(t + h) - g(t)$, whose length is at most proportional to $|h|$ for small $h$, because $g$ is differentiable at $t$.
  Hence $\frac{I}{h} \to 0$. (Step 4 of the proof in the {doc}`Appendix <../appendix/multivariate_chain_rule>` makes this last step precise.)

Adding the three limits gives the chain rule for two paths,

$$
\varphi'(t) = \frac{\partial f}{\partial u_1}(\mathbf{u})\,g_1'(t) + \frac{\partial f}{\partial u_2}(\mathbf{u})\,g_2'(t) .
$$

We look at this in the example of the previous section, for the entry $i = j = 1$ of the Jacobian: how does the first output $f_1(\mathbf{u}) = u_1 \cos u_2$ react if $x_1$ moves by $h$ and $x_2$ stays fixed?
In the notation of this section, $t = x_1$. The two paths contribute

$$
\begin{aligned}
\frac{\partial f_1}{\partial u_1}\,\frac{\partial g_1}{\partial x_1} &= \cos u_2 \cdot 1 \approx 0.762 , \\
\frac{\partial f_1}{\partial u_2}\,\frac{\partial g_2}{\partial x_1} &= -u_1 \sin u_2 \cdot \cos(2 x_1) \approx 0.337 .
\end{aligned}
$$

```{code-cell} ipython3
:tags: [hide-input]
# g, x0, u0 and the colors are defined in the first cell of this page
def f1(u1, u2):
    return u1 * np.cos(u2)

def split(h):
    """Displacement v of g and the three parts of the change of f_1."""
    v1, v2 = g(np.array([x0[0] + h, x0[1] + 0 * h])) - g(x0)[:, None]
    delta_1 = f1(u0[0] + v1, u0[1]) - f1(*u0)            # only u_1 moves
    delta_2 = f1(u0[0], u0[1] + v2) - f1(*u0)            # only u_2 moves
    delta = f1(u0[0] + v1, u0[1] + v2) - f1(*u0)         # both move
    return v1, v2, delta_1, delta_2, delta - delta_1 - delta_2

# the two terms of the chain rule
term_1 = np.cos(u0[1]) * 1.0
term_2 = -u0[0] * np.sin(u0[1]) * np.cos(2 * x0[0])

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.3))

# left: one step in the plane of the intermediate values
h_shown = 0.7
v1, v2, d1, d2, inter = (part[0] for part in split(np.array([h_shown])))
U1, U2 = np.meshgrid(np.linspace(0.78, 2.12, 200),
                     np.linspace(-0.1, 0.92, 200))
levels = left.contour(U1, U2, f1(U1, U2), colors="#c8c8c8", linewidths=1,
                      levels=np.arange(0.6, 2.2, 0.2))
left.clabel(levels, fontsize=8, fmt="%.1f", colors=muted)
c1, c2 = split(np.linspace(0, 0.8, 200))[:2]
left.plot(u0[0] + c1, u0[1] + c2, color=ink, lw=1.2, ls=":")
corners = np.array([[u0[0] + v1, u0[1]],          # only u_1 has moved
                    [u0[0],      u0[1] + v2],     # only u_2 has moved
                    [u0[0] + v1, u0[1] + v2]])    # both have moved
left.plot(*corners[[0, 2, 1]].T, color=muted, lw=0.8, ls="--")
for tip, color in zip(corners, [blue, orange, ink]):
    arrow = dict(arrowstyle="-|>", color=color, lw=2, shrinkA=0,
                 shrinkB=0)
    left.annotate("", xy=tip, xytext=u0, arrowprops=arrow)
left.plot(*u0, "o", color=ink, ms=5)
box = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
left.text(u0[0] - 0.03, u0[1] + 0.02, r"$\mathbf{u} = g(\mathbf{x})$",
          ha="right", va="bottom", fontsize=11, bbox=box)
left.text(u0[0] + v1 / 2, u0[1] + 0.03,
          rf"only $u_1$ moves: $\Delta_1 = {d1:.2f}$",
          ha="center", va="bottom", fontsize=10, bbox=box)
left.text(u0[0] - 0.03, u0[1] + v2 / 2,
          "only $u_2$ moves:\n" + rf"$\Delta_2 = {d2:.2f}$",
          ha="right", va="center", fontsize=10, bbox=box)
left.text(u0[0] + v1 / 2 + 0.05, u0[1] + v2 / 2 + 0.03,
          "both move:\n" + rf"$\Delta = {d1 + d2 + inter:.2f}$",
          ha="left", va="bottom", fontsize=10, bbox=box)
left.text(u0[0] + c1[-1] - 0.02, u0[1] + c2[-1] - 0.01,
          r"$g(\mathbf{x} + h\,\mathbf{e}_1)$", ha="right", va="top",
          fontsize=10, bbox=box)
left.set_xlim(0.78, 2.12)
left.set_ylim(-0.1, 0.92)
left.set_xlabel(r"$u_1$")
left.set_ylabel(r"$u_2$")
title = rf"the step $h = {h_shown}$ in the plane of $u_1$ and $u_2$"
left.set_title(title, fontsize=11)

# right: the difference quotient and its three parts for all steps h
hs = np.linspace(1e-3, 1.0, 400)
_, _, d1s, d2s, inters = split(hs)
tops = np.cumsum([d1s / hs, d2s / hs, inters / hs], axis=0)
bottoms = np.vstack([np.zeros_like(hs), tops[:-1]])
labels = [r"$\Delta_1 / h$", r"$\Delta_2 / h$", r"$I / h$"]
bands = zip(bottoms, tops, [blue, orange, gray], labels)
for bottom, top, color, label in bands:
    right.fill_between(hs, bottom, top, color=color, lw=0)
    right.plot(hs, top, color="white", lw=2)
    right.text(1.02, (bottom[-1] + top[-1]) / 2, label, fontsize=11,
               va="center", clip_on=False)
right.plot(hs, tops[-1], color=ink, lw=1.5)
right.axvline(h_shown, color=ink, lw=0.8, ls=":")
right.text(h_shown + 0.015, 1.72, "left panel", fontsize=9, color=muted,
           va="top")
right.plot([0, 0], [term_1, term_1 + term_2], "o", color=ink, ms=5,
           clip_on=False, zorder=5)
leader = dict(arrowstyle="-", color=ink, lw=0.8, shrinkB=4)
right.annotate("chain rule:\n"
               rf"${term_1:.3f} + {term_2:.3f} = {term_1 + term_2:.3f}$",
               xy=(0, term_1 + term_2), xytext=(0.05, 1.5), fontsize=10,
               va="bottom", arrowprops=leader)
right.set_xlim(0, 1)
right.set_ylim(0, 1.75)
right.set_xlabel(r"step $h$")
right.set_title(r"difference quotient $\Delta / h$, split into its parts",
                fontsize=11)
for ax in (left, right):
    ax.tick_params(labelsize=9, colors=muted)
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()
```

The left panel shows the step $h = 0.7$ in the plane of the intermediate values. The grey lines are level sets of $f_1$, and the dotted line is the path of $g(\mathbf{x} + h\,\mathbf{e}_1)$.
Moving only $u_1$ raises $f_1$ by $0.53$, and moving only $u_2$ raises it by $0.29$, together $0.82$.
Moving both raises it by $0.98$. The missing $0.16$ is the interaction: for a step of this size, $f_1$ is not additive.

The right panel shows the three parts divided by $h$ for all steps up to $h = 1$. They are stacked, so the upper edge is the difference quotient $\Delta / h$.
As $h \to 0$, the blue and the orange band approach the two terms of the chain rule (the two dots), and the grey band closes.

### Additivity comes from linearity

The argument used one property of $f$: near $\mathbf{u}$ it can be replaced by a linear map. Linear maps are additive.
A displacement is the sum of its parts along the coordinate axes, $\mathbf{v} = \sum_{\ell=1}^m v_\ell\,\mathbf{e}_\ell$, and therefore

$$
\mathbf{J}_f(\mathbf{u})\,\mathbf{v}
= \sum_{\ell=1}^m v_\ell\,\mathbf{J}_f(\mathbf{u})\,\mathbf{e}_\ell ,
$$

where $\mathbf{J}_f(\mathbf{u})\,\mathbf{e}_\ell$ is the $\ell$-th column of the Jacobian, the vector of the partial derivatives with respect to $u_\ell$.
For the linear approximation, moving all intermediate values at once has the same effect as moving them one at a time and adding the changes. There is no interaction.
The function $f$ itself has one, but it is part of the error of the linear approximation, and differentiability means that this error is negligible for small steps.

This is why the theorem asks for differentiability and not only for partial derivatives.
In the {prf:ref}`example in the Appendix <ex-partial-derivatives-not-enough-appendix>`, $f$ is zero on both coordinate axes and equal to $\tfrac{1}{2}$ on the diagonal away from the origin. With $g(t) = (t, t)^{\!\top}$ at $t = 0$ we get $\Delta_1 = \Delta_2 = 0$ and $\Delta = \tfrac{1}{2}$ for every $h \neq 0$.
The whole change is interaction, $\frac{I}{h} = \frac{1}{2h}$ does not go to zero, and the formula of the chain rule fails.

Nothing changes with more than two paths.
With $m$ intermediate values there are $m$ single changes $\Delta_1, \dots, \Delta_m$. Each of them, divided by $h$, converges to the product of the derivatives along one path, and the rest $I = \Delta - \sum_{\ell} \Delta_\ell$ again consists of errors of the linear approximation.
Doing this for every output $f_i$ and every input $x_j$ gives the entry-wise formula above, row $i$ of $\mathbf{J}_f$ times column $j$ of $\mathbf{J}_g$.

Two consequences are worth remembering.

- **A variable that is used several times.** If $t$ appears at several places of an expression, we can differentiate with respect to one occurrence at a time, treating the others as constants, and add the results.
  Formally, $\varphi(t) = f(t, \dots, t)$ is the composition of $f$ with $g(t) = (t, \dots, t)^{\!\top}$. All $g_\ell' = 1$, so $\varphi'(t) = \sum_{\ell} \frac{\partial f}{\partial u_\ell}(t, \dots, t)$.
  The product rule is one instance. Another one is a model that uses the same weight twice, $\varphi(w) = w \tanh(w x)$ with $\varphi'(w) = \tanh(w x) + w\,x\,\bigl(1 - \tanh^2(w x)\bigr)$.
- **Sums in gradient code.** In the next section, the parameters $\mathbf{W}_\phi$ of the basis functions influence the loss through every one of the $N$ training points. Each training point is a path, and the implementation adds up their contributions (`res.sum(0)`).
  Back-propagation does the same in general: a value that is used by several later computations receives the sum of the gradients that flow back from them.

## Chain Rule for Basis Function Regression

Now we can apply the chain rule to optimize the hyperparameters of the tanh basis functions in the context of our temperature prediction example.
We still have to modify our ridge regression code to use the tanh basis function class and enable optimization over the hyperparameters using the chain rule.

So, let's derive the Jacobian of ridge regression with respect to the hyperparameter matrix $\mathbf{W}_\phi$ of the basis functions $\mathbf{\phi}(\mathbf{x}): \mathbb{R}^D \to \mathbb{R}^K$.

Let's have a look in how the basis functions affect the loss function.

Let $f$ be the loss function, which is a function of the weights $\mathbf{w}$ and the hyperparameters $\mathbf{W}_\phi$ be the matrix of hyperparameters of the tanh basis functions. The loss function is given by:

$$
L(\mathbf{w}, \mathbf{W}_\phi) = \frac{1}{2N}\left(\sum_{n=1}^n l_n\right) + \frac{\lambda}{2}\|\mathbf{w}\|^2_2  + \frac{\lambda_{\mathbf{W}}}{2}\sum_{n,p}\mathbf{W}^2_{n,p}, 
$$

where each of the $l_n$ is the squared error for the prediction of the $n$-th data point and where we have added a quadratic regularizer on the entries of $\mathbf{W}$.

$$
L(\mathbf{w}, \mathbf{W}_\phi) = \frac{1}{2n}\left(\sum_{i=1}^n ({y}_i - \boldsymbol{\phi}(\mathbf{x}_i; \mathbf{W}_\phi)\mathbf{w})^2\right) + \frac{\lambda}{2}\|\mathbf{w}\|^2_2+ \frac{\lambda_{\mathbf{W}}}{2}\sum_{n,k}\mathbf{W}^2_{n,k}
$$

When combining all $N$ transformed input data points $\boldsymbol{\phi(\mathbf{x}_n;\mathbf{W}_\phi)}$ into the transformed design matrix $\boldsymbol{\Phi}(\mathbf{W}_\phi) \in\mathbb{R}^{N,P}$, and all the labels into the vector $\mathbf{y}\in\mathbb{R}^N$, we get

$$
L(\mathbf{w}, \mathbf{W}_\phi) = \frac{1}{2N}\left(\mathbf{y} - \boldsymbol{\Phi}(\mathbf{W}_\phi)\mathbf{w}\right)^\top\left(\mathbf{y} - \boldsymbol{\Phi}(\mathbf{W}_\phi)\mathbf{w}\right) + \frac{\lambda}{2}\|\mathbf{w}\|^2_2+ \frac{\lambda_{\mathbf{W}}}{2}\sum_{n,k}\mathbf{W}^2_{n,k}
$$

Let $\mathbf{J}_\phi$ be the Jacobian of the tanh basis functions with respect to the hyperparameters $\mathbf{W}_\phi$, as we have derived in the last section.

As the loss is scalar, we can apply the Chain Rule for Scalar-Valued Functions.

$$\nabla_{\mathbf{W}_\phi} (L \circ \Phi)(\mathbf{W}_\phi) = \mathbf{J}_\Phi(\mathbf{W}_\phi)^{\!\top\!} \nabla_{\mathbf{W}_\phi} L(\mathbf{w}, \mathbf{W}_\phi)$$

Note that we have defined the non-zero part of $\mathbf{J}_\Phi(\mathbf{W}_\phi)$ as a tensor of dimensionality $N$-by-$D+1$-by-$K$.

$$
J[n,d,k] \;=\; \frac{\partial\,\phi_{n,k}}{\partial\,W_{d,k}}
\;=\;
\begin{cases}
(1-\phi_{n,k}^2)\,X_{n,d}, & d<D\quad(\text{zero-based indexing}),\\
(1-\phi_{n,k}^2), & d=D\quad(\text{bias term}).
\end{cases}
$$

So in our implementation we will have to be careful in how we carry out the multiplication, as we do not have implemented the remaining zero-dimensions.

The missing ingredient that we need to derive is $\nabla_{\mathbf{W}_\phi} L(\mathbf{w}, \mathbf{W}_\phi)$. If we change $\mathbf{W}_\phi$ we are changing the data representation that goes into the regression function. It follows that in contrast to the gradient that we used to optimize the ridge regression weights, we now have to take the gradient of the mean squared error with respect to the input data dimensions.

Let's start by computing the gradient of the squared error $l_n$ for the $n$-th data point only:

$$
\nabla_{\boldsymbol{\phi}_n} l_n = \nabla_{\boldsymbol{\phi}_n} (y_n - \boldsymbol{\phi}(\mathbf{x}_n; \mathbf{W}_\phi)^\top\mathbf{w})^2 = -2 \mathbf{w}\cdot(y_n - \boldsymbol{\phi}(\mathbf{x}_n; \mathbf{W}_\phi)^\top\mathbf{w})
$$

This gradient is a vector of length $D+1$. It follows that the gradient for the loss $L$ over the whole training data set, will be a vector of length $(D+1)N$, i.e. the concatenation of the $N$ gradient vectors of all the $l_N$. As for implementation purposes it is useful to keep track of the sample indices and the dimension indices, we write this gradient as the $N$-by-$(D+1)$ matrix $\nabla_{\boldsymbol{\Phi}} L(\mathbf{w}, \mathbf{W}_\phi)$

$$
\nabla_{\boldsymbol{\Phi}} L(\mathbf{w}, \mathbf{W}_\phi) = 
\frac{1}{2n} \begin{pmatrix} (\nabla_{\boldsymbol{\phi}} l_n)^\top \end{pmatrix}_{n=1}^N= \frac{-1}{n} \begin{pmatrix}\mathbf{w}\cdot(y_n - \boldsymbol{\phi}(\mathbf{x}_n; \mathbf{W}_\phi)^\top\mathbf{w})\end{pmatrix}_{n=1}^N
$$

Alternatively, we could have used matrix derivatives to directly derive $\nabla_{\boldsymbol{\Phi}} L(\mathbf{w}, \mathbf{W}_\phi)$ as

$$
\nabla_{\boldsymbol{\Phi}} L(\mathbf{w}, \mathbf{W}_\phi) = \frac{-1}{n}\mathbf{w} \otimes \left(\mathbf{y}-\boldsymbol{\Phi}(\mathbf{W}_\phi)\mathbf{w}\right),
$$
where $\otimes$ is the outer product between the two vectors.

Let's integrate this term into our ridge regression implementation:

```{code-cell} ipython3
import numpy as np

class BasisFunctionRidgeRegressionGD:
    def __init__(self, basis_function, learning_rate=0.01, num_iterations=1000, ridge=0.1, ridge_basis=0.1):
        self.basis_function = basis_function
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.ridge = ridge
        self.ridge_basis = ridge_basis
        self.w = None

    def mse(self, X, y):
        # Mean Squared Error
        residuals = (y - self.pred(X))
        return np.mean(residuals*residuals)

    def d_loss_d_Phi(self, Phi, y):
        # gradient of the mean squared error w.r.t. Phi
        N = Phi.shape[0]
        if self.w is None:
            self.w = np.zeros(Phi.shape[1])
        residuals = (y - Phi @ self.w)
        return -residuals[:,np.newaxis] * self.w[np.newaxis,:] / N
    
    def loss(self, X, y):
        Phi = self.basis_function.transform(X)
        residuals = (y - Phi @ self.w)
        mse = np.mean(residuals*residuals)
        L = 0.5*mse + 0.5*self.ridge*np.sum(self.w**2)
        # add penalty on basis‐params:
        L += 0.5*self.ridge_basis*np.sum(self.basis_function.W**2)
        return L

    def gradient_w(self, X, y):
        # Gradient of the loss
        return -(self.basis_function.transform(X).T @ (y - self.pred(X))) / len(y) + self.ridge * self.w

    def gradient_basis_function(self, X, y):
        # Gradient of the loss
        return -self.w[np.newaxis,:] * (y - self.pred(X))[:,np.newaxis] / len(y)

    def gradient_basis_function_W(self, X, y):
        grad_loss_bf = self.gradient_basis_function(X, y)      # shape (N,P)
        jacobian_phi = self.basis_function.jacobian(X)     # shape (N,D+1,P)
        # chain‐rule: dL/dW_phi = sum_i grad_bf[i] • jacobian_phi[i]
        res = grad_loss_bf[:, None, :] * jacobian_phi          # (N, D+1, P)
        gW = res.sum(0)                                    # (D+1, P)
        # optional L2 on W:
        gW += self.ridge_basis * self.basis_function.W
        return gW

    def fit(self, X, y):
        Phi = self.basis_function.transform(X)
        # self.w = np.random.randn(Phi.shape[1])*0.001
        self.w = np.zeros(Phi.shape[1])
        for it in range(self.num_iterations):
            gW = self.gradient_basis_function_W(X, y)
            grad_w = self.gradient_w(X, y)
            # update basis function W and w
            self.basis_function.W -= self.learning_rate * gW
            self.w -= self.learning_rate * grad_w

    def pred(self, X):
        Phi = self.basis_function.transform(X)
        if self.w is None:
            self.w = np.zeros(Phi.shape[1])
        return Phi @ self.w

    def numerical_grad_W(self, X, y, eps=1e-7):
        """
        Numerically approximate dL/dW by central finite differences.
        Returns an array of the same shape as self.basis_function.W.
        """
        W = self.basis_function.W
        num_grad = np.zeros_like(W)
        # flatten indices
        it = np.nditer(W, flags=['multi_index'], op_flags=['readwrite'])
        while not it.finished:
            idx = it.multi_index
            orig = W[idx]
            # f(W + eps)
            W[idx] = orig + eps
            loss_plus = self.loss(X, y)
            # f(W - eps)
            W[idx] = orig - eps
            loss_minus = self.loss(X, y)
            # central difference
            num_grad[idx] = (loss_plus - loss_minus) / (2*eps)
            # restore
            W[idx] = orig
            it.iternext()
        return num_grad
```

Now, we have all the pieces together, to apply our new linear regression implementation to the temperature prediction problem, to fit the three tanh basis functions to the temperature data.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class TanhBasis:
    def __init__(self, W):
        """
        W: array of shape (D+1, P), where
        - W[:D, k] are the slopes a_dk for each input dimension d and unit k
        - W[D, k] is the bias b_k for unit k.
        """
        self.W = W.copy()

    def Z(self, X):
        """Compute the product of the input data and the weights."""
        if len(X.shape) == 1:
            X = X[:, np.newaxis]
        return X @ self.W[:-1] + self.W[-1]

    def transform(self, X):
        """Compute the tanh basis functions."""
        return np.tanh(self.Z(X))

    def jacobian(self, X):
        """Compute the Jacobian of the tanh basis functions."""
        if len(X.shape) == 1:
            X = X[:, np.newaxis]
        dZ_dW = np.hstack((X, np.ones((X.shape[0], 1)))) # shape (N,D+1)
        dPhi_dz = (1 - np.tanh(self.Z(X))**2)   # shape (N,P)
        return dZ_dW[:,:,np.newaxis] * dPhi_dz[:,np.newaxis,:] # shape (N,D+1,P)

    def numerical_jacobian(self, X, eps=1e-6):
        """
        Numerically approximate the Jacobian of transform(X) wrt W.
        Returns an array of shape (n, d+1, p).
        """
        original_W = self.W.copy()
        N, D = X.shape
        K = self.W.shape[1]
        num_J = np.zeros((N, D+1, K))
        # iterate over each parameter j,k
        for d in range(D+1):
            for k in range(K):
                # perturb up
                self.W = original_W.copy()
                self.W[d, k] += eps
                phi_plus = self.transform(X)
                # perturb down
                self.W = original_W.copy()
                self.W[d, k] -= eps
                phi_minus = self.transform(X)
                # central difference
                num_J[:, d, k] = (phi_plus[:, k] - phi_minus[:, k]) / (2 * eps)
        # restore W
        self.W = original_W
        return num_J

YEAR = 1900
def load_weather_data(year = None):
    """
    load data from a weather station in Potsdam
    """

    names = ['station', 'date' , 'type', 'measurement', 'e1','e2', 'E', 'e3']
    data = pd.read_csv('../../datasets/weatherstations/GM000003342.csv', names = names, low_memory=False) # 47876 rows, 8 columns
    # convert the date column to datetime format
    data['date'] = pd.to_datetime(data['date'], format="%Y%m%d") # 47876 unique days
    types = data['type'].unique()

    tmax = data[data['type']=='TMAX'][['date','measurement']] # Maximum temperature (tenths of degrees C), 47876
    tmin = data[data['type']=='TMIN'][['date','measurement']] # Minimum temperature (tenths of degrees C), 47876
    prcp = data[data['type']=='PRCP'][['date','measurement']] # Precipitation (tenths of mm), 47876
    snwd = data[data['type']=='SNWD'][['date','measurement']] # Snow depth (mm), different shape
    tavg = data[data['type']=='TAVG'][['date','measurement']] # average temperature, different shape 1386
    arr = np.array([tmax.measurement.values,tmin.measurement.values, prcp.measurement.values]).T 

    df = pd.DataFrame(arr/10.0, index=tmin.date, columns=['TMAX', 'TMIN', 'PRCP']) # compile data in a dataframe and convert temperatures to degrees C, precipitation to mm

    if year is not None:
        df = df[pd.to_datetime(f'{year}-1-1'):pd.to_datetime(f'{year}-12-31')]
    
    df['days'] = (df.index - df.index.min()).days
    return df

# Load weather data for the year 2000
df = load_weather_data(year = YEAR)

np.random.seed(2)
idx = np.random.permutation(df.shape[0])

idx_train = idx[0:100]
idx_test = idx[100:]

data_train = df.iloc[idx_train]
data_test = df.iloc[idx_test]

N_train = 100

a = np.array([.1, .2, .3])
b = np.array([-10.0,-50.0,-100.0])
W = np.array([a, b])

# tanh_basis = TanhBasis(W)
tanh_basis = TanhBasis(W)

ridge = 0.1     # strength of the L2 penalty in ridge regression
ridge_basis = 0.1     # strength of the L2 penalty on the parameters of the basis function

x_train = data_train.days.values[:N_train][:,np.newaxis] * 1.0
# X_train = tanh_basis(x_train, a, b)
y_train = data_train.TMAX.values[:N_train]

reg = BasisFunctionRidgeRegressionGD(basis_function=tanh_basis,ridge=ridge, learning_rate=0.00001, num_iterations=1000000, ridge_basis=ridge_basis)
reg.fit(x_train, y_train)

x_days = np.arange(366)[:,np.newaxis]
y_days_pred = reg.pred(x_days)

x_test = data_test.days.values[:,np.newaxis] * 1.0
y_test = data_test.TMAX.values
y_test_pred = reg.pred(x_test)
print("training MSE : %.4f" % reg.mse(x_train, y_train))
print("test MSE     : %.4f" % reg.mse(x_test, y_test))


fig = plt.figure()
ax = plt.plot(x_train,y_train,'.')
ax = plt.plot(x_test,y_test,'.')
ax = plt.legend(["train MSE = %.2f" % reg.mse(x_train, y_train),"test MSE = %.2f" % reg.mse(x_test, y_test)])
ax = plt.plot(x_days,y_days_pred)
ax = plt.ylim([-27,39])
ax = plt.xlabel("day of the year")
ax = plt.ylabel("Maximum Temperature - degree C")
ax = plt.title("Year : %i        N : %i" % (YEAR, N_train))
```
After fitting, we observe that the first sigmoid function has been stretched out to fit most of the first half year to model the increase in temperature up to summer and the second sigmoid basis function models the temperature decrease into the winter. The third basis function seems to overfit to some points at the end of the yet.
Overall, both the train MSE and the test MSE have been drastically decreased compared to our hand-picked basis functions before.

## Chain rule and the back-propagation algorithm

Note that the model that we have derived represents a fully-connected neural network with a single hidden layer and the tanh activation function, or if we also count the output layer, this would be a 2-layer neural network.
In the neural network world, the transformed data $\boldsymbol\Phi(\mathbf{X}; \mathbf{W}_\phi)$ would correspond to the nodes on the hidden layer of the neural network and the parameter matrix $\mathbf{W}_\phi$ would correspond to the weights of the hidden layer.

We have used the chain rule to compute the gradient of $L$ with respect to $\mathbf{W}_\phi$.
It turns out that neural networks use the back-propagation algorithm to compute such gradients. The back-propagation is fundamentally based on the chain rule. However, it represents a  more efficient implementation than the one that we have used here, as it would organize all computations into a forward pass that computes all the network layers up to the loss functions, while caching all the intermediate computations, and a backward pass, where it traces the network back towards the input and re-using all cached terms. Our implementation does not make use of caching and thus would be slower than the back-propagation algorithm.
The {doc}`next section <automatic_differentiation>` derives the back-propagation algorithm and explains how software computes such gradients automatically.

Now, from a deep learning perspective, our 2-layer neural network would still be considered fairly shallow.
If you would like to learn more about the back-propagation algorithm and how to build and train massively deep neural network architectures, check out the excellent [Dive into Deep Learning](https://d2l.ai) online book.