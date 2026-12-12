# The Chain Rule for Scalar-Scalar Functions

The **Chain Rule** is a fundamental theorem in calculus that describes how to differentiate composite functions. It states that if you have two functions, $f$ and $g$, and you want to differentiate their composition $f(g(x))$, you can do so by multiplying the derivative of $f$ evaluated at $g(x)$ by the derivative of $g$ evaluated at $x$.
This is particularly useful when dealing with functions that are composed of other functions, as it allows us to break down the differentiation process into manageable parts. 

::: {prf:theorem} scalar-scalar chain rule
:label: thm-scalar-scalar-chain-rule-appendix
:nonumber:

Let $f: \mathbb{R} \to \mathbb{R}$ and $g: \mathbb{R} \to \mathbb{R}$ be functions. If $g$ is differentiable at $x_0$ and $f$ is differentiable at $u_0 = g(x_0)$, then the composition $( f \circ g)(x) = f\bigl(g(x)\bigr)$ is differentiable at $x_0$, and we have

$$
( f \circ g)'(x_0) = f'(g(x_0)) \cdot g'(x_0).
$$

where $\circ$ denotes function composition.
:::

:::{prf:proof} **Scalar–Scalar Chain Rule.**

Let $u_0 = g(x_0)$ and

$$
h(x)=f\bigl(g(x)\bigr).
$$
We have to show that the difference quotient of $h$ at $x_0$ converges to $f'(u_0)\,g'(x_0)$.

**Step 1: a slope function for $f$.**
Define

$$
\varphi(u) =
\begin{cases}
\dfrac{f(u)-f(u_0)}{u-u_0}, & u \neq u_0, \\[2mm]
f'(u_0), & u = u_0 .
\end{cases}
$$
For $u \neq u_0$, $\varphi(u)$ is the slope of the secant of $f$ through $u_0$ and $u$. The function $\varphi$ has two properties.

1. For **all** $u \in \mathbb{R}$,

   $$
   f(u) - f(u_0) = \varphi(u)\,(u - u_0).
   $$
   For $u \neq u_0$ this is the definition of $\varphi$, and for $u = u_0$ both sides are zero.

2. $\varphi$ is continuous at $u_0$, because $f$ is differentiable at $u_0$:

   $$
   \lim_{u\to u_0}\varphi(u)
   =\lim_{u\to u_0}\frac{f(u)-f(u_0)}{u-u_0}
   = f'(u_0) = \varphi(u_0).
   $$

**Step 2: $g$ is continuous at $x_0$.**
For $\Delta x \neq 0$ we can write the change of $g$ as its difference quotient times $\Delta x$. As $\Delta x\to0$,

$$
g(x_0+\Delta x)-g(x_0)
=\frac{g(x_0+\Delta x)-g(x_0)}{\Delta x}\cdot\Delta x
\;\longrightarrow\; g'(x_0)\cdot 0 = 0 .
$$
Hence $g(x_0+\Delta x)\to g(x_0)=u_0$.

**Step 3: the difference quotient of $h$.**
We insert $u = g(x_0+\Delta x)$ into the first property of $\varphi$ and divide by $\Delta x \neq 0$:

$$
\begin{aligned}
\frac{h(x_0+\Delta x)-h(x_0)}{\Delta x}
&=\frac{f\bigl(g(x_0+\Delta x)\bigr)-f(u_0)}{\Delta x} \\
&=\varphi\bigl(g(x_0+\Delta x)\bigr)\cdot\frac{g(x_0+\Delta x)-g(x_0)}{\Delta x}.
\end{aligned}
$$
We only divided by $\Delta x$, never by $\Delta u = g(x_0+\Delta x)-g(x_0)$. The equation therefore also holds if $\Delta u = 0$.

**Step 4: the limit.**
By step 2, $g(x_0+\Delta x)\to u_0$ as $\Delta x\to0$, and $\varphi$ is continuous at $u_0$. Hence the first factor converges to $\varphi(u_0)=f'(u_0)$. The second factor converges to $g'(x_0)$, because $g$ is differentiable at $x_0$. The limit of a product is the product of the limits, so

$$
h'(x_0)
=\lim_{\Delta x\to0}
\underbrace{\varphi\bigl(g(x_0+\Delta x)\bigr)}_{\to f'(u_0)}
\;\cdot\;
\underbrace{\frac{g(x_0+\Delta x)-g(x_0)}{\Delta x}}_{\to g'(x_0)}
= f'(g(x_0))\,g'(x_0).
$$
This completes the proof of the Chain Rule.
◻
:::

## Why the proof needs the slope function

Two shorter arguments suggest themselves. Both break down for functions that satisfy the assumptions of the theorem.

**Expanding the fraction.** With $\Delta u = g(x_0+\Delta x)-g(x_0)$, it is tempting to write

$$
\frac{f(u_0+\Delta u)-f(u_0)}{\Delta x}
=\frac{f(u_0+\Delta u)-f(u_0)}{\Delta u}\cdot\frac{\Delta u}{\Delta x}
$$
and to take the limit of each factor. This divides by $\Delta u$, which can be zero for arbitrarily small $\Delta x \neq 0$. An example is

$$
g(x) = \begin{cases} x^2\sin(1/x), & x \neq 0, \\ 0, & x = 0, \end{cases}
\qquad x_0 = 0 .
$$
This function is differentiable at $0$ with $g'(0) = \lim_{x\to0} x\sin(1/x) = 0$, and $g\bigl(\tfrac{1}{k\pi}\bigr) = 0 = g(0)$ for every integer $k \neq 0$. So $\Delta u = 0$ for $\Delta x = \tfrac{1}{k\pi}$, however large $k$ is.

**Using the mean value theorem.** One can also replace the first factor by $f'(\xi)$ for some $\xi$ between $u_0$ and $u_0+\Delta u$, and argue that $f'(\xi)\to f'(u_0)$. This needs more than the theorem assumes: $f$ has to be differentiable on a whole interval around $u_0$, and $f'$ has to be continuous at $u_0$. The same function shows that this can fail. For $f(u) = u^2\sin(1/u)$ with $f(0)=0$ the derivative exists everywhere,

$$
f'(u) = 2u\sin(1/u) - \cos(1/u) \quad\text{for } u \neq 0,
\qquad f'(0) = 0,
$$
but $f'(u)$ has no limit as $u \to 0$, so $f'$ is not continuous at $0$.

The slope function $\varphi$ avoids both problems: it is defined at $u_0$ itself, and its continuity at $u_0$ is exactly the differentiability of $f$ at $u_0$.

The same idea, written with an error term in place of the slope function, proves the {doc}`chain rule for functions of several variables <multivariate_chain_rule>`.
