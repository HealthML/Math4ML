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
# Functions of Random Variables

A very useful property of random variables is that **functions of random variables are again random variables**.

## Formal Definition of a Function of a Random Variable

Let $X : \Omega \to \mathbb{R}$ be a random variable, and let $f : \mathbb{R} \to \mathbb{R}$ be a deterministic function.
Then the **composition** $Y = f(X)$ defines a new random variable:

$$
Y : \Omega \to \mathbb{R}, \quad Y(\omega) = f(X(\omega))
$$

This is again measurable and hence a valid random variable.

---

### Example: Square of a Random Variable

Suppose $X$ is the number of heads in two tosses of a fair coin, with range $X(\Omega) = \{0, 1, 2\}$.
Let $Y = f(X) = X^2$. Then

$$
Y(\Omega) = \{f(0), f(1), f(2)\} = \{0, 1, 4\}
$$

We can compute the distribution of $Y$ by mapping the probabilities from $X$ through $f$:

$$
\begin{aligned}
\mathbb{P}(Y = 0) &= \mathbb{P}(X = 0) = 0.25 \\
\mathbb{P}(Y = 1) &= \mathbb{P}(X = 1) = 0.5 \\
\mathbb{P}(Y = 4) &= \mathbb{P}(X = 2) = 0.25 \\
\end{aligned}
$$

So even though the function $f(x) = x^2$ changes the values, it preserves how probabilities are transported.

---

### General Recipe

To compute the **distribution** of $Y = f(X)$, use:

* **Discrete** case:

  $$
  \mathbb{P}(Y = y) = \sum_{\substack{x \in X(\Omega) \\ f(x) = y}} \mathbb{P}(X = x)
  $$

* **Continuous** case (if $f$ is invertible and differentiable):
  Use the **change-of-variable formula** for densities:


:::{prf:theorem} Change of Variable Formula
:label: change-of-variable-formula
:nonumber:

Let $X$ be a continuous random variable with probability density function (PDF) $p_X(x)$.

Let $Y = f(X)$ be a new random variable, where $f$ is an invertible and differentiable function.

Then the PDF of $Y$ is given by:

$$
p_Y(y) = p_X(f^{-1}(y)) \cdot \left| \frac{d}{dy} f^{-1}(y) \right|
$$

:::

:::{prf:proof} Change of Variable Formula

Let $X$ be a continuous random variable with probability density function (PDF) $p_X(x)$, and let $Y = f(X)$ be a new random variable, where $f$ is an invertible and differentiable function. 

We want to find the PDF of $Y$, denoted as $p_Y(y)$.

The proof starts from the definition of the CDF of $Y$, which is $F_Y(y) = P(Y \le y)$. 

The PDF can then be found by differentiating the CDF: $p_Y(y) = \frac{d}{dy}F_Y(y)$.

We will consider two cases for the function $f$: monotonically increasing and monotonically decreasing.

#### Case 1: $f$ is strictly monotonically increasing

If $f$ is an increasing function, its inverse $f^{-1}$ is also an increasing function. 

The inequality $f(X) \le y$ is equivalent to $X \le f^{-1}(y)$.

1.  **CDF of Y**:
    The CDF of $Y$ can be expressed in terms of the CDF of $X$:

    $$
    F_Y(y) = P(Y \le y) = P(f(X) \le y) = P(X \le f^{-1}(y)) = F_X(f^{-1}(y))
    $$

2.  **PDF of Y**:
    To find the PDF of $Y$, we differentiate its CDF with respect to $y$. 
    
    Using the chain rule, we get:

    $$
    p_Y(y) = \frac{d}{dy}F_Y(y) = \frac{d}{dy}F_X(f^{-1}(y))
    $$
    The derivative of $F_X(x)$ is $p_X(x)$, so:

    $$
    p_Y(y) = p_X(f^{-1}(y)) \cdot \frac{d}{dy}f^{-1}(y)
    $$
    Since $f$ (and thus $f^{-1}$) is increasing, its derivative $\frac{d}{dy}f^{-1}(y)$ is positive. 
    
    Therefore, we can write it as an absolute value:

    $$
    p_Y(y) = p_X(f^{-1}(y)) \cdot \left| \frac{d}{dy}f^{-1}(y) \right|
    $$

#### Case 2: $f$ is strictly monotonically decreasing

If $f$ is a decreasing function, its inverse $f^{-1}$ is also a decreasing function. 

The inequality $f(X) \le y$ is now equivalent to $X \ge f^{-1}(y)$.

1.  **CDF of Y**:
    The CDF of $Y$ is:

    $$
    F_Y(y) = P(Y \le y) = P(f(X) \le y) = P(X \ge f^{-1}(y))
    $$
    For a continuous variable, $P(X \ge x) = 1 - P(X < x) = 1 - P(X \le x) = 1 - F_X(x)$. 
    
    So:
    
    $$
    F_Y(y) = 1 - F_X(f^{-1}(y))
    $$

2.  **PDF of Y**:
    Differentiating the CDF of $Y$ with respect to $y$:
    
    $$
    p_Y(y) = \frac{d}{dy}F_Y(y) = \frac{d}{dy}(1 - F_X(f^{-1}(y))) = - \frac{d}{dy}F_X(f^{-1}(y))
    $$
    
    Using the chain rule again:
    
    $$
    p_Y(y) = - p_X(f^{-1}(y)) \cdot \frac{d}{dy}f^{-1}(y)
    $$
    
    Since $f$ (and thus $f^{-1}$) is decreasing, its derivative $\frac{d}{dy}f^{-1}(y)$ is negative. 
    
    The negative sign in the expression makes the whole term positive, as a PDF must be. We can express this using an absolute value:
    
    $$
    p_Y(y) = p_X(f^{-1}(y)) \cdot \left| \frac{d}{dy}f^{-1}(y) \right|
    $$

#### Conclusion

In both cases—whether $f$ is monotonically increasing or decreasing—the formula for the PDF of $Y$ is the same:

$$
p_Y(y) = p_X(f^{-1}(y)) \cdot \left| \frac{d}{dy} f^{-1}(y) \right|
$$
This completes the proof for any invertible and differentiable function $f$.
:::

---

## Example: Exponential Distribution

Let $X \sim \text{Uniform}(0, 1)$, and let $Y = f(X) = -\log(X)$.

Let's plot the function $f(x) = -log(x)$:
```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt

# Define the function f and its inverse
f = lambda x: -np.log(x)
f_inv = lambda y: np.exp(-y)
x_vals = np.linspace(0.01, 1.0, 500)  # avoid log(0)
y_vals = f(x_vals)

y_vals_inv = f_inv(y_vals)

# Plot the function f(x) = -log(x)
plt.figure(figsize=(8, 4))
plt.plot(x_vals, y_vals, color='darkorange', label='f(x) = -log(x)')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Function: f(x) = -log(x)')
plt.xlim(0, 1)
plt.ylim(0, 4)
plt.grid(True)
# plt.legend()
plt.show()
```

We see that $f(x) = -\log(x)$ is a strictly monotonically decreasing function on $(0, 1)$ and that all $f(x)$ are positive.

To apply the change of variable formula, we need to find the inverse of $f$:

$$
f^{-1}(y) = \exp(-y)
$$

Let's plot the inverse function $f^{-1}(y) = \exp(-y)$ and the PDF of $Y$:

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt

# Define the function f and its inverse
f = lambda x: -np.log(x)
f_inv = lambda y: np.exp(-y)
x_vals = np.linspace(0.01, 1.0, 500)  # avoid log(0)
y_vals = f(x_vals)

y_vals_inv = f_inv(y_vals)

# Plot the function f(x) = -log(x)
plt.figure(figsize=(8, 4))
# plt.plot(x_vals, y_vals, color='darkorange', label='f(x) = -log(x)')
plt.xlabel('y')
plt.ylabel('f^{-1}(y)')
plt.title(' Inverse Function: $f^{-1}(y) = \\exp(-y)$')
plt.plot(y_vals,y_vals_inv, color='darkblue')
plt.xlim(0, 4)
plt.ylim(0, 1)
plt.grid(True)
# plt.legend()
plt.show()

```

We can now use the change of variable formula to find the PDF of $Y$:

$$
p_Y(y) = p_X(f^{-1}(y)) \cdot \left| \frac{d}{dy} f^{-1}(y) \right|
$$

We know that for $y \in [0, \infty)$, $f^{-1}(y) \in [0, 1]$ and $X \sim \text{Uniform}(0, 1)$, so $p_X(f^{-1}(y)) = 1$ for $y \in [0, \infty)$.

We also know that $\frac{d}{dy} \exp(-y) = -\exp(-y)$.

Thus, we can write:

$$
p_Y(y) = 1 \cdot \left| -\exp(-y) \right| = \exp(-y)
$$

To conclude, we can write the PDF of $Y$ as:

$$
p_Y(y) = \begin{cases}
e^{-y}, & y \geq 0 \\
0, & \text{otherwise}
\end{cases}
$$

We can now plot the PDF of $Y$ and compare it to the PDF of $X$:

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import uniform

# Define the function f and its inverse
f = lambda x: -np.log(x)
f_inv = lambda y: np.exp(-y)
x_vals = np.linspace(0.0001, 1.0, 500)  # avoid log(0)
y_vals = f(x_vals)

# PDF of X ~ Uniform(0,1)
pdf_X = uniform.pdf(x_vals, loc=0, scale=1)

# PDF of Y using change-of-variables
y_range = np.linspace(0.0, 4.0, 500)
pdf_Y = uniform.pdf(f_inv(y_range), loc=0, scale=1) * np.abs(-f_inv(y_range))

# Create the figure again with corrected labels
fig, axs = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)

# 2. Plot the distribution of X
axs[0].plot(x_vals, pdf_X, color='crimson', label='$p_X(x) = 1$ for $x \\in [0,1]$')
axs[0].fill_between(x_vals, pdf_X, alpha=0.2, color='crimson')
axs[0].set_title("1. Distribution of $X \\sim \\mathrm{Uniform}(0,1)$")
axs[0].set_xlabel('$x$')
axs[0].set_ylabel('$p_X(x)$')
axs[0].set_xlim(0, 1)
axs[0].set_ylim(0, 1.05)
axs[0].grid(True)
axs[0].legend(loc='lower left')

# 3. Plot the distribution of Y = f(X)
axs[1].plot(y_range, pdf_Y, color='seagreen', label='$p_Y(y) = \\exp(-y)$ for $y \\geq 0$')
axs[1].fill_between(y_range, pdf_Y, alpha=0.2, color='seagreen')
axs[1].set_title("2. Distribution of $Y = f(X) = -\\log(X)$")
axs[1].set_xlabel('$y$')
axs[1].set_ylabel('$p_Y(y)$')
axs[1].set_xlim(0, 4)
axs[1].set_ylim(0, 1.05)
axs[1].grid(True)
axs[1].legend(loc='lower left')

plt.show()

```

## Sampling by transforming uniform random numbers

The example can be read as a recipe: to draw a sample from the exponential distribution, draw $U$ uniformly from $(0, 1)$ and compute $-\log(U)$. This works for every continuous distribution whose cumulative distribution function (CDF) we can invert.

:::{prf:proposition} Inverse transform sampling
:label: prop-inverse-transform-sampling
:nonumber:

Let $F$ be a CDF that is continuous and strictly increasing on an interval $(a, b)$, with values that range from $0$ to $1$, so that it has an inverse $F^{-1} : (0, 1) \to (a, b)$.

(i) If $U \sim \text{Uniform}(0, 1)$, then $X = F^{-1}(U)$ has the CDF $F$.

(ii) If $X$ has the CDF $F$, then $F(X) \sim \text{Uniform}(0, 1)$.
:::

:::{prf:proof}
(i) Since $F$ is increasing, $F^{-1}(U) \le x$ is equivalent to $U \le F(x)$. A uniform random variable satisfies $\mathbb{P}(U \le u) = u$ for $u \in (0, 1)$, so $\mathbb{P}(X \le x) = \mathbb{P}(U \le F(x)) = F(x)$ for all $x \in (a, b)$.

(ii) For $u \in (0, 1)$, the event $F(X) \le u$ is equivalent to $X \le F^{-1}(u)$, so $\mathbb{P}(F(X) \le u) = F(F^{-1}(u)) = u$.
:::

For the exponential distribution, $F(x) = 1 - e^{-x}$ and $F^{-1}(u) = -\log(1 - u)$. Since $1 - U$ is uniformly distributed as well, this is the recipe from above.

Combining both parts, we can turn any such distribution into any other one. In particular, if $X$ has the CDF $F$ and $\Phi$ denotes the CDF of the standard normal distribution, then

$$
Z = \Phi^{-1}(F(X))
$$

is standard normal. The function $\Phi^{-1} \circ F$ **normalizes** the distribution of $X$, and its inverse $F^{-1} \circ \Phi$ turns standard normal noise into samples of $X$.

The following example does this for a distribution with two modes. We estimate $F$ from a sample by sorting it, which gives the *empirical* CDF.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(0)
n = 5000
x = np.where(rng.uniform(size=n) < 0.35,
             rng.normal(-2.0, 0.5, size=n), rng.normal(1.5, 1.0, size=n))

# empirical CDF: the k-th smallest of n values gets F = (k - 1/2) / n
x_sorted = np.sort(x)
F_sorted = (np.arange(n) + 0.5) / n
# normalize: z = Phi^{-1}(F(x))
z = norm.ppf(np.interp(x, x_sorted, F_sorted))
# generate: x = F^{-1}(Phi(z)) for new noise z
x_new = np.interp(norm.cdf(rng.normal(size=n)), F_sorted, x_sorted)

fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
axs[0].hist(x, bins=60, density=True, alpha=0.7)
axs[0].set_title("data $x$")
axs[1].plot(x_sorted, norm.ppf(F_sorted))
axs[1].set_title(r"the map $z = \Phi^{-1}(F(x))$")
axs[1].set_xlabel("$x$")
axs[1].set_ylabel("$z$")
grid = np.linspace(-4, 4, 200)
axs[2].hist(z, bins=60, density=True, alpha=0.7)
axs[2].plot(grid, norm.pdf(grid), color="k", lw=1.5,
            label="standard normal density")
axs[2].set_title("normalized data $z$")
axs[2].legend(fontsize=8)
axs[3].hist(x_new, bins=60, density=True, alpha=0.7, color="tab:orange")
axs[3].set_title(r"new samples $F^{-1}(\Phi(z))$ from noise $z$")
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

The map is steep where the data are dense and flat in the gap between the two modes: it stretches crowded regions and compresses empty ones until the result is Gaussian.

In one dimension we therefore know how to generate data from noise as soon as we know the CDF. In several dimensions there is no CDF to invert, and the map has to be learned. This is the idea of {doc}`normalizing flows <../chapter_generative/normalizing_flows>`.
