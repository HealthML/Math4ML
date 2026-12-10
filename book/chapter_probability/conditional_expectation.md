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
# Conditional expectation

The conditional distribution $p(Y \mid X = x)$ describes what we know about $Y$ once we have observed that $X$ takes the value $x$. Its mean is the **conditional expectation**. It answers the basic question of prediction: which value of $Y$ should we predict when we see $X = x$?

## Definition

For continuous random variables with conditional density $p(y \mid x)$, the conditional expectation of $Y$ given $X = x$ is

$$
\mathbb{E}[Y \mid X = x] = \int_{-\infty}^\infty y\,p(y \mid x)\operatorname{d}{y} ,
$$

and for discrete random variables the integral is replaced by a sum. More generally, $\mathbb{E}[g(X, Y) \mid X = x] = \int g(x, y)\,p(y \mid x)\operatorname{d}{y}$.

The conditional expectation is a number for every $x$, that is, a *function* of $x$. We denote it by

$$
m(x) = \mathbb{E}[Y \mid X = x]
$$

and call it the **regression function**. Inserting the random variable $X$ gives a new random variable $m(X)$, which is written $\mathbb{E}[Y \mid X]$.

In the example of the {doc}`coding bootcamp <joint_distributions>`, where $X$ is the experience level and $Y$ the number of completed projects, dividing each row of the joint table by its sum gives $p(Y \mid X = 1) = (0.25, 0.25, 0.5)$ and $p(Y \mid X = 2) = (\frac{1}{6}, \frac{1}{3}, \frac{1}{2})$. Hence

$$
\begin{aligned}
\mathbb{E}[Y \mid X = 1] &= 0 \cdot 0.25 + 1 \cdot 0.25 + 2 \cdot 0.5 = 1.25, \\
\mathbb{E}[Y \mid X = 2] &= 0 \cdot \tfrac{1}{6} + 1 \cdot \tfrac{1}{3} + 2 \cdot \tfrac{1}{2} = \tfrac{4}{3} .
\end{aligned}
$$

## Two rules

:::{prf:proposition} Tower property and taking out what is known
:label: prop-conditional-expectation-rules
:nonumber:

Let $X$ and $Y$ be random variables and $g$ a function. Then

(i) $\mathbb{E}\big[\mathbb{E}[Y \mid X]\big] = \mathbb{E}[Y]$,

(ii) $\mathbb{E}[g(X)\,Y \mid X] = g(X)\,\mathbb{E}[Y \mid X]$,

provided that the expectations exist.
:::

:::{prf:proof}
We give the proof for continuous random variables with joint density $p(x, y) = p(y \mid x)\,p(x)$.

(i) By the rule for the {prf:ref}`expected value of a function <prop-lotus>`,

$$
\begin{aligned}
\mathbb{E}[m(X)] = \int m(x)\,p(x)\operatorname{d}{x} &= \int\!\!\int y\,p(y \mid x)\,p(x)\operatorname{d}{y}\operatorname{d}{x} \\
&= \int\!\!\int y\,p(x, y)\operatorname{d}{y}\operatorname{d}{x} = \mathbb{E}[Y] .
\end{aligned}
$$

(ii) Given $X = x$, the factor $g(x)$ is a constant: $\int g(x)\,y\,p(y \mid x)\operatorname{d}{y} = g(x)\,m(x)$.
:::

The first rule is called the **tower property** or the law of total expectation: we may compute an expectation in two stages, first given $X$, then averaging over $X$. In the bootcamp, $\mathbb{E}[Y] = 0.4 \cdot 1.25 + 0.6 \cdot \frac{4}{3} = 1.3$, which agrees with the direct computation $0 \cdot 0.2 + 1 \cdot 0.3 + 2 \cdot 0.5 = 1.3$ from the marginal distribution of $Y$.

## The best predictor

Suppose we want to predict $Y$ from $X$ by some function $f(X)$, and we measure the quality of the prediction by the mean squared error $\mathbb{E}[(Y - f(X))^2]$. In the section on {doc}`covariance <covariance>` we found the best *linear* function. Which function is the best among *all* functions?

:::{prf:theorem} The conditional expectation is the best predictor
:label: thm-best-predictor
:nonumber:

Let $\mathbb{E}[Y^2] < \infty$ and $m(x) = \mathbb{E}[Y \mid X = x]$. Then for every function $f$ with $\mathbb{E}[f(X)^2] < \infty$

$$
\mathbb{E}\big[(Y - f(X))^2\big] = \mathbb{E}\big[(Y - m(X))^2\big] + \mathbb{E}\big[(m(X) - f(X))^2\big] .
$$

In particular, the mean squared error is smallest for $f = m$.
:::

:::{prf:proof}
Let $h(X) = m(X) - f(X)$. We split the error into two parts, $Y - f(X) = (Y - m(X)) + h(X)$, and multiply out:

$$
\mathbb{E}\big[(Y - f(X))^2\big] = \mathbb{E}\big[(Y - m(X))^2\big] + 2\,\mathbb{E}\big[(Y - m(X))\,h(X)\big] + \mathbb{E}\big[h(X)^2\big] .
$$

The mixed term vanishes. By the tower property and by taking out the factor $h(X)$,

$$
\begin{aligned}
\mathbb{E}\big[(Y - m(X))\,h(X)\big] &= \mathbb{E}\Big[h(X)\,\mathbb{E}\big[Y - m(X) \mid X\big]\Big] \\
&= \mathbb{E}\big[h(X)\,(m(X) - m(X))\big] = 0 .
\end{aligned}
$$
:::

The theorem deserves a close look.

**What cannot be predicted.** The first term does not depend on $f$. It is the part of $Y$ that $X$ does not determine, and no predictor can remove it. The second term is the mean squared distance between $f$ and the regression function.

**Geometry.** The proof is the {prf:ref}`Pythagorean theorem <thm-pythagorean-teorem>` in a space whose vectors are random variables and whose inner product is $\langle U, V \rangle = \mathbb{E}[UV]$, the {doc}`inner product of functions <../chapter_spaces/inner_product_spaces>` weighted with a density. The error $Y - m(X)$ is orthogonal to every function of $X$. So $m(X)$ is the orthogonal projection of $Y$ onto the subspace of all functions of $X$. This is the picture of {doc}`least squares <../chapter_decompositions/orthogonal_projections>`, with a space of functions in place of the column space of a matrix.

**Learning.** If we fit a flexible model to data by minimizing the squared error, we are approximating the regression function, whether we intend to or not. The same holds for a vector-valued $Y$ and the squared Euclidean norm, since the theorem applies to each component. We will use this in the section on {doc}`flow matching <../chapter_generative/flow_matching>`, where a network is trained by least squares on a random target, and the theorem tells us which function it learns.

The following experiment illustrates the theorem. We draw pairs with $Y = \sin(2X) + \frac{1}{2}X + \varepsilon$, where the noise $\varepsilon$ is independent of $X$ and has standard deviation $0.4$, so that $m(x) = \sin(2x) + \frac{1}{2}x$. We compare the regression function with the best linear function and with a polynomial of degree nine fitted by least squares.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
m = lambda x: np.sin(2 * x) + 0.5 * x
noise_sd = 0.4

def draw(n):
    x = rng.uniform(-2, 2, size=n)
    return x, m(x) + noise_sd * rng.normal(size=n)

x_train, y_train = draw(2000)
linear = np.poly1d(np.polyfit(x_train, y_train, deg=1))
flexible = np.poly1d(np.polyfit(x_train, y_train, deg=9))

grid = np.linspace(-2, 2, 400)
plt.figure(figsize=(9, 4.5))
plt.scatter(x_train[:600], y_train[:600], s=5, alpha=0.3, color="gray",
            label="data")
plt.plot(grid, m(grid), color="k", lw=2.5,
         label=r"regression function $m(x)$")
plt.plot(grid, linear(grid), color="tab:red", lw=1.8,
         label="best linear function")
plt.plot(grid, flexible(grid), color="tab:blue", lw=1.8, ls="--",
         label="polynomial of degree 9")
plt.xlabel("$x$")
plt.ylabel("$y$")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

x_test, y_test = draw(1_000_000)
print("predictor f            E(Y - f)^2    E(Y - m)^2 + E(m - f)^2")
predictors = [("regression function", m), ("linear function", linear),
              ("polynomial, degree 9", flexible)]
for name, f in predictors:
    error = np.mean((y_test - f(x_test))**2)
    noise = np.mean((y_test - m(x_test))**2)
    distance = np.mean((m(x_test) - f(x_test))**2)
    print(f"{name:22s} {error:10.4f}    {noise + distance:10.4f}")
```

The error of the regression function is the variance of the noise, $0.4^2 = 0.16$. The flexible model comes close to it. The linear function cannot follow the regression function. Its additional error is its mean squared distance from $m$: the two columns agree up to the random error of the test sample.

For some distributions the regression function is linear, and the best linear predictor is the best predictor overall. The most important example is the {doc}`Gaussian distribution <gaussian>`, whose conditional mean is a linear function of the variables that we condition on.
