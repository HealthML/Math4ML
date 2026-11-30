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
# Covariance

Covariance is a measure of the linear relationship between two random
variables. We denote the covariance between $X$ and $Y$ as
$\operatorname{Cov}(X, Y)$, and it is defined to be

$$\operatorname{Cov}(X, Y) = \mathbb{E}[(X-\mathbb{E}[X])(Y-\mathbb{E}[Y])]$$

Note that the outer expectation must be taken over the joint
distribution of $X$ and $Y$.

The covariance is positive if $X$ and $Y$ tend to lie on the same side of their respective means at the same time, and negative if they tend to lie on opposite sides.

Again, the linearity of expectation allows us to rewrite this as

$$\operatorname{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$$

To see this, multiply out the product and use that $\mathbb{E}[X]$ and $\mathbb{E}[Y]$ are constants:

$$\begin{aligned}
\operatorname{Cov}(X, Y) &= \mathbb{E}\big[XY - \mathbb{E}[X]\,Y - X\,\mathbb{E}[Y] + \mathbb{E}[X]\mathbb{E}[Y]\big] \\
&= \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y] - \mathbb{E}[X]\mathbb{E}[Y] + \mathbb{E}[X]\mathbb{E}[Y] \\
&= \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y] .
\end{aligned}$$

## Properties of covariance

Comparing these formulas to the ones for variance, it is not hard to see
that $\operatorname{Var}(X) = \operatorname{Cov}(X, X)$.
A useful property of covariance is that of **bilinearity**. Together with a few other rules it allows us to compute with covariances without going back to the definition.

:::{prf:proposition} Properties of covariance
:label: prop-covariance-properties
:nonumber:

Let $X, Y, Z$ and $X_1, \dots, X_n$ be random variables and $\alpha, \beta, a, b, a_1, \dots, a_n$ real numbers. Then

(i) $\operatorname{Cov}(X, X) = \operatorname{Var}(X)$ and $\operatorname{Cov}(X, Y) = \operatorname{Cov}(Y, X)$.

(ii) **Bilinearity**:

$$\begin{aligned}
\operatorname{Cov}(\alpha X + \beta Y, Z) &= \alpha\operatorname{Cov}(X, Z) + \beta\operatorname{Cov}(Y, Z) \\
\operatorname{Cov}(X, \alpha Y + \beta Z) &= \alpha\operatorname{Cov}(X, Y) + \beta\operatorname{Cov}(X, Z)
\end{aligned}$$

(iii) **Constants do not matter**: $\operatorname{Cov}(X + a, Y + b) = \operatorname{Cov}(X, Y)$ and $\operatorname{Cov}(X, a) = 0$.

(iv) **Variance of a sum**:

$$\operatorname{Var}\left(\sum_{i=1}^n a_iX_i\right) = \sum_{i=1}^n\sum_{j=1}^n a_ia_j\operatorname{Cov}(X_i, X_j) .$$

In particular, $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y)$.
:::

:::{prf:proof}
(i) Both statements can be read off from the definition.

(ii) By the linearity of expectation,

$$\begin{aligned}
\operatorname{Cov}(\alpha X + \beta Y, Z) &= \mathbb{E}[(\alpha X + \beta Y)Z] - \mathbb{E}[\alpha X + \beta Y]\,\mathbb{E}[Z] \\
&= \alpha\left(\mathbb{E}[XZ] - \mathbb{E}[X]\mathbb{E}[Z]\right) + \beta\left(\mathbb{E}[YZ] - \mathbb{E}[Y]\mathbb{E}[Z]\right) .
\end{aligned}$$

The second identity follows from the first one by symmetry.

(iii) Adding a constant shifts a random variable and its mean by the same amount, so $(X + a) - \mathbb{E}[X + a] = X - \mathbb{E}[X]$, and the definition gives the same value. A constant $a$ satisfies $a - \mathbb{E}[a] = 0$, hence $\operatorname{Cov}(X, a) = 0$.

(iv) By (i), the variance of the sum is the covariance of the sum with itself. Applying bilinearity to both arguments gives

$$\operatorname{Cov}\left(\sum_{i=1}^n a_iX_i, \sum_{j=1}^n a_jX_j\right) = \sum_{i=1}^n\sum_{j=1}^n a_ia_j\operatorname{Cov}(X_i, X_j) .$$

For two variables with $a_1 = a_2 = 1$ the four terms are $\operatorname{Var}(X)$, $\operatorname{Var}(Y)$ and twice $\operatorname{Cov}(X, Y)$.
:::

Property (iv) explains the rule from the section on variance: the variance of a sum is the sum of the variances exactly if all the covariances between different variables add up to zero, for instance if the variables are pairwise uncorrelated.

### Example: two coin tosses

We return to two tosses of a fair coin with the indicator variables $X_1$ and $X_2$ for heads in the first and second toss, and the total number of heads $S = X_1 + X_2$.
We have seen that $\operatorname{Var}(X_1) = \operatorname{Var}(X_2) = 0.25$ and that $\mathbb{E}[X_1X_2] = \mathbb{E}[X_1]\mathbb{E}[X_2]$, so $\operatorname{Cov}(X_1, X_2) = 0$.

How strongly is the first toss related to the total? By bilinearity,

$$\operatorname{Cov}(X_1, S) = \operatorname{Cov}(X_1, X_1) + \operatorname{Cov}(X_1, X_2) = 0.25 + 0 = 0.25 .$$

The covariance is positive: if the first toss shows heads, the total tends to be larger. The variance of the total follows from (iv),

$$\operatorname{Var}(S) = \operatorname{Var}(X_1) + \operatorname{Var}(X_2) + 2\operatorname{Cov}(X_1, X_2) = 0.25 + 0.25 + 0 = 0.5 .$$

## Correlation

The value of a covariance is hard to interpret, because it depends on the units in which $X$ and $Y$ are measured. If we measure $X$ in centimetres instead of metres, the covariance grows by a factor of 100.
Normalizing the covariance gives the **correlation**:

$$\rho(X, Y) = \frac{\operatorname{Cov}(X, Y)}{\sqrt{\operatorname{Var}(X)\operatorname{Var}(Y)}}$$

It is defined whenever both variances are positive.
Correlation also measures the linear relationship between two variables,
but unlike covariance always lies between $-1$ and $1$.

:::{prf:proposition} Bounds on the correlation
:label: prop-correlation-bounds
:nonumber:

Let $X$ and $Y$ be random variables with positive variances. Then

$$-1 \leq \rho(X, Y) \leq 1 .$$

Moreover, $\rho(X, Y) = 1$ exactly if $Y = aX + b$ with probability one for some $a > 0$ and $b \in \mathbb{R}$, and $\rho(X, Y) = -1$ exactly if this holds for some $a < 0$.
:::

:::{prf:proof}
Let $\sigma_X$ and $\sigma_Y$ denote the standard deviations, and consider the standardized variables

$$\tilde{X} = \frac{X - \mathbb{E}[X]}{\sigma_X}, \qquad \tilde{Y} = \frac{Y - \mathbb{E}[Y]}{\sigma_Y} .$$

Both have mean zero and variance one, and by bilinearity $\operatorname{Cov}(\tilde{X}, \tilde{Y}) = \frac{\operatorname{Cov}(X, Y)}{\sigma_X\sigma_Y} = \rho(X, Y)$.
A variance cannot be negative. Applying the formula for the variance of a sum to $\tilde{X} + \tilde{Y}$ and to $\tilde{X} - \tilde{Y}$ therefore gives

$$0 \leq \operatorname{Var}(\tilde{X} \pm \tilde{Y}) = 1 + 1 \pm 2\rho(X, Y) = 2\,(1 \pm \rho(X, Y)),$$

which shows $-1 \leq \rho(X, Y) \leq 1$.

If $\rho(X, Y) = 1$, then $\operatorname{Var}(\tilde{X} - \tilde{Y}) = 0$. A random variable with variance zero is equal to its mean with probability one, so $\tilde{Y} = \tilde{X}$ with probability one, which means $Y = \mathbb{E}[Y] + \frac{\sigma_Y}{\sigma_X}(X - \mathbb{E}[X])$. This is of the form $aX + b$ with $a > 0$.
Conversely, if $Y = aX + b$ with $a > 0$, then $\operatorname{Cov}(X, Y) = a\operatorname{Var}(X)$ and $\operatorname{Var}(Y) = a^2\operatorname{Var}(X)$, so $\rho(X, Y) = 1$.
The case $\rho(X, Y) = -1$ is analogous with $\tilde{X} + \tilde{Y}$.
:::

The correlation does not change if we change units: $\rho(aX + b, cY + d) = \rho(X, Y)$ for $a, c > 0$.
In the example of the two coin tosses,

$$\rho(X_1, S) = \frac{0.25}{\sqrt{0.25 \cdot 0.5}} = \frac{1}{\sqrt{2}} \approx 0.71 .$$

## Uncorrelated and independent random variables

Two variables are said to be **uncorrelated** if
$\operatorname{Cov}(X, Y) = 0$ because $\operatorname{Cov}(X, Y) = 0$
implies that $\rho(X, Y) = 0$. If two variables are independent, then
they are uncorrelated, but the converse does not hold in general.

:::{prf:proposition} Independent random variables are uncorrelated
:label: prop-independent-uncorrelated
:nonumber:

If $X$ and $Y$ are independent, then $\operatorname{Cov}(X, Y) = 0$.
:::

:::{prf:proof}
For independent random variables, the product rule for expectation gives $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y]$. Hence $\operatorname{Cov}(X, Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y] = 0$.
:::

The following example shows that the converse is false. Let $X$ take the values $-1$, $0$ and $1$ with probability $\frac{1}{3}$ each, and let $Y = X^2$. Then

$$\mathbb{E}[X] = 0, \qquad \mathbb{E}[XY] = \mathbb{E}[X^3] = \tfrac{1}{3}(-1 + 0 + 1) = 0, \qquad\text{so}\qquad \operatorname{Cov}(X, Y) = 0 .$$

But $X$ and $Y$ are as dependent as two variables can be, since $Y$ is a function of $X$. Formally, $\mathbb{P}(X = 0, Y = 0) = \frac{1}{3}$, whereas $\mathbb{P}(X = 0)\,\mathbb{P}(Y = 0) = \frac{1}{9}$.

Covariance and correlation only detect the *linear* part of a relationship. The following plot shows samples from five pairs of random variables. In the first four panels the points scatter around a line, more tightly the closer the correlation is to $\pm 1$. In the last panel $Y$ is completely determined by $X$, but the correlation is close to zero.

```{code-cell} ipython3
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
n = 500
x = rng.normal(size=n)
z = rng.normal(size=n)

# y = rho * x + sqrt(1 - rho^2) * z has variance 1
# and correlation rho with x
panels = [(rf"$\rho = {rho}$", x, rho * x + np.sqrt(1 - rho**2) * z)
          for rho in [0.9, 0.5, 0.0, -0.8]]
u = rng.uniform(-1.5, 1.5, size=n)
panels.append((r"$Y = X^2$", u, u**2))

fig, axs = plt.subplots(1, 5, figsize=(17, 3.6))
for ax, (title, a, b) in zip(axs, panels):
    ax.scatter(a, b, s=6, alpha=0.5)
    r = np.corrcoef(a, b)[0, 1]
    ax.set_title(f"{title}\nsample correlation {r:.2f}")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

## Estimating covariance and correlation from data

In practice we do not know the distribution of $X$ and $Y$, but we have $n$ observed pairs $(x_1, y_1), \dots, (x_n, y_n)$.
Replacing the expectations by averages over the data gives the **sample covariance** and the **sample correlation**

$$s_{xy} = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y}), \qquad r_{xy} = \frac{s_{xy}}{\sqrt{s_{xx}\,s_{yy}}},$$

where $\bar{x}$ and $\bar{y}$ are the sample means, and $s_{xx}$ and $s_{yy}$ are the sample variances.
Dividing by $n - 1$ instead of $n$ compensates for the fact that the deviations are measured from the sample means and not from the unknown true means. For large $n$ the difference is negligible.

In NumPy, `np.cov` and `np.corrcoef` compute these quantities. Both return a $2 \times 2$ matrix that contains the variances (or ones) on the diagonal and the covariance (or correlation) off the diagonal.
Be aware that `np.cov` divides by $n - 1$ by default, whereas `np.var` and `np.std` divide by $n$ unless you pass `ddof=1`.

```{code-cell} ipython3
rng = np.random.default_rng(1)
n = 200
x = rng.normal(loc=2.0, scale=1.5, size=n)
y = 1.0 + 0.8 * x + rng.normal(scale=1.0, size=n)

x_bar, y_bar = x.mean(), y.mean()
s_xy = np.sum((x - x_bar) * (y - y_bar)) / (n - 1)
s_xx = np.sum((x - x_bar)**2) / (n - 1)
s_yy = np.sum((y - y_bar)**2) / (n - 1)
r_xy = s_xy / np.sqrt(s_xx * s_yy)

print(f"sample covariance  : {s_xy:.4f}    "
      f"np.cov      : {np.cov(x, y)[0, 1]:.4f}")
print(f"sample correlation : {r_xy:.4f}    "
      f"np.corrcoef : {np.corrcoef(x, y)[0, 1]:.4f}")
```

## Covariance and linear regression

Covariance is closely tied to the regression problems of the earlier chapters.
Suppose we want to predict $Y$ from $X$ with a linear function $a + bX$, and we measure the quality of the prediction by the expected squared error $\mathbb{E}[(Y - a - bX)^2]$.

For a fixed slope $b$, let $Z = Y - bX$. For every random variable $Z$ and every number $a$ we have $\mathbb{E}[(Z - a)^2] = \operatorname{Var}(Z) + (\mathbb{E}[Z] - a)^2$, so the best intercept is $a = \mathbb{E}[Z] = \mathbb{E}[Y] - b\,\mathbb{E}[X]$, and the remaining error is

$$\operatorname{Var}(Y - bX) = \operatorname{Var}(Y) - 2b\operatorname{Cov}(X, Y) + b^2\operatorname{Var}(X) .$$

This is a quadratic function of $b$. Setting its derivative to zero gives the optimal slope and intercept

$$b^* = \frac{\operatorname{Cov}(X, Y)}{\operatorname{Var}(X)}, \qquad a^* = \mathbb{E}[Y] - b^*\,\mathbb{E}[X],$$

and inserting $b^*$ gives the smallest possible error

$$\mathbb{E}[(Y - a^* - b^*X)^2] = \operatorname{Var}(Y) - \frac{\operatorname{Cov}(X, Y)^2}{\operatorname{Var}(X)} = \operatorname{Var}(Y)\left(1 - \rho(X, Y)^2\right) .$$

This gives the correlation a precise meaning: $\rho(X, Y)^2$ is the fraction of the variance of $Y$ that the best linear function of $X$ explains.
If we replace variances and covariances by their sample versions, $b^*$ and $a^*$ become the least-squares estimates of slope and intercept in a linear regression with a single feature.

```{code-cell} ipython3
slope, intercept = np.polyfit(x, y, deg=1)     # least-squares fit of a line
residuals = y - (intercept + slope * x)
explained = 1 - residuals.var() / y.var()

b_star = s_xy / s_xx                           # the formulas from above
a_star = y_bar - b_star * x_bar

print(f"least-squares slope     : {slope:.4f}    "
      f"b* = s_xy / s_xx      : {b_star:.4f}")
print(f"least-squares intercept : {intercept:.4f}    "
      f"a* = y_bar - b* x_bar : {a_star:.4f}")
print(f"explained variance      : {explained:.4f}    "
      f"r_xy^2                : {r_xy**2:.4f}")
```

So far we have looked at two random variables. In the next section we collect the covariances between all pairs of components of a random vector in a matrix.
