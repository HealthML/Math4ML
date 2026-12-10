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
# Monte Carlo estimation and stochastic gradients

Most quantities that we care about in probabilistic machine learning are expectations: the expected loss of a model, the average log-likelihood of a data set, and the gradients of both. We can rarely compute them exactly, because they are integrals in many dimensions or sums over very large data sets. What we usually can do is draw samples.

**Monte Carlo estimation** replaces an expectation by an average over samples. This section explains why that works, how accurate it is, and three ways in which we will use it: stochastic gradients, gradients of expectations whose distribution depends on the parameters, and the estimation of a trace.

## The Monte Carlo estimator

Let $X$ be a random variable or random vector, and suppose we want to know

$$
\mu = \mathbb{E}[g(X)]
$$

for some function $g$. We draw independent samples $X_1, \dots, X_N$ from the distribution of $X$ and use the average

$$
\hat{\mu}_N = \frac{1}{N}\sum_{i=1}^N g(X_i) .
$$

By the rule for the {prf:ref}`expected value of a function <prop-lotus>`, we do not need to know the distribution of $g(X)$ for this. Note that $\hat{\mu}_N$ is itself a random variable: another set of samples gives another value.

:::{prf:proposition} Mean and variance of the Monte Carlo estimator
:label: prop-monte-carlo-estimator
:nonumber:

Let $X_1, \dots, X_N$ be independent and distributed like $X$, and let $\sigma^2 = \operatorname{Var}(g(X))$ be finite. Then

$$
\mathbb{E}[\hat{\mu}_N] = \mu \qquad\text{and}\qquad \operatorname{Var}(\hat{\mu}_N) = \frac{\sigma^2}{N} .
$$
:::

:::{prf:proof}
The first statement is the linearity of expectation. For the second one, constants leave a variance squared, and the {prf:ref}`variance of a sum <prop-covariance-properties>` of independent random variables is the sum of the variances: $\operatorname{Var}(\hat{\mu}_N) = \frac{1}{N^2}\cdot N\sigma^2$.
:::

An estimator whose expected value is the quantity that we want is called **unbiased**. The typical error of $\hat{\mu}_N$ is its standard deviation $\sigma / \sqrt{N}$: to gain one more digit of accuracy, we need a hundred times as many samples.

This rate is slow, but it does not depend on the dimension of $X$. A grid with $m$ points along each of $n$ axes needs $m^n$ evaluations of $g$, which is out of reach already for moderate $n$. This is why sampling is the standard tool for expectations in high dimensions.

## Why it works: the law of large numbers

That the average converges to the expected value follows from two simple inequalities.

:::{prf:proposition} Markov's and Chebyshev's inequality
:label: prop-markov-chebyshev
:nonumber:

(i) Let $Y$ be a nonnegative random variable and $a > 0$. Then $\mathbb{P}(Y \geq a) \leq \frac{\mathbb{E}[Y]}{a}$.

(ii) Let $Y$ be a random variable with mean $\mu$ and variance $\sigma^2$, and let $\epsilon > 0$. Then $\mathbb{P}(|Y - \mu| \geq \epsilon) \leq \frac{\sigma^2}{\epsilon^2}$.
:::

:::{prf:proof}
(i) Let $\mathbb{1}\{Y \geq a\}$ be the random variable that is one if $Y \geq a$ and zero otherwise. Then $a\,\mathbb{1}\{Y \geq a\} \leq Y$ in both cases, because $Y$ is nonnegative. Taking expectations on both sides gives $a\,\mathbb{P}(Y \geq a) \leq \mathbb{E}[Y]$.

(ii) The event $|Y - \mu| \geq \epsilon$ is the same as $(Y - \mu)^2 \geq \epsilon^2$. Applying (i) to the nonnegative random variable $(Y - \mu)^2$, whose expected value is $\sigma^2$, gives the claim.
:::

:::{prf:theorem} Weak law of large numbers
:label: thm-weak-law-of-large-numbers
:nonumber:

Let $X_1, X_2, \dots$ be independent and distributed like $X$, with $\mu = \mathbb{E}[g(X)]$ and finite variance $\sigma^2 = \operatorname{Var}(g(X))$. Then for every $\epsilon > 0$

$$
\mathbb{P}\big(|\hat{\mu}_N - \mu| \geq \epsilon\big) \leq \frac{\sigma^2}{N\epsilon^2} \;\longrightarrow\; 0 \qquad (N \to \infty) .
$$
:::

:::{prf:proof}
Apply Chebyshev's inequality to $\hat{\mu}_N$, which has mean $\mu$ and variance $\frac{\sigma^2}{N}$.
:::

The law of large numbers says that large errors become unlikely. The **central limit theorem**, which we state without proof, describes the shape of the error: for large $N$, the distribution of $\hat{\mu}_N$ is approximately Gaussian with mean $\mu$ and variance $\frac{\sigma^2}{N}$, whatever the distribution of $g(X)$ is. This gives error bars. If $\hat{\sigma}$ is the standard deviation of the samples $g(X_i)$, the interval $\hat{\mu}_N \pm 2\hat{\sigma}/\sqrt{N}$ contains $\mu$ in about 95% of all cases.

The plot shows both results for an exponentially distributed $X$ and $g(x) = x$, where $\mu = 1$ and $\sigma = 1$. On the left, five estimates settle down as $N$ grows, inside a band of two standard deviations. On the right, the distribution of the standardized error $\sqrt{N}(\hat{\mu}_N - \mu)/\sigma$ over many repetitions is still skewed for $N = 5$ and close to the standard normal density for $N = 100$.

```{code-cell} ipython3
:tags: [hide-input]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

rng = np.random.default_rng(0)
N_max = 10_000
n_grid = np.arange(1, N_max + 1)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
for _ in range(5):
    samples = rng.exponential(size=N_max)
    axs[0].plot(n_grid, np.cumsum(samples) / n_grid, lw=1)
band = 2 / np.sqrt(n_grid)
axs[0].fill_between(n_grid, 1 - band, 1 + band, color="gray", alpha=0.2,
                    label=r"$\mu \pm 2\sigma/\sqrt{N}$")
axs[0].axhline(1.0, color="k", lw=0.8)
axs[0].set_xscale("log")
axs[0].set_ylim(0, 2)
axs[0].set_xlabel("number of samples $N$")
axs[0].set_ylabel(r"estimate $\hat{\mu}_N$")
axs[0].set_title("five runs of the Monte Carlo estimator")
axs[0].legend()

grid = np.linspace(-4, 4, 200)
for N, color in [(5, "tab:orange"), (100, "tab:blue")]:
    means = rng.exponential(size=(20_000, N)).mean(axis=1)
    axs[1].hist(np.sqrt(N) * (means - 1.0), bins=80, range=(-4, 4),
                density=True, histtype="step", lw=1.6, color=color,
                label=f"$N = {N}$")
axs[1].plot(grid, norm.pdf(grid), color="k", lw=1.2,
            label="standard normal density")
axs[1].set_xlabel(r"standardized error $\sqrt{N}(\hat{\mu}_N-\mu)/\sigma$")
axs[1].set_title("distribution of the error over 20,000 repetitions")
axs[1].legend()
for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

## Stochastic gradients

The training loss of a model is an average over $n$ training examples. We can read it as an expectation over a random index $I$ that takes each value in $\{1, \dots, n\}$ with probability $\frac{1}{n}$:

$$
L(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i=1}^n \ell_i(\boldsymbol{\theta}) = \mathbb{E}_I[\ell_I(\boldsymbol{\theta})], \qquad \nabla L(\boldsymbol{\theta}) = \mathbb{E}_I[\nabla\ell_I(\boldsymbol{\theta})] .
$$

The minibatch gradient from the section on {doc}`automatic differentiation <../chapter_calculus/automatic_differentiation>`, with a batch $B$ of independently drawn indices,

$$
\mathbf{g}_B = \frac{1}{|B|}\sum_{i \in B} \nabla\ell_i(\boldsymbol{\theta}),
$$

is the Monte Carlo estimator of this expectation with $N = |B|$ samples. The proposition above, applied to each component, makes the statements of that section precise: the minibatch gradient is unbiased, and its variance is proportional to $\frac{1}{|B|}$.

Stochastic gradient descent thus follows the true gradient on average, with a noise level that we control through the batch size. Quadrupling the batch size halves the noise and quadruples the cost of a step. Many cheap, noisy steps are usually the better deal. With step sizes that decrease at a suitable rate, stochastic gradient descent converges, under mild conditions, for the convex problems of the chapter on {doc}`convexity <../chapter_convexity/convex_functions>`.

The following experiment computes minibatch gradients of a least-squares problem at a fixed parameter vector and measures how far they scatter around the full gradient.

```{code-cell} ipython3
:tags: [hide-input]

rng = np.random.default_rng(1)
n, d = 10_000, 5
X = rng.normal(size=(n, d))
y = X @ rng.normal(size=d) + 0.5 * rng.normal(size=n)
w = np.zeros(d)

# the gradient of 0.5 (y_i - x_i^T w)^2 for every i
per_example = -(y - X @ w)[:, None] * X
full_gradient = per_example.mean(axis=0)

batch_sizes = [1, 4, 16, 64, 256, 1024]
spread = []
for b in batch_sizes:
    # 2000 minibatches of size b, drawn with replacement
    batches = rng.integers(0, n, size=(2000, b))
    g = per_example[batches].mean(axis=1)
    spread.append(np.mean(np.sum((g - full_gradient)**2, axis=1)))

plt.figure(figsize=(6, 4))
plt.loglog(batch_sizes, spread, "o-", label="measured")
plt.loglog(batch_sizes, spread[0] / np.array(batch_sizes), "k--", lw=1,
           label=r"proportional to $1/|B|$")
plt.xlabel("batch size $|B|$")
plt.ylabel(r"mean of $\|\mathbf{g}_B - \nabla L\|_2^2$")
plt.title("noise of the minibatch gradient")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.show()
```

## Gradients of expectations

Sometimes it is the *distribution* that depends on the parameters:

$$
F(\boldsymbol{\theta}) = \mathbb{E}_{X \sim p_{\boldsymbol{\theta}}}[g(X)] .
$$

An example is a Gaussian $p_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ with $\boldsymbol{\theta} = (\mu, \sigma)$. We can estimate $F(\boldsymbol{\theta})$ by sampling, but how do we estimate its gradient? The samples themselves depend on $\boldsymbol{\theta}$.

The solution is to move the parameters from the distribution into the function. Suppose we can generate a sample of $p_{\boldsymbol{\theta}}$ by applying a differentiable function $h_{\boldsymbol{\theta}}$ to noise $\varepsilon$ whose distribution does not depend on $\boldsymbol{\theta}$. For the Gaussian this is $X = \mu + \sigma\varepsilon$ with standard normal $\varepsilon$, the recipe from the section on {doc}`random vectors <random_vectors>`. Then

$$
\begin{aligned}
F(\boldsymbol{\theta}) &= \mathbb{E}_{\varepsilon}\big[g(h_{\boldsymbol{\theta}}(\varepsilon))\big], \\
\nabla F(\boldsymbol{\theta}) &= \mathbb{E}_{\varepsilon}\big[\nabla_{\boldsymbol{\theta}}\,g(h_{\boldsymbol{\theta}}(\varepsilon))\big] \approx \frac{1}{N}\sum_{i=1}^N \nabla_{\boldsymbol{\theta}}\,g(h_{\boldsymbol{\theta}}(\varepsilon_i)) .
\end{aligned}
$$

The expectation is now over a fixed distribution, and we have exchanged it with the gradient, which is allowed if $g$ and $h$ are sufficiently smooth. Each term of the average is an ordinary gradient that automatic differentiation computes by going backwards through $g$ and through the sampling step $h$. This is called the **pathwise** gradient estimator, or the **reparameterization trick**.

In the Gaussian example with $g(x) = x^2$ we know the answer: $F(\mu, \sigma) = \mu^2 + \sigma^2$, so the gradient is $(2\mu, 2\sigma)$.

```{code-cell} ipython3
import torch

torch.manual_seed(0)
mu = torch.tensor(1.5, requires_grad=True)
sigma = torch.tensor(0.5, requires_grad=True)

# noise that does not depend on the parameters
eps = torch.randn(10_000)
# samples of N(mu, sigma^2), as a function of mu and sigma
x = mu + sigma * eps
# Monte Carlo estimate of F(mu, sigma)
estimate = torch.mean(x**2)
estimate.backward()

exact = 1.5**2 + 0.5**2
print(f"F          estimate {estimate.item():.3f}    exact {exact:.3f}")
print(f"dF/dmu     estimate {mu.grad.item():.3f}    exact {2 * 1.5:.3f}")
print(f"dF/dsigma  estimate {sigma.grad.item():.3f}    exact {2 * 0.5:.3f}")
```

We will use this estimator to train models in which a sampling step sits in the middle of the computation, in the section on {doc}`variational inference <../chapter_generative/variational_inference>`.

## Estimating a trace

Our last application looks unrelated at first.

:::{prf:proposition} Hutchinson's trace estimator
:label: prop-hutchinson
:nonumber:

Let $\mathbf{A} \in \mathbb{R}^{n \times n}$, and let $\boldsymbol{\varepsilon}$ be a random vector in $\mathbb{R}^n$ with $\mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^{\!\top\!}] = \mathbf{I}$, for example a standard normal vector. Then

$$
\mathbb{E}\big[\boldsymbol{\varepsilon}^{\!\top\!}\mathbf{A}\boldsymbol{\varepsilon}\big] = \operatorname{tr}(\mathbf{A}) .
$$
:::

:::{prf:proof}
A scalar is its own trace, and the trace is invariant under cyclic permutations: $\boldsymbol{\varepsilon}^{\!\top\!}\mathbf{A}\boldsymbol{\varepsilon} = \operatorname{tr}(\mathbf{A}\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^{\!\top\!})$. Trace and expectation are both linear, so $\mathbb{E}[\operatorname{tr}(\mathbf{A}\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^{\!\top\!})] = \operatorname{tr}(\mathbf{A}\,\mathbb{E}[\boldsymbol{\varepsilon}\boldsymbol{\varepsilon}^{\!\top\!}]) = \operatorname{tr}(\mathbf{A})$.
:::

Averaging $\boldsymbol{\varepsilon}_i^{\!\top\!}\mathbf{A}\boldsymbol{\varepsilon}_i$ over a few random vectors therefore estimates the trace, and each term needs only the product of $\mathbf{A}$ with a vector. This matters when $\mathbf{A}$ is the Jacobian of a network. Computing its trace exactly requires the diagonal of the Jacobian and hence $n$ passes of automatic differentiation, whereas a product of the Jacobian with a vector costs a single pass. We will need exactly this in the section on {doc}`continuous-time flows <../chapter_generative/flow_matching>`.

```{code-cell} ipython3
rng = np.random.default_rng(2)
n = 500
A = rng.normal(size=(n, n)) / np.sqrt(n) + np.eye(n)

print(f"exact trace: {np.trace(A):.2f}")
for N in [10, 100, 1000]:
    eps = rng.normal(size=(N, n))
    values = np.sum(eps * (eps @ A.T), axis=1)   # eps_i^T A eps_i for all i
    error = values.std() / np.sqrt(N)
    print(f"{N:5d} random vectors: {values.mean():7.2f} +- {error:.2f}")
```

## Summary

* An average over $N$ independent samples is an unbiased estimate of an expectation. Its standard deviation is $\sigma / \sqrt{N}$, independently of the dimension.
* The law of large numbers guarantees convergence, and the central limit theorem provides error bars.
* A minibatch gradient is a Monte Carlo estimate of the gradient of the training loss.
* If a sample can be written as a differentiable function of the parameters and of fixed noise, we can differentiate through the sampling step.
* The trace of a matrix can be estimated from a few products of the matrix with random vectors.

**Further reading.** L. Bottou, F. E. Curtis and J. Nocedal, *Optimization methods for large-scale machine learning*, SIAM Review 60, 2018, for the theory of stochastic gradient descent. S. Mohamed, M. Rosca, M. Figurnov and A. Mnih, *Monte Carlo gradient estimation in machine learning*, Journal of Machine Learning Research 21, 2020, for gradients of expectations.
