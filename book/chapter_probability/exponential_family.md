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
# The Exponential Family and Conjugate Priors

Many common distributions (Gaussian, Bernoulli, Poisson, etc.) belong to the **exponential family**, which has a convenient structure for Bayesian analysis. 
What we derive once for the family holds for all of its members: maximum likelihood estimation reduces to matching averages, the log-likelihood is concave, and Bayesian updating can be done in closed form.

## Definition

A probability distribution belongs to the exponential family if its p.m.f. or p.d.f. can be written in the form:

$$
p(x \mid \boldsymbol{\eta}) = h(x) \exp\left( \boldsymbol{\eta}^\top T(x) - A(\boldsymbol{\eta}) \right)
$$

Where:

* $\boldsymbol{\eta} \in \mathbb{R}^k$: the **natural (canonical) parameters**
* $T(x) \in \mathbb{R}^k$: the **sufficient statistics**, a vector of functions of the observation $x$
* $h(x) \geq 0$: the **base measure**, which does not depend on the parameters
* $A(\boldsymbol{\eta})$: the **log-partition function** (normalizer)

The observation $x$ can be a number or a vector, discrete or continuous.
The log-partition function is determined by the other three ingredients, because the distribution has to sum or integrate to one:

$$
A(\boldsymbol{\eta}) = \log \int h(x) \exp\left( \boldsymbol{\eta}^\top T(x) \right) \mathrm{d}x ,
$$

with a sum in place of the integral for discrete $x$. The family consists of the distributions for all $\boldsymbol{\eta}$ for which this integral is finite.

Distributions are usually introduced with other parameters $\boldsymbol{\theta}$, such as a probability or a mean and a variance. In this case the natural parameters are a function $\boldsymbol{\eta}(\boldsymbol{\theta})$ of the usual ones, and we write

$$
p(x \mid \boldsymbol{\theta}) = h(x) \exp\left( \boldsymbol{\eta}(\boldsymbol{\theta})^\top T(x) - A(\boldsymbol{\theta}) \right) .
$$

## Examples

**Bernoulli distribution.** A coin that shows heads ($x = 1$) with probability $\theta$ and tails ($x = 0$) otherwise has the p.m.f.

$$
p(x \mid \theta) = \theta^x (1-\theta)^{1-x} = \exp\left( x \log\frac{\theta}{1-\theta} + \log(1-\theta) \right) .
$$

Comparing with the definition, we read off

$$
\eta = \log\frac{\theta}{1-\theta}, \quad T(x) = x, \quad A(\eta) = -\log(1-\theta) = \log(1 + e^{\eta}), \quad h(x) = 1 .
$$

The natural parameter is the logarithm of the odds. Solving for $\theta$ gives $\theta = \frac{1}{1 + e^{-\eta}}$, the logistic sigmoid function. This is the reason why the sigmoid appears in logistic regression and in the output layer of neural networks for binary classification.

**Poisson distribution.** The number of events in a fixed time interval is often modelled by the Poisson distribution with rate $\lambda > 0$,

$$
p(x \mid \lambda) = \frac{\lambda^x e^{-\lambda}}{x!} = \frac{1}{x!} \exp\left( x \log\lambda - \lambda \right), \qquad x \in \{0, 1, 2, \dots\},
$$

so that $\eta = \log\lambda$, $T(x) = x$, $A(\eta) = \lambda = e^{\eta}$ and $h(x) = \frac{1}{x!}$.

**Gaussian distribution.** Multiplying out the square in the exponent of the univariate Gaussian density gives

$$
\begin{aligned}
p(x \mid \mu, \sigma^2) &= \frac{1}{\sqrt{2\pi\sigma^2}} \exp\left( -\frac{(x-\mu)^2}{2\sigma^2} \right) \\
&= \frac{1}{\sqrt{2\pi}} \exp\left( \frac{\mu}{\sigma^2}\,x - \frac{1}{2\sigma^2}\,x^2 - \frac{\mu^2}{2\sigma^2} - \frac{1}{2}\log\sigma^2 \right) .
\end{aligned}
$$

This is an exponential family with two natural parameters and two sufficient statistics:

$$
\begin{gathered}
\boldsymbol{\eta} = \begin{bmatrix} \mu / \sigma^2 \\ -1/(2\sigma^2) \end{bmatrix}, \qquad
T(x) = \begin{bmatrix} x \\ x^2 \end{bmatrix}, \qquad
h(x) = \frac{1}{\sqrt{2\pi}}, \\[1ex]
A(\boldsymbol{\eta}) = \frac{\mu^2}{2\sigma^2} + \frac{1}{2}\log\sigma^2 = -\frac{\eta_1^2}{4\eta_2} - \frac{1}{2}\log(-2\eta_2) .
\end{gathered}
$$

If the variance is known and only the mean is a parameter, the term with $x^2$ becomes part of the base measure, and a single natural parameter $\eta = \mu/\sigma^2$ with $T(x) = x$ remains.

The following table summarizes these and a few more examples.

| Distribution | $\boldsymbol{\eta}$ | $T(x)$ | $A(\boldsymbol{\eta})$ | $h(x)$ |
| :--- | :--- | :--- | :--- | :--- |
| Bernoulli with probability $\theta$ | $\log\frac{\theta}{1-\theta}$ | $x$ | $\log(1 + e^{\eta})$ | $1$ |
| Poisson with rate $\lambda$ | $\log\lambda$ | $x$ | $e^{\eta}$ | $\frac{1}{x!}$ |
| Exponential with rate $\lambda$ | $-\lambda$ | $x$ | $-\log(-\eta)$ | $1$ for $x \geq 0$ |
| Gaussian with mean $\mu$, where $\sigma^2$ is known | $\frac{\mu}{\sigma^2}$ | $x$ | $\frac{\sigma^2\eta^2}{2}$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-x^2/(2\sigma^2)}$ |
| Gaussian with mean $\mu$ and variance $\sigma^2$ | $\left(\frac{\mu}{\sigma^2}, -\frac{1}{2\sigma^2}\right)$ | $(x, x^2)$ | $-\frac{\eta_1^2}{4\eta_2} - \frac{1}{2}\log(-2\eta_2)$ | $\frac{1}{\sqrt{2\pi}}$ |

Not every distribution belongs to the exponential family. For example, the uniform distribution on $[0, \theta]$ does not, because the set of possible values of $x$ depends on the parameter, and neither do mixtures of Gaussians.

## The log-partition function generates the moments

The log-partition function is more than a normalization constant: its derivatives are the mean and the covariance of the sufficient statistics.

:::{prf:proposition} Derivatives of the log-partition function
:label: prop-log-partition-moments
:nonumber:

Let $X$ be distributed according to an exponential family with natural parameters $\boldsymbol{\eta}$ in the interior of the set where $A$ is finite. Then

$$
\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(X)] \qquad\text{and}\qquad \nabla^2 A(\boldsymbol{\eta}) = \operatorname{Cov}(T(X)) .
$$

In particular, $A$ is a convex function.
:::

:::{prf:proof}
We write the proof for densities. For discrete distributions, replace integrals by sums.
Let $Z(\boldsymbol{\eta}) = \int h(x) \exp(\boldsymbol{\eta}^\top T(x))\,\mathrm{d}x$, so that $A = \log Z$.
In the interior of the set where $A$ is finite, we are allowed to differentiate under the integral sign (we do not prove this here), which gives

$$
\begin{aligned}
\frac{\partial Z}{\partial \eta_i} &= \int T_i(x)\,h(x) \exp(\boldsymbol{\eta}^\top T(x))\,\mathrm{d}x, \\
\frac{\partial^2 Z}{\partial \eta_i\,\partial \eta_j} &= \int T_i(x)T_j(x)\,h(x) \exp(\boldsymbol{\eta}^\top T(x))\,\mathrm{d}x .
\end{aligned}
$$

Dividing by $Z(\boldsymbol{\eta}) = \exp(A(\boldsymbol{\eta}))$ turns $h(x)\exp(\boldsymbol{\eta}^\top T(x))$ into the density $p(x \mid \boldsymbol{\eta})$. Therefore

$$
\frac{\partial A}{\partial \eta_i} = \frac{1}{Z}\frac{\partial Z}{\partial \eta_i} = \int T_i(x)\,p(x \mid \boldsymbol{\eta})\,\mathrm{d}x = \mathbb{E}[T_i(X)]
$$

and

$$
\begin{aligned}
\frac{\partial^2 A}{\partial \eta_i\,\partial \eta_j}
&= \frac{1}{Z}\frac{\partial^2 Z}{\partial \eta_i\,\partial \eta_j} - \frac{1}{Z^2}\frac{\partial Z}{\partial \eta_i}\frac{\partial Z}{\partial \eta_j} \\
&= \mathbb{E}[T_i(X)T_j(X)] - \mathbb{E}[T_i(X)]\,\mathbb{E}[T_j(X)] = \operatorname{Cov}(T_i(X), T_j(X)) .
\end{aligned}
$$

The Hessian of $A$ is a covariance matrix and hence positive semi-definite, so $A$ is convex by the {prf:ref}`second-order characterization of convexity <prop-Hessian-convex>`. This characterization needs a convex domain; the set of natural parameters for which $A$ is finite is indeed convex, which we do not show here.
:::

For the Bernoulli distribution, $A'(\eta) = \frac{e^\eta}{1 + e^\eta} = \theta$ is the mean and $A''(\eta) = \theta(1-\theta)$ is the variance. For the Poisson distribution, $A'(\eta) = A''(\eta) = e^{\eta} = \lambda$, the well-known fact that mean and variance of a Poisson distribution are both equal to the rate.
We can also check the proposition numerically by differentiating $A$ with finite differences.

```{code-cell} ipython3
import numpy as np

def derivative(f, eta, eps=1e-5):
    return (f(eta + eps) - f(eta - eps)) / (2 * eps)

def second_derivative(f, eta, eps=1e-4):
    return (f(eta + eps) - 2 * f(eta) + f(eta - eps)) / eps**2

theta = 0.3                                   # Bernoulli
eta = np.log(theta / (1 - theta))
A = lambda eta: np.log1p(np.exp(eta))
print(f"Bernoulli: A'(eta)  = {derivative(A, eta):.4f}    "
      f"mean     = {theta:.4f}")
print(f"           A''(eta) = {second_derivative(A, eta):.4f}    "
      f"variance = {theta * (1 - theta):.4f}")

lam = 3.5                                     # Poisson
eta = np.log(lam)
A = lambda eta: np.exp(eta)
print(f"Poisson:   A'(eta)  = {derivative(A, eta):.4f}    "
      f"mean     = {lam:.4f}")
print(f"           A''(eta) = {second_derivative(A, eta):.4f}    "
      f"variance = {lam:.4f}")

mu, sigma2 = 1.5, 0.7                         # Gaussian (two parameters)
eta = np.array([mu / sigma2, -1 / (2 * sigma2)])
A = lambda eta: -eta[0]**2 / (4 * eta[1]) - 0.5 * np.log(-2 * eta[1])
steps = 1e-5 * np.eye(2)
gradient = np.array([(A(eta + h) - A(eta - h)) / 2e-5 for h in steps])
print("Gaussian:  gradient of A  =", np.round(gradient, 4))
print("           (E[X], E[X^2]) =", np.round([mu, sigma2 + mu**2], 4))
```

## Maximum likelihood estimation

Suppose we observe i.i.d. samples $x_1, \dots, x_n$ from an exponential family and want to estimate $\boldsymbol{\eta}$. The log-likelihood is

$$
\log\mathcal{L}(\boldsymbol{\eta}) = \sum_{i=1}^n \log p(x_i \mid \boldsymbol{\eta}) = \sum_{i=1}^n \log h(x_i) + \boldsymbol{\eta}^\top \sum_{i=1}^n T(x_i) - n\,A(\boldsymbol{\eta}) .
$$

Three properties can be read off directly.

**Sufficiency.** The data enter the part of the log-likelihood that depends on $\boldsymbol{\eta}$ only through the sum $\sum_i T(x_i)$. For estimating the parameters, these $k$ numbers are all we need to keep from the data, no matter how many observations we have. This is where the name *sufficient statistics* comes from.

**Concavity.** The log-likelihood is a linear function of $\boldsymbol{\eta}$ minus the convex function $n\,A(\boldsymbol{\eta})$. It is therefore concave, and every point with vanishing gradient is a global maximum. There are no local optima in which an optimization algorithm could get stuck.

**Moment matching.** Setting the gradient to zero, and using $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(X)]$, gives

$$
\nabla \log\mathcal{L}(\boldsymbol{\eta}) = \sum_{i=1}^n T(x_i) - n\,\nabla A(\boldsymbol{\eta}) = \mathbf{0}
\qquad\Longleftrightarrow\qquad
\mathbb{E}_{\hat{\boldsymbol{\eta}}}[T(X)] = \frac{1}{n}\sum_{i=1}^n T(x_i) .
$$

The maximum likelihood estimate is the member of the family whose expected sufficient statistics are equal to their averages over the data.

For the Bernoulli distribution this gives $\hat\theta = \frac{1}{n}\sum_i x_i$, the fraction of heads, and for the Poisson distribution $\hat\lambda = \frac{1}{n}\sum_i x_i$.
For the Gaussian distribution with $T(x) = (x, x^2)$ we have to match $\mathbb{E}[X] = \mu$ and $\mathbb{E}[X^2] = \sigma^2 + \mu^2$:

$$
\hat\mu = \frac{1}{n}\sum_{i=1}^n x_i, \qquad \hat\sigma^2 = \frac{1}{n}\sum_{i=1}^n x_i^2 - \hat\mu^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \hat\mu)^2 .
$$

These are the one-dimensional versions of the estimates that we derived in the section on parameter estimation with considerably more effort.

One caveat remains. The matching equation does not always have a solution. If a coin shows heads in all of $n$ tosses, we would need $\theta = 1$, which corresponds to $\eta = \infty$. This is the same failure of maximum likelihood with little data that we have seen for linear regression, and a prior distribution removes it.

## Conjugate priors

In Bayesian inference we treat the parameters as random variables with a prior distribution and compute their posterior distribution given the data.
A particularly nice case is when the prior is chosen carefully such that
the posterior comes from the same family as the prior. 
In this case the prior is called a **conjugate prior**. 

If we choose a **prior that is conjugate** to the exponential family likelihood, the posterior has the **same functional form** as the prior — this makes both **analysis and computation much easier**.
For exponential families, a conjugate family of priors can be written down directly.

:::{prf:proposition} Conjugate prior of an exponential family
:label: prop-conjugate-prior
:nonumber:

Let $x_1, \dots, x_n$ be i.i.d. observations from an exponential family with natural parameters $\boldsymbol{\eta}$. Consider a prior of the form

$$
p(\boldsymbol{\eta} \mid \boldsymbol{\chi}, \nu) \propto \exp\left( \boldsymbol{\eta}^\top \boldsymbol{\chi} - \nu\,A(\boldsymbol{\eta}) \right)
$$

with hyperparameters $\boldsymbol{\chi} \in \mathbb{R}^k$ and $\nu > 0$ for which the right-hand side can be normalized. Then the posterior has the same form with the hyperparameters

$$
\boldsymbol{\chi}_n = \boldsymbol{\chi} + \sum_{i=1}^n T(x_i), \qquad \nu_n = \nu + n .
$$
:::

:::{prf:proof}
By Bayes' rule, the posterior is proportional to the prior times the likelihood. Leaving out the factors $h(x_i)$, which do not depend on $\boldsymbol{\eta}$,

$$
\begin{aligned}
p(\boldsymbol{\eta} \mid x_1, \dots, x_n)
&\propto \exp\left( \boldsymbol{\eta}^\top \boldsymbol{\chi} - \nu\,A(\boldsymbol{\eta}) \right) \prod_{i=1}^n \exp\left( \boldsymbol{\eta}^\top T(x_i) - A(\boldsymbol{\eta}) \right) \\
&= \exp\left( \boldsymbol{\eta}^\top \Big( \boldsymbol{\chi} + \sum_{i=1}^n T(x_i) \Big) - (\nu + n)\,A(\boldsymbol{\eta}) \right) .
\end{aligned}
$$
:::

The proposition has a simple interpretation:

* The prior acts like $\nu$ **pseudo-observations** whose sufficient statistics add up to $\boldsymbol{\chi}$. The prior can thus guide the estimation when data are scarce.
* The posterior is a **prior plus data update**: Bayesian learning amounts to adding the sufficient statistics of the new observations to $\boldsymbol{\chi}$ and their number to $\nu$.
* The ratio $\boldsymbol{\chi}_n / \nu_n$, the average sufficient statistic of pseudo-observations and real observations together, is a weighted average of the prior guess and the data:

$$
\frac{\boldsymbol{\chi}_n}{\nu_n} = \frac{\nu}{\nu + n} \cdot \frac{\boldsymbol{\chi}}{\nu} + \frac{n}{\nu + n} \cdot \frac{1}{n}\sum_{i=1}^n T(x_i) .
$$

With few observations the prior dominates, and with many observations the data do.

### Example: is the coin fair?

We toss a coin $n$ times and observe $s$ heads. The likelihood of the probability of heads $\theta$ is $\theta^s(1-\theta)^{n-s}$.
The conjugate prior for this likelihood is the **beta distribution**, which for parameters $a, b > 0$ has the density

$$
p(\theta \mid a, b) \propto \theta^{a-1}(1-\theta)^{b-1}, \qquad \theta \in (0, 1),
$$

Multiplying prior and likelihood gives

$$
p(\theta \mid x_1, \dots, x_n) \propto \theta^{a + s - 1}(1-\theta)^{b + n - s - 1},
$$

which is again a beta distribution, now with parameters $a + s$ and $b + n - s$.
The prior acts like $a$ previously observed heads and $b$ previously observed tails.
This is the proposition in the usual parametrization of the coin: expressing the beta density in terms of the natural parameter $\eta = \log\frac{\theta}{1-\theta}$ with the change of variable formula gives exactly the form $\exp(\eta\chi - \nu A(\eta))$ with $\chi = a$ and $\nu = a + b$.

From the posterior we can compute different summaries. The mean of a beta distribution with parameters $\alpha$ and $\beta$ is $\frac{\alpha}{\alpha + \beta}$, and for $\alpha, \beta > 1$ its maximum is at $\frac{\alpha - 1}{\alpha + \beta - 2}$. Hence

$$
\hat\theta_\text{mle} = \frac{s}{n}, \qquad
\hat\theta_\text{map} = \frac{a + s - 1}{a + b + n - 2}, \qquad
\mathbb{E}[\theta \mid x_1, \dots, x_n] = \frac{a + s}{a + b + n} .
$$

The posterior mean is the ratio $\chi_n / \nu_n$ from above. For the uniform prior $a = b = 1$ the MAP estimate coincides with the maximum likelihood estimate.

The following experiment simulates tosses of a coin with $\theta = 0.7$ and shows how the posterior for the prior $a = b = 2$ concentrates around the true value as the number of tosses grows.

```{code-cell} ipython3
:tags: [hide-input]
import matplotlib.pyplot as plt
from scipy import stats

rng = np.random.default_rng(3)
theta_true = 0.7
tosses = rng.random(100) < theta_true          # True = heads
a, b = 2, 2

grid = np.linspace(0, 1, 500)
plt.figure(figsize=(8, 4.2))
for n in [0, 1, 5, 20, 100]:
    s = tosses[:n].sum()
    posterior = stats.beta.pdf(grid, a + s, b + n - s)
    plt.plot(grid, posterior, label=f"n = {n}, heads = {s}")
plt.axvline(theta_true, color="k", ls="--", lw=1, label=r"true $\theta$")
plt.xlabel(r"$\theta$")
plt.ylabel("posterior density")
plt.title("Posterior of the probability of heads, prior Beta(2, 2)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
print(f"{'n':>4} {'heads':>6} {'MLE':>7} {'MAP':>7} {'posterior mean':>15}")
for n in [1, 3, 5, 20, 100]:
    s = int(tosses[:n].sum())
    mle = s / n
    map_estimate = (a + s - 1) / (a + b + n - 2)
    posterior_mean = (a + s) / (a + b + n)
    print(f"{n:>4} {s:>6} {mle:>7.3f} {map_estimate:>7.3f} "
          f"{posterior_mean:>15.3f}")
```

In this run the first toss shows heads, and after this single observation maximum likelihood claims that the coin always shows heads. The two Bayesian estimates are pulled towards the prior guess $\frac{1}{2}$ and are much more reasonable. With 100 tosses, all three estimates nearly agree.

### Common conjugate pairs

There are
many conjugate priors; the reader may find this [table of conjugate
priors](https://en.wikipedia.org/wiki/Conjugate_prior#Table_of_conjugate_distributions)
useful. The pairs that we meet most often are:

| Likelihood | Parameter | Conjugate prior | Posterior |
| :--- | :--- | :--- | :--- |
| Bernoulli, binomial | probability $\theta$ | $\text{Beta}(a, b)$ | $\text{Beta}(a + s,\ b + n - s)$ with $s$ successes in $n$ trials |
| Poisson | rate $\lambda$ | $\text{Gamma}(a, b)$ | $\text{Gamma}(a + \sum_i x_i,\ b + n)$ |
| Exponential | rate $\lambda$ | $\text{Gamma}(a, b)$ | $\text{Gamma}(a + n,\ b + \sum_i x_i)$ |
| Categorical, multinomial | probabilities $\boldsymbol{\theta}$ | $\text{Dirichlet}(\boldsymbol{\alpha})$ | $\text{Dirichlet}(\boldsymbol{\alpha} + \mathbf{n})$ with the vector $\mathbf{n}$ of counts per category |
| Gaussian, variance known | mean $\mu$ | Gaussian | Gaussian |

Here $\text{Gamma}(a, b)$ denotes the gamma distribution with density proportional to $\lambda^{a-1}e^{-b\lambda}$.
The last row is the topic of the next section, where we derive the posterior for the mean of a multivariate Gaussian.

## Exponential families in machine learning

Exponential families are the building blocks of many models:

* **Generalized linear models.** In logistic regression, the label $y \in \{0, 1\}$ of an input $\mathbf{x}$ is modelled by a Bernoulli distribution whose natural parameter is a linear function of the input, $\eta = \mathbf{w}^\top\mathbf{x}$. The probability of the label $1$ is then the sigmoid of $\mathbf{w}^\top\mathbf{x}$, and the negative log-likelihood of one example is $A(\mathbf{w}^\top\mathbf{x}) - y\,\mathbf{w}^\top\mathbf{x}$. Since $A$ is convex and $\mathbf{w}^\top\mathbf{x}$ is linear in $\mathbf{w}$, this loss is {prf:ref}`convex in the weights <prop-linear-convex>`. Replacing the Bernoulli distribution by a Gaussian gives least-squares regression, and replacing it by a Poisson distribution gives a regression model for counts.
* **Learning from summaries.** Because of sufficiency, an algorithm only has to keep running sums of the sufficient statistics. This makes it easy to update an estimate when new data arrive.
* **Bayesian models with closed-form updates.** Conjugate pairs are the reason why models such as Bayesian linear regression can be fitted without numerical integration, as we will see in the next section.
