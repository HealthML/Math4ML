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
# Entropy, cross-entropy and KL divergence

To fit a model distribution to data, we need to say how far apart two distributions are. The measure that is used throughout machine learning is the **Kullback-Leibler divergence**. We arrive at it by asking how surprising an outcome is.

## Surprise and entropy

An outcome that has probability $p$ carries the **surprise** $-\log p$. A certain outcome is not surprising at all, an unlikely one is very surprising, and the surprises of independent outcomes add up, because $-\log(p_1p_2) = -\log p_1 - \log p_2$.

The **entropy** of a distribution $p$ is its expected surprise,

$$
H(p) = -\sum_{x} p(x)\log p(x) = \mathbb{E}_{X \sim p}[-\log p(X)] ,
$$

where terms with $p(x) = 0$ count as zero. With the natural logarithm the unit of entropy is called *nat*, with the logarithm to base two it is the *bit*. We use natural logarithms throughout.

Entropy measures uncertainty. A fair coin has entropy $\log 2 \approx 0.69$, a coin that shows heads with probability $0.9$ has entropy $0.33$, and a coin with two heads has entropy zero. A uniform distribution over $K$ outcomes has entropy $\log K$, and we will see below that no distribution over $K$ outcomes has more.

For a continuous random variable with density $p$, the sum becomes an integral, $H(p) = -\int p(x)\log p(x)\operatorname{d}{x}$, called the *differential entropy*. For a Gaussian distribution in $\mathbb{R}^n$ it is

$$
H\big(\mathcal{N}(\boldsymbol{\mu}, \mathbf{\Sigma})\big) = \frac{n}{2}\log(2\pi e) + \frac{1}{2}\log\det(\mathbf{\Sigma}) .
$$

The larger the volume over which the distribution spreads, the larger its entropy. In contrast to the discrete case, differential entropy can be negative, and it changes when we change the units of $x$. It is meaningful only in comparisons.

## Cross-entropy

Now suppose the outcomes are drawn from $p$, but we measure surprise with a different distribution $q$, for example a model. The expected surprise is the **cross-entropy**

$$
H(p, q) = -\sum_{x} p(x)\log q(x) = \mathbb{E}_{X \sim p}[-\log q(X)] .
$$

This is the loss function of classification. A classifier turns its $K$ scores $s_1, \dots, s_K$ for an input into probabilities with the **softmax** function,

$$
q(k) = \frac{e^{s_k}}{\sum_{j=1}^K e^{s_j}} ,
$$

and if the true class is $c$, so that $p$ puts all probability on $c$, the cross-entropy is $-\log q(c)$: the surprise of the classifier at the correct answer.

## The KL divergence

The **Kullback-Leibler (KL) divergence** from $q$ to $p$ is the surprise that we incur in addition to the unavoidable one, because we use $q$ instead of the true distribution $p$:

$$
\operatorname{KL}(p \,\|\, q) = H(p, q) - H(p) = \sum_{x} p(x)\log\frac{p(x)}{q(x)} = \mathbb{E}_{X \sim p}\big[\log p(X) - \log q(X)\big] .
$$

For densities the sum is again replaced by an integral. If $q(x) = 0$ for some $x$ with $p(x) > 0$, the divergence is infinite.

:::{prf:theorem} Gibbs' inequality
:label: thm-gibbs-inequality
:nonumber:

For all distributions $p$ and $q$ on the same set,

$$
\operatorname{KL}(p \,\|\, q) \geq 0 ,
$$

with equality exactly if $p = q$.
:::

:::{prf:proof}
We give the proof for discrete distributions. All sums run over the values $x$ with $p(x) > 0$. The logarithm is concave, so {prf:ref}`Jensen's inequality <prop-jensen>` gives

$$
\begin{aligned}
-\operatorname{KL}(p \,\|\, q) = \sum_{x} p(x)\log\frac{q(x)}{p(x)} &\leq \log\left(\sum_{x} p(x)\,\frac{q(x)}{p(x)}\right) \\
&= \log\left(\sum_{x} q(x)\right) \leq \log 1 = 0 .
\end{aligned}
$$

The logarithm is strictly concave. Equality in the first step therefore requires that the ratio $\frac{q(x)}{p(x)}$ is the same for all $x$ with $p(x) > 0$, and equality in the second step requires that these values of $q$ sum to one. Together this means $q = p$. For densities the proof is the same, with integrals in place of sums.
:::

Two consequences:

* $H(p, q) \geq H(p)$. Nobody is less surprised on average than someone who knows the true distribution.
* For the uniform distribution $u$ on $K$ outcomes, $\operatorname{KL}(p \,\|\, u) = \log K - H(p) \geq 0$. So $H(p) \leq \log K$: the uniform distribution has the largest entropy.

The KL divergence is zero only for equal distributions and positive otherwise, like a distance. But it is not a distance in the sense of the chapter on {doc}`metric spaces <../chapter_spaces/metric_spaces>`: it is not symmetric, and it does not satisfy the triangle inequality. We will see below that the lack of symmetry matters.

## Maximum likelihood minimizes a KL divergence

Let $x_1, \dots, x_n$ be data drawn from an unknown distribution $p_{\text{data}}$, and let $p_{\boldsymbol{\theta}}$ be a model. The average log-likelihood is a Monte Carlo estimate of an expectation, and by the {prf:ref}`law of large numbers <thm-weak-law-of-large-numbers>` it converges to that expectation as the data set grows:

$$
\begin{aligned}
\frac{1}{n}\sum_{i=1}^n \log p_{\boldsymbol{\theta}}(x_i) \;\longrightarrow\; \mathbb{E}_{X \sim p_{\text{data}}}[\log p_{\boldsymbol{\theta}}(X)] &= -H(p_{\text{data}}, p_{\boldsymbol{\theta}}) \\
&= -\operatorname{KL}(p_{\text{data}} \,\|\, p_{\boldsymbol{\theta}}) - H(p_{\text{data}}) .
\end{aligned}
$$

The entropy of the data distribution does not depend on $\boldsymbol{\theta}$. {doc}`Maximum likelihood estimation <estimation>` therefore does three equivalent things: it maximizes the average log-likelihood, it minimizes the cross-entropy between data and model, and it minimizes the KL divergence from the model to the data distribution. Among all distributions that the model can represent, it looks for the one that is closest to the truth in this sense. All models of the chapter on {doc}`generative models <../chapter_generative/overview_generative>` are trained towards this goal, exactly or approximately.

## The KL divergence between two Gaussians

For Gaussian distributions the KL divergence has a closed form.

:::{prf:proposition} KL divergence between Gaussians
:label: prop-kl-gaussians
:nonumber:

Let $p = \mathcal{N}(\boldsymbol{\mu}_1, \mathbf{\Sigma}_1)$ and $q = \mathcal{N}(\boldsymbol{\mu}_2, \mathbf{\Sigma}_2)$ be Gaussian distributions in $\mathbb{R}^n$ with positive definite covariance matrices. Then

$$
\begin{aligned}
\operatorname{KL}(p \,\|\, q) = \frac{1}{2}\Big(&\operatorname{tr}(\mathbf{\Sigma}_2^{-1}\mathbf{\Sigma}_1) + (\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1)^{\!\top\!}\mathbf{\Sigma}_2^{-1}(\boldsymbol{\mu}_2 - \boldsymbol{\mu}_1) \\
&- n + \log\det(\mathbf{\Sigma}_2) - \log\det(\mathbf{\Sigma}_1)\Big) .
\end{aligned}
$$
:::

:::{prf:proof}
Inserting the two log-densities, the terms with $\log(2\pi)$ cancel, and

$$
\begin{aligned}
\operatorname{KL}(p \,\|\, q) = \frac{1}{2}\log\frac{\det(\mathbf{\Sigma}_2)}{\det(\mathbf{\Sigma}_1)}
&- \frac{1}{2}\mathbb{E}_p\big[(\mathbf{x} - \boldsymbol{\mu}_1)^{\!\top\!}\mathbf{\Sigma}_1^{-1}(\mathbf{x} - \boldsymbol{\mu}_1)\big] \\
&+ \frac{1}{2}\mathbb{E}_p\big[(\mathbf{x} - \boldsymbol{\mu}_2)^{\!\top\!}\mathbf{\Sigma}_2^{-1}(\mathbf{x} - \boldsymbol{\mu}_2)\big] .
\end{aligned}
$$

We compute both expectations by writing the quadratic form as a {doc}`trace <../chapter_decompositions/trace>`. For any vector $\mathbf{m}$ and symmetric matrix $\mathbf{M}$,

$$
\begin{aligned}
\mathbb{E}_p\big[(\mathbf{x} - \mathbf{m})^{\!\top\!}\mathbf{M}(\mathbf{x} - \mathbf{m})\big] &= \operatorname{tr}\big(\mathbf{M}\,\mathbb{E}_p[(\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^{\!\top\!}]\big) \\
&= \operatorname{tr}\big(\mathbf{M}\mathbf{\Sigma}_1\big) + (\boldsymbol{\mu}_1 - \mathbf{m})^{\!\top\!}\mathbf{M}(\boldsymbol{\mu}_1 - \mathbf{m}) ,
\end{aligned}
$$

because $\mathbb{E}_p[(\mathbf{x} - \mathbf{m})(\mathbf{x} - \mathbf{m})^{\!\top\!}] = \mathbf{\Sigma}_1 + (\boldsymbol{\mu}_1 - \mathbf{m})(\boldsymbol{\mu}_1 - \mathbf{m})^{\!\top\!}$. With $\mathbf{m} = \boldsymbol{\mu}_1$ and $\mathbf{M} = \mathbf{\Sigma}_1^{-1}$ the first expectation is $\operatorname{tr}(\mathbf{I}) = n$. With $\mathbf{m} = \boldsymbol{\mu}_2$ and $\mathbf{M} = \mathbf{\Sigma}_2^{-1}$ the second one gives the remaining two terms.
:::

Two special cases will come up again. For two Gaussians with the same covariance matrix only the term with the means remains, a squared distance between the means measured in units of the covariance. And for a Gaussian with diagonal covariance against the standard normal distribution,

$$
\operatorname{KL}\big(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\sigma_1^2, \dots, \sigma_n^2)) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big) = \frac{1}{2}\sum_{j=1}^n \left(\sigma_j^2 + \mu_j^2 - 1 - \log\sigma_j^2\right) .
$$

```{code-cell} ipython3
import numpy as np
from scipy.stats import multivariate_normal

rng = np.random.default_rng(0)
n = 3
mu1, mu2 = rng.normal(size=n), rng.normal(size=n)
B1, B2 = rng.normal(size=(n, n)), rng.normal(size=(n, n))
S1, S2 = B1 @ B1.T + np.eye(n), B2 @ B2.T + np.eye(n)

closed_form = 0.5 * (np.trace(np.linalg.solve(S2, S1))
                     + (mu2 - mu1) @ np.linalg.solve(S2, mu2 - mu1) - n
                     + np.linalg.slogdet(S2)[1] - np.linalg.slogdet(S1)[1])

p, q = multivariate_normal(mu1, S1), multivariate_normal(mu2, S2)
x = p.rvs(size=1_000_000, random_state=rng)
terms = p.logpdf(x) - q.logpdf(x)    # log p(x) - log q(x) for samples of p
error = terms.std() / np.sqrt(len(terms))

print(f"closed form : {closed_form:.4f}")
print(f"Monte Carlo : {terms.mean():.4f} +- {error:.4f}")
```

## Two directions

Suppose we want to approximate a distribution $p$ by a member $q$ of some family, for example by a Gaussian. Since the KL divergence is not symmetric, there are two ways to do so, and they behave differently.

* **Minimizing $\operatorname{KL}(p \,\|\, q)$.** The expectation is taken under $p$. It is large if $q$ is small somewhere where $p$ is not, so $q$ has to cover all regions in which $p$ has mass. Maximum likelihood is of this type.
* **Minimizing $\operatorname{KL}(q \,\|\, p)$.** The expectation is taken under $q$. It is large if $q$ puts mass where $p$ has little, so $q$ avoids such regions, even at the price of ignoring part of $p$.

The plot shows both for a target with two modes and a Gaussian $q$. The first direction gives a broad Gaussian with the mean and the variance of the target. The second direction has two solutions, each of which fits one mode.

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize

x = np.linspace(-8, 8, 4001)
dx = x[1] - x[0]
p_target = 0.5 * norm(-2, 0.6).pdf(x) + 0.5 * norm(2, 0.6).pdf(x)

def kl(a, b):
    return np.sum(a * (np.log(a + 1e-300) - np.log(b + 1e-300))) * dx

# a Gaussian density with the parameters theta = (mean, log std)
q = lambda theta: norm(theta[0], np.exp(theta[1])).pdf(x)
forward = minimize(lambda theta: kl(p_target, q(theta)), [0.5, 0.0],
                   method="Nelder-Mead")
reverse = [minimize(lambda theta: kl(q(theta), p_target), [start, 0.0],
                    method="Nelder-Mead")
           for start in (-0.5, 0.5)]

plt.figure(figsize=(9, 4))
plt.fill_between(x, p_target, color="gray", alpha=0.3, label="target $p$")
plt.plot(x, q(forward.x), color="tab:blue", lw=2,
         label=r"minimizes $\mathrm{KL}(p\,\|\,q)$")
for k, result in enumerate(reverse):
    label = r"minimizes $\mathrm{KL}(q\,\|\,p)$"
    if k == 1:
        label += " (second solution)"
    plt.plot(x, q(result.x), color="tab:red", lw=2, ls="--" if k else "-",
             label=label)
plt.xlim(-6, 6)
plt.xlabel("$x$")
plt.legend(fontsize=9)
plt.grid(True, alpha=0.3)
plt.show()

mean, std = round(forward.x[0], 2) + 0.0, np.exp(forward.x[1])
print(f"KL(p||q) minimal at mean {mean:5.2f}, std {std:.2f}")
for result in reverse:
    mean, std = result.x[0], np.exp(result.x[1])
    print(f"KL(q||p) minimal at mean {mean:5.2f}, std {std:.2f}, "
          f"value {result.fun:.3f} (log 2 = {np.log(2):.3f})")
```

Ignoring one of two equally likely modes costs a KL divergence of almost exactly $\log 2$.

Why would we ever choose the second direction? Because of what each direction needs:

| | we need samples from | we need to evaluate |
| --- | --- | --- |
| $\operatorname{KL}(p \,\|\, q)$ | $p$ | $\log q$ |
| $\operatorname{KL}(q \,\|\, p)$ | $q$ | $\log q$ and $\log p$, up to a constant |

The first direction fits the situation of density estimation: $p$ is the data distribution, from which we have samples and nothing else. The second direction fits a different and equally common situation.

## Fitting a distribution to an unnormalized density

Suppose we know a distribution only up to its normalizing constant: $p(x) = \frac{1}{Z}\tilde{p}(x)$, where we can evaluate $\tilde{p}$, but neither compute $Z = \int \tilde{p}(x)\operatorname{d}{x}$ nor draw samples. Inserting $\log p = \log\tilde{p} - \log Z$ into the second direction gives

$$
\operatorname{KL}(q \,\|\, p) = \mathbb{E}_{X \sim q}\big[\log q(X) - \log\tilde{p}(X)\big] + \log Z .
$$

The constant $\log Z$ does not depend on $q$. We can therefore minimize the KL divergence over $q$ without knowing $Z$, with samples that we draw from $q$ ourselves. And since the divergence is nonnegative, we get a bound for free:

$$
\log Z \geq \mathbb{E}_{X \sim q}\big[\log\tilde{p}(X) - \log q(X)\big] \qquad\text{for every } q ,
$$

with equality exactly if $q = p$. Making the right-hand side as large as possible does two things at once: it moves $q$ towards $p$, and it estimates the unknown constant from below.

This is the principle of **variational inference**. In the chapter on generative models, $\tilde{p}$ will be the joint density of observed and unobserved variables, $Z$ will be the likelihood of the observed data, and the bound will be called the {doc}`evidence lower bound <../chapter_generative/latent_variable_models>`.

## Summary

* Entropy is the expected surprise of a distribution, cross-entropy the expected surprise when we use the wrong distribution, and the KL divergence is the difference of the two.
* The KL divergence is nonnegative and zero only for equal distributions, but it is not symmetric.
* Maximum likelihood minimizes the KL divergence from the model to the data distribution.
* Minimizing the KL divergence in the other direction needs the target only up to a constant, and bounds this constant from below.

**Further reading.** D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, Cambridge University Press, 2003, chapter 2. T. M. Cover and J. A. Thomas, *Elements of Information Theory*, 2nd edition, Wiley, 2006.
