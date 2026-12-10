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
# Variational inference and the variational autoencoder

The evidence lower bound holds for every distribution $q$ over the latent variable. **Variational inference** turns this observation into a method: we choose a family of distributions and search for the member that makes the bound as large as possible. Inference, which is the computation of an integral, becomes optimization, for which we have tools. Combined with neural networks, automatic differentiation and Monte Carlo estimates of gradients, this gives the **variational autoencoder**.

## Inference as optimization

Fix a data point $\mathbf{x}$ and the parameters $\boldsymbol{\theta}$ of the model. By the {prf:ref}`theorem on the evidence lower bound <thm-elbo>`,

$$
\operatorname{KL}\big(q \,\|\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x})\big) = \log p_{\boldsymbol{\theta}}(\mathbf{x}) - \operatorname{ELBO}(q, \boldsymbol{\theta}; \mathbf{x}) ,
$$

and the first term on the right does not depend on $q$. Whoever maximizes the bound over a family of distributions finds the member of the family that is closest to the posterior, without ever evaluating the posterior or the evidence. All we need is to evaluate the joint density $p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})$.

If we allow all densities, the best $q$ is the posterior itself, as we saw in the third example of the section on the {doc}`calculus of variations <calculus_of_variations>`. This is the E-step of the EM algorithm. The method becomes useful when we restrict $q$. There are two classical restrictions.

**Factorized distributions.** We require that the components of the latent variable are independent under $q$, that is, $q(\mathbf{z}) = \prod_j q_j(z_j)$, but leave the factors free. This is called the *mean-field* approximation. As a functional of a single factor $q_j$, with the others fixed, the bound is

$$
\int q_j(z_j)\,\mathbb{E}_{-j}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})\big]\operatorname{d}{z_j} + H(q_j) + \text{const} ,
$$

where $\mathbb{E}_{-j}$ denotes the expectation over all components except $z_j$. This is the functional of the third example again, with $\log\tilde{p}(z_j) = \mathbb{E}_{-j}[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})]$. The best factor is therefore

$$
q_j(z_j) \propto \exp\Big(\mathbb{E}_{-j}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z})\big]\Big) .
$$

Updating one factor after the other never decreases the bound. For many classical models the expectation can be computed in closed form.

**Parametric families.** We choose a family with parameters $\boldsymbol{\phi}$, most often Gaussian distributions with a diagonal covariance matrix,

$$
q_{\boldsymbol{\phi}}(\mathbf{z}) = \mathcal{N}\big(\mathbf{z}; \mathbf{m}, \operatorname{diag}(s_1^2, \dots, s_k^2)\big), \qquad \boldsymbol{\phi} = (\mathbf{m}, \mathbf{s}) ,
$$

and maximize the bound over $\boldsymbol{\phi}$ by gradient ascent. This route does not need closed-form expectations, and it is the one that we follow.

In both cases we minimize the KL divergence with $q$ in the first argument. As we saw when we compared the {doc}`two directions of the KL divergence <../chapter_probability/kl_divergence>`, the result tends to concentrate on one mode of the posterior and to underestimate its spread.

## Gradients of the bound

We need the gradient of

$$
\operatorname{ELBO}(\boldsymbol{\phi}, \boldsymbol{\theta}; \mathbf{x}) = \mathbb{E}_{\mathbf{z} \sim q_{\boldsymbol{\phi}}}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) - \log q_{\boldsymbol{\phi}}(\mathbf{z})\big]
$$

with respect to both sets of parameters. For $\boldsymbol{\theta}$ we differentiate inside the expectation and estimate the result from samples of $\mathbf{z}$. For $\boldsymbol{\phi}$ this fails, because the distribution of the samples depends on $\boldsymbol{\phi}$. The remedy is the {doc}`pathwise gradient <../chapter_probability/monte_carlo>`. We write the sample as a function of the parameters and of noise that does not depend on them,

$$
\mathbf{z} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\varepsilon}, \qquad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_k) ,
$$

where $\odot$ denotes the componentwise product. For the standard normal prior, the first form of the bound from the last section and the {prf:ref}`KL divergence between Gaussian distributions <prop-kl-gaussians>` give

$$
\operatorname{ELBO}(\boldsymbol{\phi}, \boldsymbol{\theta}; \mathbf{x}) = \mathbb{E}_{\boldsymbol{\varepsilon}}\big[\log p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{m} + \mathbf{s} \odot \boldsymbol{\varepsilon})\big] - \frac{1}{2}\sum_{j=1}^k \left(s_j^2 + m_j^2 - 1 - \log s_j^2\right) .
$$

For a single draw of $\boldsymbol{\varepsilon}$, the right-hand side without the expectation is a differentiable function of $\mathbf{m}$, $\mathbf{s}$ and $\boldsymbol{\theta}$. {doc}`Automatic differentiation <../chapter_calculus/automatic_differentiation>` gives its gradient, which is an unbiased estimate of the gradient of the bound. In this context the pathwise gradient is known as the **reparameterization trick**.

## Amortized inference: the variational autoencoder

So far, every data point needs its own parameters $\boldsymbol{\phi}_i$ and its own optimization. The last idea is to let a neural network predict them. An **encoder** with parameters $\boldsymbol{\phi}$ maps a data point to the mean and the standard deviations of its approximate posterior,

$$
q_{\boldsymbol{\phi}}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\big(\mathbf{z}; \mathbf{m}_{\boldsymbol{\phi}}(\mathbf{x}), \operatorname{diag}(\mathbf{s}_{\boldsymbol{\phi}}^2(\mathbf{x}))\big) .
$$

The cost of inference is shared between all data points, which is called *amortized* inference, and a new data point needs only one evaluation of the network. Together with the nonlinear latent-variable model $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\mathbf{x}; g_{\boldsymbol{\theta}}(\mathbf{z}), \sigma^2\mathbf{I}_d)$, whose network $g_{\boldsymbol{\theta}}$ is called the **decoder**, this is the variational autoencoder. Both networks are trained jointly by maximizing the average bound over the data,

$$
\max_{\boldsymbol{\phi}, \boldsymbol{\theta}}\ \frac{1}{n}\sum_{i=1}^n \operatorname{ELBO}(\boldsymbol{\phi}, \boldsymbol{\theta}; \mathbf{x}_i) ,
$$

with stochastic gradients that have two sources of randomness, the minibatch and the noise $\boldsymbol{\varepsilon}$.

The name comes from the first term of the bound. For the Gaussian model it is

$$
\log p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z}) = -\frac{1}{2\sigma^2}\|\mathbf{x} - g_{\boldsymbol{\theta}}(\mathbf{z})\|^2 - \frac{d}{2}\log(2\pi\sigma^2) ,
$$

a squared reconstruction error: the encoder compresses $\mathbf{x}$ into a noisy code $\mathbf{z}$, and the decoder has to reconstruct $\mathbf{x}$ from it. The KL term keeps the codes close to the prior, so that latent variables drawn from the prior produce sensible data.

The whole model takes a few lines. We use the images of handwritten digits with $8 \times 8$ pixels that come with scikit-learn. Their gray values are integers, so we add uniform noise before fitting densities, as discussed for {doc}`normalizing flows <normalizing_flows>`.

```{code-cell} ipython3
import math
import numpy as np
import torch
from torch import nn
from sklearn.datasets import load_digits

torch.manual_seed(0)
rng = np.random.default_rng(0)
# 1797 images with 64 pixels and the gray values 0, ..., 16
images = load_digits().data
# dequantize and scale to the interval [0, 1)
x = (images + rng.uniform(size=images.shape)) / 17
x = torch.tensor(x[rng.permutation(len(x))], dtype=torch.float32)
x_train, x_test = x[:1500], x[1500:]
d, k = 64, 8     # dimensions of the data and of the latent variable

class VAE(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        # logarithm of the noise variance of p(x | z)
        self.log_sigma2 = nn.Parameter(torch.tensor(-3.0))

    def log_likelihood(self, x, z):
        squared_error = ((x - self.decoder(z))**2).sum(dim=-1)
        return (-0.5 * squared_error / self.log_sigma2.exp()
                - 0.5 * d * (self.log_sigma2 + math.log(2 * math.pi)))

    def elbo(self, x):
        # mean and log-variance of q(z | x)
        m, log_v = self.encoder(x).chunk(2, dim=1)
        # reparameterization
        z = m + torch.exp(0.5 * log_v) * torch.randn_like(m)
        # KL(q || prior) in closed form
        kl = 0.5 * (log_v.exp() + m**2 - 1 - log_v).sum(dim=1)
        # one estimate of the bound per data point
        return self.log_likelihood(x, z) - kl

def train(model, steps, learning_rate):
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for step in range(steps):
        batch = x_train[torch.randint(0, len(x_train), (128,))]
        loss = -model.elbo(batch).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model
```

## A check with a model that we can solve

Before we trust the method with a neural network, we test it where the answer is known. If the decoder is an affine function $g_{\boldsymbol{\theta}}(\mathbf{z}) = \mathbf{A}\mathbf{z} + \mathbf{b}$, the model is probabilistic PCA with $\mathbf{W} = \mathbf{A}$ and $\boldsymbol{\mu} = \mathbf{b}$. Its evidence and its posterior are Gaussian distributions that we computed in the last section. We use an affine function as the encoder, too. The bound can be computed without sampling as well, since

$$
\mathbb{E}_{\mathbf{z} \sim q}\big[\|\mathbf{x} - \mathbf{A}\mathbf{z} - \mathbf{b}\|^2\big] = \|\mathbf{x} - \mathbf{A}\mathbf{m} - \mathbf{b}\|^2 + \sum_{j=1}^k s_j^2\,\|\mathbf{a}_j\|^2
$$

for the columns $\mathbf{a}_j$ of $\mathbf{A}$. So we can compare all three quantities of the theorem.

```{code-cell} ipython3
from torch.distributions import MultivariateNormal, kl_divergence

linear = train(VAE(nn.Linear(d, 2 * k), nn.Linear(k, d)),
               steps=6000, learning_rate=3e-3)

with torch.no_grad():
    A, b = linear.decoder.weight, linear.decoder.bias
    sigma2 = linear.log_sigma2.exp()
    m, log_v = linear.encoder(x_test).chunk(2, dim=1)
    v = log_v.exp()

    # the evidence: x ~ N(b, A A^T + sigma^2 I)
    evidence = MultivariateNormal(b, A @ A.T + sigma2 * torch.eye(d))
    log_evidence = evidence.log_prob(x_test)

    # the bound, without sampling
    expected_error = (((x_test - m @ A.T - b)**2).sum(dim=1)
                      + (v * (A**2).sum(dim=0)).sum(dim=1))
    elbo = (-0.5 * expected_error / sigma2
            - 0.5 * d * torch.log(2 * math.pi * sigma2)
            - 0.5 * (v + m**2 - 1 - log_v).sum(dim=1))

    # the KL divergence from the exact posterior
    # N(M^-1 A^T (x - b), sigma^2 M^-1) to q
    M_inv = torch.linalg.inv(A.T @ A + sigma2 * torch.eye(k))
    posterior = MultivariateNormal((x_test - b) @ A @ M_inv, sigma2 * M_inv)
    q = MultivariateNormal(m, torch.diag_embed(v))
    kl = kl_divergence(q, posterior)

gap = log_evidence - elbo
print("average over the test images: "
      f"log-evidence {log_evidence.mean():.2f}, bound {elbo.mean():.2f}")
print(f"gap between the two: smallest {gap.min():.3f}, "
      f"average {gap.mean():.3f}, largest {gap.max():.3f}")
print("largest difference between the gap and the KL divergence: "
      f"{(gap - kl).abs().max():.0e}")
```

The bound lies below the log-evidence for every single image, and the gap is the KL divergence from the exact posterior to the output of the encoder, up to rounding errors of the 32-bit numbers. The gap does not vanish, because the covariance matrix $\sigma^2\mathbf{M}^{-1}$ of the exact posterior is not diagonal in general, while that of $q$ is.

## A nonlinear decoder

Now we replace both affine functions by networks with one hidden layer. As a reference we fit probabilistic PCA by maximum likelihood, which has a closed-form solution in terms of the eigenvalue decomposition of the covariance matrix of the data.

```{code-cell} ipython3
# probabilistic PCA: the maximum likelihood solution in closed form
# (Tipping and Bishop, 1999)
mu = x_train.mean(dim=0)
eigenvalues, U = torch.linalg.eigh(torch.cov(x_train.T, correction=0))
eigenvalues, U = eigenvalues.flip(0), U.flip(1)   # largest eigenvalue first
sigma2_pca = eigenvalues[k:].mean()
W = U[:, :k] * torch.sqrt(eigenvalues[:k] - sigma2_pca)
pca = MultivariateNormal(mu, W @ W.T + sigma2_pca * torch.eye(d))
log_evidence_pca = pca.log_prob(x_test)

hidden = 128
encoder = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                        nn.Linear(hidden, 2 * k))
decoder = nn.Sequential(nn.Linear(k, hidden), nn.ReLU(),
                        nn.Linear(hidden, d))
vae = train(VAE(encoder, decoder), steps=4000, learning_rate=1e-3)
with torch.no_grad():
    elbo_vae = torch.stack([vae.elbo(x_test) for _ in range(100)]).mean()

print("average over the test images, in nats (larger is better)")
for name, value in [
        ("probabilistic PCA, log-evidence", log_evidence_pca.mean()),
        ("affine encoder and decoder, log-evidence", log_evidence.mean()),
        ("affine encoder and decoder, bound", elbo.mean()),
        ("networks as encoder and decoder, bound", elbo_vae)]:
    print(f"{name:42s} {value:6.2f}")
```

```{code-cell} ipython3
:tags: [hide-input]

import matplotlib.pyplot as plt

torch.manual_seed(1)
z = torch.randn(12, k)
with torch.no_grad():
    rows = [x_test[:12], z @ W.T + mu, vae.decoder(z)]
labels = ["test images", "probabilistic PCA", "variational autoencoder"]

fig, axs = plt.subplots(3, 12, figsize=(12, 3.4))
for row in range(3):
    for column in range(12):
        ax = axs[row, column]
        ax.imshow(rows[row][column].reshape(8, 8), cmap="gray_r",
                  vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
    axs[row, 0].set_ylabel(labels[row], rotation=0, ha="right",
                           va="center")
plt.tight_layout()
plt.show()
```

Stochastic gradient ascent on the bound brings the affine model close to the maximum likelihood solution. The nonlinear model does much better: its lower bound alone exceeds the log-evidence of the best linear model by more than 15 nats per image. The figure shows the mean $g_{\boldsymbol{\theta}}(\mathbf{z})$ of $p_{\boldsymbol{\theta}}(\mathbf{x} \mid \mathbf{z})$ for latent variables drawn from the prior. With a linear decoder, the samples are superpositions of a few fixed patterns. The network produces shapes that more often resemble a digit, although a model of this size, trained on 1500 small images, remains far from perfect.

## How tight is the bound?

For the nonlinear model we cannot compute the evidence, so we do not know the gap. But we can get closer to the evidence with more samples. The ratio $w = p_{\boldsymbol{\theta}}(\mathbf{x}, \mathbf{z}) / q_{\boldsymbol{\phi}}(\mathbf{z} \mid \mathbf{x})$ with $\mathbf{z} \sim q_{\boldsymbol{\phi}}(\cdot \mid \mathbf{x})$ has the expected value $p_{\boldsymbol{\theta}}(\mathbf{x})$. The evidence lower bound is $\mathbb{E}[\log w]$, and {prf:ref}`Jensen's inequality <prop-jensen>` for the concave logarithm shows once more that it lies below $\log\mathbb{E}[w]$. If we average $S$ independent ratios before taking the logarithm, the average fluctuates less, and Jensen's inequality costs less:

$$
\operatorname{ELBO} = \mathbb{E}[\log w_1] \;\leq\; \mathbb{E}\left[\log\frac{1}{S}\sum_{s=1}^S w_s\right] \;\leq\; \log p_{\boldsymbol{\theta}}(\mathbf{x}) .
$$

```{code-cell} ipython3
def bound_with_samples(model, x, S):
    with torch.no_grad():
        m, log_v = model.encoder(x).chunk(2, dim=1)
        # S samples from q(z | x) for every data point
        eps = torch.randn(S, *m.shape)
        z = m + torch.exp(0.5 * log_v) * eps
        # log-densities of the prior and of q at z; both contain the
        # constant -k/2 log(2 pi), which cancels in the ratio
        log_prior = -0.5 * (z**2).sum(dim=-1)
        log_q = -0.5 * (eps**2).sum(dim=-1) - 0.5 * log_v.sum(dim=-1)
        log_w = model.log_likelihood(x, z) + log_prior - log_q
        return (torch.logsumexp(log_w, dim=0) - math.log(S)).mean().item()

rows = [" samples   affine model   networks"]
for S in [1, 10, 100, 1000]:
    affine = bound_with_samples(linear, x_test, S)
    networks = bound_with_samples(vae, x_test, S)
    rows.append(f"{S:8d} {affine:14.2f} {networks:10.2f}")
rows.append(f"evidence {log_evidence.mean():14.2f}    unknown")
print("\n".join(rows))
```

For the affine model, the bound with many samples approaches the evidence that we know. For the networks it keeps rising: the evidence of the nonlinear model is larger than its evidence lower bound by several nats per image. A number that is reported as the evidence lower bound of a model is a statement about the model and about the approximate posterior together. Two things contribute to the gap. The family of diagonal Gaussian distributions may not contain a good approximation of the posterior, and the encoder may not find the best member of the family for every data point.

Both can be improved. Nothing in the derivation requires $q$ to be Gaussian. The bound needs samples from $q$ that are differentiable functions of its parameters, and the density of $q$ at these samples. A {doc}`normalizing flow <normalizing_flows>` provides both. One of the papers that made flows popular in machine learning introduced them in exactly this role, as flexible approximate posteriors.

## Summary

* Variational inference replaces the computation of the posterior by an optimization: among a family of distributions, find the one with the largest evidence lower bound.
* For a Gaussian family, the reparameterization $\mathbf{z} = \mathbf{m} + \mathbf{s} \odot \boldsymbol{\varepsilon}$ gives unbiased gradients of the bound by automatic differentiation.
* A variational autoencoder trains a decoder, which defines the model, and an encoder, which predicts the approximate posterior, jointly on the same bound.
* The bound is not the evidence. The difference is the KL divergence from the posterior to its approximation.

**Further reading.** D. P. Kingma and M. Welling, *Auto-encoding variational Bayes*, ICLR 2014, and D. J. Rezende, S. Mohamed and D. Wierstra, *Stochastic backpropagation and approximate inference in deep generative models*, ICML 2014, for the variational autoencoder. D. M. Blei, A. Kucukelbir and J. D. McAuliffe, *Variational inference: a review for statisticians*, Journal of the American Statistical Association 112, 2017. Y. Burda, R. Grosse and R. Salakhutdinov, *Importance weighted autoencoders*, ICLR 2016, for the bound with several samples. D. J. Rezende and S. Mohamed, *Variational inference with normalizing flows*, ICML 2015.
