# Generative Models and Approximate Inference

In this chapter the three parts of the book meet. Our goal is the task from the {doc}`first chapter <../chapter_ml_basics/density_estimation>`: to fit a flexible probability density $p_{\boldsymbol{\theta}}$ to data by maximum likelihood, in such a way that we can evaluate it and draw samples from it.

The obstacle is normalization. A density has to integrate to one, and for a flexible function in many dimensions this integral cannot be computed. The models of this chapter are three ways around the obstacle:

1. **Normalizing flows** keep the density exact. They transform simple noise by invertible functions, and the change of variables formula tells us the density of the result.
2. **Latent-variable models** explain the data by unobserved variables. Their density is an integral that cannot be computed, and we replace it by a lower bound. Making this bound tight is a problem of **approximate inference**, and optimizing over the distribution that appears in the bound requires derivatives with respect to functions, the **calculus of variations**. The variational autoencoder is the model that results.
3. **Continuous-time flows** let noise move to data along a velocity field. With **flow matching**, the velocity field is learned by least-squares regression.

A coupling flow, a mixture of Gaussians and a continuous-time flow are fitted to the same data set, the two moons, so that their likelihoods can be compared. Every implementation is tested against something that we know exactly: a density has to integrate to one, the EM algorithm must not decrease the likelihood, and for a linear model the evidence is available in closed form.

We use the following conventions throughout the chapter. Data are denoted by $\mathbf{x}$ and noise or unobserved variables by $\mathbf{z}$. Logarithms are natural, so log-likelihoods are measured in nats. Where time appears, noise is at time $0$ and data at time $1$.

```{tableofcontents}
```
