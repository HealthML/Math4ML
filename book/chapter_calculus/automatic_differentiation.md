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
# Backpropagation and automatic differentiation

In the last section we used the chain rule to differentiate a loss through a layer of tanh basis functions, and we did so by hand. For a network with many layers nobody derives gradients by hand. Software does it, by a method called **automatic differentiation**.

Automatic differentiation is not numerical differentiation by finite differences, which is approximate and needs one evaluation of the function for every input dimension. It is not symbolic differentiation either, which manipulates formulas. It applies the chain rule to the sequence of elementary operations that a program carries out, and it does so with numbers. Two observations make it work:

1. The chain rule turns a composition of functions into a product of Jacobians.
2. We almost never need this product itself, only its product with a vector, and the order in which we multiply decides the cost.

## A composition and its Jacobians

Consider a function that is built from $L$ simpler ones,

$$
f = f_L \circ f_{L-1} \circ \dots \circ f_1, \qquad \mathbf{x}_0 = \mathbf{x}, \quad \mathbf{x}_k = f_k(\mathbf{x}_{k-1}),
$$

where $f_k$ maps $\mathbb{R}^{d_{k-1}}$ to $\mathbb{R}^{d_k}$. Applying the {prf:ref}`chain rule <chain-rule>` repeatedly, the Jacobian of $f$ is the product of the Jacobians of the parts, each evaluated at the intermediate value that it receives:

$$
\mathbf{J}_f(\mathbf{x}) = \mathbf{J}_{f_L}(\mathbf{x}_{L-1})\,\cdots\,\mathbf{J}_{f_2}(\mathbf{x}_1)\,\mathbf{J}_{f_1}(\mathbf{x}_0) .
$$

We abbreviate the factors as $\mathbf{J}_L, \dots, \mathbf{J}_1$. Multiplying these matrices is expensive, and for a network with millions of parameters they would not even fit into memory. Fortunately we can avoid it.

## Forward mode and reverse mode

There are two natural questions about a Jacobian, and each is answered by a product with a vector.

**How does the output change if we move the input in direction $\mathbf{v}$?** The answer is the **Jacobian-vector product**

$$
\mathbf{J}_f(\mathbf{x})\,\mathbf{v} = \mathbf{J}_L\big(\cdots\big(\mathbf{J}_2\,(\mathbf{J}_1\mathbf{v})\big)\big) .
$$

We evaluate it from the right. The perturbation is pushed through the layers in the same order as the input itself, so it can be computed alongside $f(\mathbf{x})$. This is called **forward mode**.

**How sensitive is a weighted combination $\mathbf{u}^{\!\top\!}f(\mathbf{x})$ of the outputs to each input?** The answer is the **vector-Jacobian product**

$$
\mathbf{u}^{\!\top\!}\mathbf{J}_f(\mathbf{x}) = \big(\big((\mathbf{u}^{\!\top\!}\mathbf{J}_L)\,\mathbf{J}_{L-1}\big)\cdots\big)\,\mathbf{J}_1 .
$$

We evaluate it from the left. The sensitivity is pulled back through the layers from the output to the input. This is called **reverse mode**. Since $\mathbf{J}_k$ is evaluated at $\mathbf{x}_{k-1}$, we first need a forward pass that computes and stores all intermediate values.

In both cases we only ever multiply a matrix with a vector. Moreover, we never have to write down $\mathbf{J}_k$. For a linear layer $f_k(\mathbf{x}) = \mathbf{W}\mathbf{x}$ the two products are $\mathbf{W}\mathbf{v}$ and $\mathbf{W}^{\!\top\!}\mathbf{u}$. For a function that is applied to each component, such as $\tanh$, the Jacobian is diagonal and both products multiply each component by a derivative. Either product costs about as much as evaluating the layer. This gives the following costs for a function $f : \mathbb{R}^n \to \mathbb{R}^m$, measured in evaluations of $f$:

| We want | Forward mode | Reverse mode |
| --- | --- | --- |
| one directional derivative $\mathbf{J}_f\mathbf{v}$ | about 1 | about $m$ |
| the gradient of a scalar function ($m = 1$) | about $n$ | about 1 |
| the full Jacobian | about $n$ | about $m$ |

Two entries of this table matter for the rest of the book.

**Gradients are cheap.** A loss function has millions of inputs, the parameters, and a single output. Choosing $\mathbf{u} = 1$ in reverse mode gives $\mathbf{J}_f(\mathbf{x})^{\!\top\!} = \nabla f(\mathbf{x})$, the complete gradient, at the cost of a small number of function evaluations, no matter how many parameters there are. Finite differences would need $n + 1$ evaluations. Without this fact it would be hopeless to train large models with gradient descent.

**Full Jacobians are expensive.** If $f$ maps $\mathbb{R}^n$ to $\mathbb{R}^n$, its Jacobian needs $n$ passes in either mode. Its determinant, which measures the {doc}`local change of volume <jacobian>`, costs another $\mathcal{O}(n^3)$ operations. Models that need the Jacobian determinant of a network therefore have to be built so that it can be obtained without computing the Jacobian. We will see how in the section on {doc}`normalizing flows <../chapter_generative/normalizing_flows>`.

## Backpropagation

**Backpropagation** is reverse mode, applied to a network of layers. Consider a network with input $\mathbf{h}_0 = \mathbf{x}$ and

$$
\mathbf{a}_k = \mathbf{W}_k\mathbf{h}_{k-1} + \mathbf{b}_k, \qquad \mathbf{h}_k = \sigma(\mathbf{a}_k) \qquad (k = 1, \dots, L),
$$

where the function $\sigma$ is applied to each component. The loss $\ell$ is a function of the last layer $\mathbf{a}_L$, for example $\ell = \frac{1}{2}\|\mathbf{a}_L - \mathbf{y}\|_2^2$. We want the gradient of the loss with respect to all weight matrices $\mathbf{W}_k$ and bias vectors $\mathbf{b}_k$.

:::{prf:proposition} Backpropagation
:label: prop-backpropagation
:nonumber:

Let $\boldsymbol{\delta}_k = \nabla_{\mathbf{a}_k}\ell$ denote the gradient of the loss with respect to $\mathbf{a}_k$. Then

$$
\boldsymbol{\delta}_k = \sigma'(\mathbf{a}_k) \odot \left(\mathbf{W}_{k+1}^{\!\top\!}\boldsymbol{\delta}_{k+1}\right) \qquad (k = L-1, \dots, 1),
$$

where $\sigma'$ is applied to each component and $\odot$ is the product of two vectors component by component. The gradients with respect to the parameters are

$$
\nabla_{\mathbf{b}_k}\ell = \boldsymbol{\delta}_k, \qquad \nabla_{\mathbf{W}_k}\ell = \boldsymbol{\delta}_k\,\mathbf{h}_{k-1}^{\!\top\!} \qquad (k = 1, \dots, L).
$$
:::

:::{prf:proof}
The layer $\mathbf{a}_{k+1} = \mathbf{W}_{k+1}\,\sigma(\mathbf{a}_k) + \mathbf{b}_{k+1}$ is a function of $\mathbf{a}_k$ with Jacobian $\mathbf{W}_{k+1}\operatorname{diag}(\sigma'(\mathbf{a}_k))$. The loss depends on $\mathbf{a}_k$ only through $\mathbf{a}_{k+1}$. By the chain rule, its gradient with respect to $\mathbf{a}_k$ is the transposed Jacobian times the gradient with respect to $\mathbf{a}_{k+1}$:

$$
\boldsymbol{\delta}_k = \operatorname{diag}(\sigma'(\mathbf{a}_k))\,\mathbf{W}_{k+1}^{\!\top\!}\boldsymbol{\delta}_{k+1} = \sigma'(\mathbf{a}_k) \odot \left(\mathbf{W}_{k+1}^{\!\top\!}\boldsymbol{\delta}_{k+1}\right) .
$$

For the parameters we use that $\mathbf{a}_k = \mathbf{W}_k\mathbf{h}_{k-1} + \mathbf{b}_k$, where $\mathbf{h}_{k-1}$ does not depend on the parameters of layer $k$. Changing $\mathbf{b}_k$ by a small vector changes $\mathbf{a}_k$ by the same vector, so the gradients with respect to $\mathbf{b}_k$ and $\mathbf{a}_k$ agree. Changing $\mathbf{W}_k$ by a small matrix $\mathbf{H}$ changes $\mathbf{a}_k$ by $\mathbf{H}\mathbf{h}_{k-1}$, and hence the loss, to first order, by $\boldsymbol{\delta}_k^{\!\top\!}\mathbf{H}\mathbf{h}_{k-1}$.
This expression is linear in $\mathbf{H}$, and by {prf:ref}`rule (ii) for gradients with respect to a matrix <prop-matrix-gradients>` its gradient is $\boldsymbol{\delta}_k\mathbf{h}_{k-1}^{\!\top\!}$. Hence $\nabla_{\mathbf{W}_k}\ell = \boldsymbol{\delta}_k\mathbf{h}_{k-1}^{\!\top\!}$.
:::

The algorithm therefore has two phases:

1. **Forward pass.** Compute $\mathbf{a}_1, \mathbf{h}_1, \dots, \mathbf{a}_L$ and the loss, and keep the intermediate values.
2. **Backward pass.** Start with $\boldsymbol{\delta}_L = \nabla_{\mathbf{a}_L}\ell$, which is $\mathbf{a}_L - \mathbf{y}$ for the squared error. Go backwards through the layers, and at each layer read off the gradients of its parameters.

The forward pass multiplies with each $\mathbf{W}_k$ once, the backward pass multiplies with each $\mathbf{W}_k^{\!\top\!}$ once. All gradients together cost about twice as much as computing the loss.

The model of the previous section is the case $L = 2$ with $\sigma = \tanh$ in the first layer and no nonlinearity in the second. The gradient that we derived there is what the proposition gives, with one difference: backpropagation reuses the stored values $\mathbf{h}_k$ and $\boldsymbol{\delta}_{k+1}$, whereas our implementation computed some of them several times.

## Automatic differentiation in practice

Libraries such as PyTorch record every elementary operation of the forward pass, together with a rule for its vector-Jacobian product. Calling `backward()` on the result then runs the backward pass through this record. We do not have to derive anything, and the rules compose for any program, not only for layered networks.

The following code computes the gradients of a two-layer network twice: with the formulas of the proposition and with PyTorch. This is the first time that we use PyTorch in this book. From here on we use it whenever we need gradients of functions that are tedious to differentiate by hand.

```{code-cell} ipython3
import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

d_in, d_hidden, d_out = 3, 5, 2
W1 = torch.randn(d_hidden, d_in, requires_grad=True)
b1 = torch.randn(d_hidden, requires_grad=True)
W2 = torch.randn(d_out, d_hidden, requires_grad=True)
b2 = torch.randn(d_out, requires_grad=True)
x, y = torch.randn(d_in), torch.randn(d_out)

# forward pass: keep the intermediate values
a1 = W1 @ x + b1
h1 = torch.tanh(a1)
a2 = W2 @ h1 + b2
loss = 0.5 * torch.sum((a2 - y)**2)

# backward pass by hand, with the formulas of the proposition
with torch.no_grad():
    delta2 = a2 - y
    delta1 = (1 - h1**2) * (W2.T @ delta2)        # tanh' = 1 - tanh^2
    by_hand = {"W1": torch.outer(delta1, x), "b1": delta1,
               "W2": torch.outer(delta2, h1), "b2": delta2}

# backward pass by automatic differentiation
loss.backward()
for name, parameter in [("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2)]:
    difference = (parameter.grad - by_hand[name]).abs().max().item()
    print(f"{name}: largest difference between the two gradients = "
          f"{difference:.1e}")
```

The second experiment measures the cost of a full Jacobian. For a network $f : \mathbb{R}^n \to \mathbb{R}^n$ we time one vector-Jacobian product and the full Jacobian, which PyTorch assembles from $n$ reverse passes.

```{code-cell} ipython3
import time

def network(n, depth=3):
    layers = []
    for _ in range(depth):
        layers += [torch.nn.Linear(n, n), torch.nn.Tanh()]
    return torch.nn.Sequential(*layers)

rows = ["   n    one VJP    full Jacobian    ratio"]
for n in [50, 100, 200, 400]:
    f = network(n)
    x = torch.randn(n, requires_grad=True)
    u = torch.randn(n)

    torch.autograd.grad(f(x), x, grad_outputs=u)      # warm-up, not timed

    start = time.perf_counter()
    for _ in range(20):
        torch.autograd.grad(f(x), x, grad_outputs=u)      # u^T J
    t_vjp = (time.perf_counter() - start) / 20

    start = time.perf_counter()
    J = torch.autograd.functional.jacobian(f, x)          # n reverse passes
    t_jacobian = time.perf_counter() - start

    ratio = t_jacobian / t_vjp
    rows.append(f"{n:4d}   {1e3 * t_vjp:6.2f} ms   "
                f"{1e3 * t_jacobian:9.2f} ms   {ratio:6.0f}")
print("\n".join(rows))
```

The time for one vector-Jacobian product grows slowly with $n$. The time for the full Jacobian grows much faster, because the number of passes grows with $n$ as well. The exact numbers depend on the machine.

## Minibatches

There is one more reason why gradients are affordable. In machine learning the loss is an average over $N$ training examples,

$$
L(\boldsymbol{\theta}) = \frac{1}{N}\sum_{i=1}^N \ell_i(\boldsymbol{\theta}), \qquad \nabla L(\boldsymbol{\theta}) = \frac{1}{N}\sum_{i=1}^N \nabla\ell_i(\boldsymbol{\theta}),
$$

so that one exact gradient requires a forward and a backward pass for every example. Instead, we can draw a small random subset $B \subset \{1, \dots, N\}$ of the examples, a **minibatch**, and use

$$
\mathbf{g}_B = \frac{1}{|B|}\sum_{i \in B} \nabla\ell_i(\boldsymbol{\theta}) .
$$

Each example is equally likely to be drawn, so the average of $\mathbf{g}_B$ over all possible minibatches is the exact gradient $\nabla L(\boldsymbol{\theta})$. A single $\mathbf{g}_B$ is a noisy version of it that costs $|B|$ instead of $N$ passes. Gradient descent with $\mathbf{g}_B$ in place of the gradient is called **stochastic gradient descent**:

$$
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta\,\mathbf{g}_B .
$$

How good such an estimate is, and why its error shrinks with the size of the minibatch, are questions about random variables. We return to them in the section on {doc}`Monte Carlo estimation <../chapter_probability/monte_carlo>`.

## Summary

* The chain rule expresses the derivative of a composition as a product of Jacobians. Automatic differentiation evaluates products of this chain with a vector, layer by layer, without forming any Jacobian.
* Reverse mode, known as backpropagation for networks, computes the gradient of a scalar function at the cost of a few function evaluations, independently of the number of inputs.
* A full Jacobian of a function from $\mathbb{R}^n$ to $\mathbb{R}^n$ needs $n$ passes. Models that depend on a Jacobian determinant need additional structure.
* Minibatches replace the exact gradient of an average by a cheap random estimate.

**Further reading.** A. G. Baydin, B. A. Pearlmutter, A. A. Radul and J. M. Siskind, *Automatic differentiation in machine learning: a survey*, Journal of Machine Learning Research 18, 2018. For building and training deep networks see the online book [Dive into Deep Learning](https://d2l.ai).
