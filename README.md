# micrograd from scratch

I built a tiny scalar-valued autograd engine and a small neural network library on top of it, from scratch, in plain Python. I followed Andrej Karpathy's lecture **"The spelled-out intro to neural networks and backpropagation: building micrograd"** from his *Neural Networks: Zero to Hero* series.

The goal is to understand **how backpropagation actually works**: no PyTorch, no NumPy magic, just numbers, a computation graph and the chain rule.

---

## Table of contents

- [What is micrograd?](#what-is-micrograd)
- [What I learned](#what-i-learned)
- [Project structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
  - [1. The `Value` object and autograd](#1-the-value-object-and-autograd)
  - [2. Building a neural network](#2-building-a-neural-network)
  - [3. Training loop](#3-training-loop)
  - [4. Visualizing the computation graph](#4-visualizing-the-computation-graph)
- [How backpropagation works here](#how-backpropagation-works-here)
- [Verifying against PyTorch](#verifying-against-pytorch)
- [Possible extensions](#possible-extensions)
- [Credits](#credits)
- [License](#license)

---

## What is micrograd?

micrograd is a minimal **automatic differentiation (autograd) engine**. Every number is wrapped in a `Value` object that remembers:

- its data (`data`)
- its gradient (`grad`)
- which `Value`s produced it (`_prev`)
- which operation produced it (`_op`)
- how to pass its gradient back to its inputs (`_backward`)

Any math expression you write builds a **directed acyclic graph (DAG)**. Calling `.backward()` on the final output runs reverse-mode autodiff (backpropagation) over that graph and fills in `.grad` for every node.

On top of the engine there is a small neural-network module (`Neuron`, `Layer`, `MLP`) with a PyTorch-like API.

---

## What I learned

- **Derivatives, intuitively**: estimating a slope numerically as `(f(x + h) - f(x)) / h`
- **The chain rule** as the core idea of backpropagation: local derivative × upstream gradient
- **Computation graphs**: how expressions become DAGs of operations
- **Gradient accumulation**: why gradients must be summed with `+=` when a node is used more than once
- **Topological sort**: making sure each node's gradient is complete before it is propagated further back
- **Activation functions** (`tanh`, `ReLU`) and their derivatives
- **Neurons, layers and MLPs** built out of scalar operations
- **Loss functions** (mean squared error) and **gradient descent**
- **Common bug**: forgetting to **zero the gradients** before each backward pass

---

## Project structure

```
Project_01/
├── micrograd/
│   ├── __init__.py      # exports Value, Neuron, Layer, MLP
│   ├── engine.py        # Value class: the autograd engine
│   └── nn.py            # Neuron, Layer, MLP
├── notebooks/
│   └── MicroGrad.ipynb  # step-by-step work following the video
├── utils/
│   ├── __init__.py
│   └── draw_graph.py    # graphviz visualization of the computation graph
├── tests/
│   └── test_engine.py   # checks gradients against PyTorch
├── pyproject.toml       # project metadata and dependencies (uv)
├── uv.lock              # pinned dependency versions
├── requirements.txt     # plain pip alternative
├── .python-version      # Python 3.14
└── README.md
```

---

## Installation

Requires **Python 3.14+**. The project is managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/muppurimalyadri4748/Projects.git
cd Projects

uv sync          # creates .venv and installs everything, including dev tools
```

<details>
<summary>Without uv (plain pip)</summary>

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
</details>

The engine itself needs only the Python standard library. The other dependencies are:

| Package | Group | Used for |
|---|---|---|
| `graphviz` | main | drawing computation graphs |
| `matplotlib` | main | plotting functions and loss curves |
| `torch` | dev | checking gradients in the tests |
| `pytest` | dev | running the tests |
| `jupyter`, `ipykernel` | dev | running the notebook |

To render graphs you also need the Graphviz system package (`sudo apt install graphviz`, `brew install graphviz`, or the Windows installer from graphviz.org).

Run code from the project root so that `micrograd` and `utils` can be imported.

> **Windows with Smart App Control:** Windows may block uv's own `.venv\Scripts\python.exe` launcher ("An Application Control policy has blocked this file", os error 4551). If so, build the venv with the python.org interpreter, whose launcher is signed, and then run `uv sync`:
>
> ```powershell
> & "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe" -m venv .venv
> uv sync
> ```
>
> Shortcuts such as `pytest.exe` and `jupyter.exe` get blocked too, so run tools through Python instead: `uv run python -m pytest`, `uv run python -m jupyter lab`.

---

## Usage

### 1. The `Value` object and autograd

```python
from micrograd.engine import Value

a = Value(2.0)
b = Value(-3.0)
c = Value(10.0)

e = a * b          # -6.0
d = e + c          #  4.0
f = Value(-2.0)
L = d * f          # -8.0

L.backward()

print(L.data)      # -8.0
print(a.grad)      #  6.0   (dL/da = f * b)
print(b.grad)      # -4.0   (dL/db = f * a)
print(c.grad)      # -2.0   (dL/dc = f)
```

Supported operations:

| Operation | Example |
|---|---|
| Addition | `a + b`, `a + 2` |
| Multiplication | `a * b`, `3 * a` |
| Power (int/float exponent) | `a ** 2` |
| Division | `a / b` (done as `a * b**-1`) |
| Subtraction | `a - b`, `5 - a` |
| Negation | `-a` (done as `a * -1`) |
| Exponential | `a.exp()` |
| Activations | `a.tanh()`, `a.relu()` |

### 2. Building a neural network

```python
from micrograd.nn import MLP

# 3 inputs -> two hidden layers of 4 neurons -> 1 output
model = MLP(3, [4, 4, 1])

x = [2.0, 3.0, -1.0]
out = model(x)
print(out)                      # Value(data=...)
print(len(model.parameters()))  # 41
```

- **Neuron**: `tanh(w · x + b)`
- **Layer**: a list of independent neurons
- **MLP**: a sequence of layers

### 3. Training loop

A tiny binary-classification dataset from the lecture:

```python
xs = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
]
ys = [1.0, -1.0, -1.0, 1.0]   # targets

model = MLP(3, [4, 4, 1])
learning_rate = 0.05

for step in range(100):
    # forward pass
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

    # zero the gradients (easy to forget!)
    for p in model.parameters():
        p.grad = 0.0

    # backward pass
    loss.backward()

    # gradient descent update
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if step % 10 == 0:
        print(f"step {step:3d} | loss {loss.data:.4f}")

print([round(y.data, 3) for y in ypred])   # should be close to [1, -1, -1, 1]
```

### 4. Visualizing the computation graph

```python
from micrograd.engine import Value
from utils.draw_graph import draw_dot

x = Value(1.0, label='x')
y = (x * 2 + 1).tanh()
y.backward()

dot = draw_dot(y)   # graphviz diagram with each node's label, data and grad
dot                 # in a notebook this displays the graph inline
# dot.render('graph', view=True)   # outside a notebook, write an SVG and open it
```

---

## How backpropagation works here

1. **Forward pass**: every operation creates a new `Value` and stores its parents plus a small `_backward` function holding the **local derivative** rule.
2. **Topological sort**: `backward()` orders all nodes so that every node comes after everything it depends on.
3. **Seed**: the output's gradient is set to `1.0` (dL/dL = 1).
4. **Reverse pass**: nodes are visited in reverse topological order and each `_backward()` pushes gradient to its parents using the chain rule:

```
child.grad += local_derivative * out.grad
```

Local derivatives used:

| Operation | Rule |
|---|---|
| `out = a + b` | `a.grad += out.grad`, `b.grad += out.grad` |
| `out = a - b` | `a.grad += out.grad`, `b.grad -= out.grad` |
| `out = a * b` | `a.grad += b.data * out.grad`, `b.grad += a.data * out.grad` |
| `out = a ** n` | `a.grad += n * a.data ** (n - 1) * out.grad` |
| `out = tanh(a)` | `a.grad += (1 - out.data ** 2) * out.grad` |
| `out = exp(a)` | `a.grad += out.data * out.grad` |
| `out = relu(a)` | `a.grad += (out.data > 0) * out.grad` |

Gradients use `+=` because a `Value` can be used in several places (for example `b = a + a`), and the contributions from every path have to be added together.

---

## Verifying against PyTorch

The test file builds the same expression in micrograd and in PyTorch and checks that the forward values and gradients match:

```bash
uv run python -m pytest tests/
```

```python
import torch
from micrograd.engine import Value

# micrograd
x = Value(-4.0)
z = 2 * x + 2 + x
q = z.relu() + z * x
y = (q * q).tanh()
y.backward()

# PyTorch
xt = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
zt = 2 * xt + 2 + xt
qt = zt.relu() + zt * xt
yt = (qt * qt).tanh()
yt.backward()

assert abs(y.data - yt.item()) < 1e-6
assert abs(x.grad - xt.grad.item()) < 1e-6
```

---

## Possible extensions

- [ ] Add more activations (sigmoid, leaky ReLU)
- [ ] Add a `log` operation and a cross-entropy loss
- [ ] Learning-rate decay
- [ ] Train on a 2D dataset such as `sklearn.datasets.make_moons` with an SVM-style max-margin loss and plot the decision boundary
- [ ] Mini-batches and L2 regularization
- [ ] Extend the engine from scalars to tensors

---

## Credits

- **Andrej Karpathy**: [YouTube channel](https://www.youtube.com/@AndrejKarpathy), *Neural Networks: Zero to Hero* series
- Lecture: *The spelled-out intro to neural networks and backpropagation: building micrograd*
- Original repository: [karpathy/micrograd](https://github.com/karpathy/micrograd)

I wrote this implementation myself while following the lecture, for learning purposes. All credit for the original design goes to Andrej Karpathy.

---

## License

MIT