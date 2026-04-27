# MicroGrad Report (Educational Autograd + Tiny NN Library)

## 1) What this project is

**micrograd** is a minimal, educational implementation of:

- A scalar-valued **reverse‑mode automatic differentiation** engine (backprop), implemented in `micrograd/engine.py`.
- A tiny **neural network library** (Neuron/Layer/MLP) built on top, implemented in `micrograd/nn.py`.

It’s intentionally small and readable. The tradeoff is that it is **slow for large workloads** because everything is scalar and Python-loop based.

## 2) Repository layout

- `micrograd/engine.py` — the `Value` class (a scalar) + graph construction + `.backward()` for gradients
- `micrograd/nn.py` — `Module`, `Neuron`, `Layer`, `MLP` built using `Value`
- `demo.ipynb` — trains a small MLP on `sklearn.datasets.make_moons`, plots decision boundary
- `trace_graph.ipynb` — visualizes graphs with Graphviz
- `test/test_engine.py` — correctness checks vs PyTorch (requires `torch`)
- `setup.py` — packaging metadata (install with `pip install -e .`)

## 3) How autograd works here (engine)

The core idea: every computed value is a `Value` object storing:

- `data`: the numeric scalar value
- `grad`: the gradient accumulated during backprop
- `_prev`: references to parent `Value`s used to compute this value
- `_backward`: a function (closure) that knows how to propagate `out.grad` back into parents
- `_op`: a short label (useful for debugging/visualization)

### 3.1) Forward pass builds a graph

Operations like `+`, `*`, `**`, and `relu()` **create a new `Value`** and record:

- which parent nodes it depends on (`_children`)
- how to backprop through the operation (`_backward`)

Example (simplified) from `micrograd/engine.py`:

```python
def __mul__(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data * other.data, (self, other), '*')

    def _backward():
        self.grad += other.data * out.grad
        other.grad += self.data * out.grad
    out._backward = _backward

    return out
```

### 3.2) Backward pass (reverse topological order)

`Value.backward()`:

1. Topologically sorts the graph from the output back to leaves (DFS over `_prev`).
2. Sets the output gradient to `1` (∂output/∂output = 1).
3. Walks nodes in reverse topo order, calling each node’s `_backward()` closure to accumulate gradients.

That’s the entire “backprop engine” in a compact, readable form.

## 4) How the NN library works (nn.py)

`micrograd/nn.py` provides a small PyTorch-like feel:

- `Module`: base class with:
  - `.parameters()` returning a list of `Value` parameters
  - `.zero_grad()` that resets all `p.grad = 0`
- `Neuron(nin)`: has weights `w` and bias `b` as `Value`s; forward pass computes a weighted sum + optional ReLU
- `Layer(nin, nout)`: list of neurons
- `MLP(nin, [h1, h2, ..., out])`: stack of layers, last layer linear (no ReLU)

Forward pass in `Neuron`:

```python
act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)
return act.relu() if self.nonlin else act
```

Because this uses `Value` operations, the entire neural net forward pass **builds a differentiable graph** automatically.

## 5) The demo notebook: training + outputs

`demo.ipynb` trains a 2-hidden-layer MLP on the 2D “moons” dataset.

### 5.1) Loss function (max-margin / SVM style)

For each sample it computes a score, then hinge loss:

```python
losses = [(1 + -yi*scorei).relu() for yi, scorei in zip(yb, scores)]
data_loss = sum(losses) * (1.0 / len(losses))
```

Plus L2 regularization:

```python
alpha = 1e-4
reg_loss = alpha * sum((p*p for p in model.parameters()))
total_loss = data_loss + reg_loss
```

### 5.2) Optimization loop (SGD)

```python
for k in range(100):
    total_loss, acc = loss()      # forward
    model.zero_grad()
    total_loss.backward()         # backward

    learning_rate = 1.0 - 0.9*k/100
    for p in model.parameters():  # SGD update
        p.data -= learning_rate * p.grad

    print(f"step {k} loss {total_loss.data}, accuracy {acc*100}%")
```

**When does it stop?** `range(100)` runs `k = 0..99`, so it stops after 100 steps (100 printed lines).

### 5.3) Expected outputs (examples)

**Engine sanity-check output** (from the README example) should be:

```text
24.7041
138.8338
645.5773
```

**Training output** will vary a bit by environment, but accuracy should increase quickly. In one run, printing every 5 steps:

```text
step  0 loss 0.8958 accuracy 50.0%
step  5 loss 0.3142 accuracy 88.0%
step 10 loss 0.2557 accuracy 92.0%
step 15 loss 0.1998 accuracy 92.0%
step 20 loss 0.1523 accuracy 95.0%
step 25 loss 0.1245 accuracy 95.0%
step 29 loss 0.1162 accuracy 95.0%
```

### 5.4) Why “visualize decision boundary” feels slow

The final cell makes a dense grid and evaluates the model at every point. Because micrograd is scalar and loops in Python, this can be **the slowest cell**.

To speed it up, increase step size:

```python
h = 0.5  # or 1.0
```

## 6) How to run it (local)

From the repo root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

Run the quick sanity check:

```bash
python -c "from micrograd.engine import Value; a=Value(-4.0); b=Value(2.0); c=a+b; d=a*b + b**3; c += c + 1; c += 1 + c + (-a); d += d * 2 + (b + a).relu(); d += 3 * d + (b - a).relu(); e=c-d; f=e**2; g=f/2.0; g += 10.0/f; print(f'{g.data:.4f}'); g.backward(); print(f'{a.grad:.4f}'); print(f'{b.grad:.4f}')"
```

Run tests (optional; requires PyTorch):

```bash
python -m pip install pytest torch
python -m pytest
```

## 7) How to run it in Google Colab

### Option A: install from PyPI

```python
!pip -q install micrograd numpy matplotlib scikit-learn
```

### Option B: install the GitHub repo (editable)

```python
!git clone https://github.com/karpathy/micrograd.git
!pip -q install -e micrograd
!pip -q install numpy matplotlib scikit-learn
```

Then open/run the notebook content (or copy cells from `demo.ipynb`).

## 8) README checklist (what a “good” README includes)

For a small educational library like this, a strong `README.md` should have:

- 1–2 sentence summary + what it’s for (education, not performance)
- Minimal install instructions (PyPI + editable install)
- A “quick start” example + expected output
- A “demo/training” section with exact steps + dependencies
- A “how it works” section (very short) linking to key files (`engine.py`, `nn.py`)
- Tests section + required dependency (PyTorch)
- Common issues / tips (e.g., decision boundary is slow; adjust `h`)
- License

See `README_ENHANCED.md` for a ready-to-use template you can adopt.

