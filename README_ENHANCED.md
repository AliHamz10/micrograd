# micrograd (enhanced README)

A tiny, educational scalar-valued autograd engine (reverse‑mode autodiff / backprop) with a small PyTorch‑like neural network API on top. This project is designed for **learning**: it’s small and readable, but not optimized for speed.

## What’s inside

- `micrograd/engine.py`: `Value` scalar + autograd graph + `.backward()`
- `micrograd/nn.py`: `Neuron`, `Layer`, `MLP` built on `Value`
- `demo.ipynb`: trains a small MLP on `make_moons`, plots decision boundary
- `trace_graph.ipynb`: Graphviz-based graph visualization
- `test/test_engine.py`: compares gradients to PyTorch (requires `torch`)

## Installation

### Option A: install from PyPI

```bash
pip install micrograd
```

### Option B: install this repo (editable, for development)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

## Quick start (autograd)

```python
from micrograd.engine import Value

a = Value(-4.0)
b = Value(2.0)
c = a + b
d = a * b + b**3
c += c + 1
c += 1 + c + (-a)
d += d * 2 + (b + a).relu()
d += 3 * d + (b - a).relu()
e = c - d
f = e**2
g = f / 2.0
g += 10.0 / f
print(f'{g.data:.4f}')  # 24.7041
g.backward()
print(f'{a.grad:.4f}')  # 138.8338
print(f'{b.grad:.4f}')  # 645.5773
```

## Demo: train a tiny MLP

The notebook `demo.ipynb` trains an MLP classifier on a toy 2D dataset:

```bash
python -m pip install jupyter numpy matplotlib scikit-learn
jupyter notebook
```

Open `demo.ipynb` and run all cells.

### Tip: decision boundary can be slow

The final cell evaluates the model on a 2D grid; because this library is scalar-based, it can be the slowest part.

Make it faster by increasing `h` (fewer grid points):

```python
h = 0.5  # or 1.0
```

## Visualization (Graphviz)

`trace_graph.ipynb` uses Graphviz to draw the computation graph.

```bash
python -m pip install graphviz
```

You also need the Graphviz system binary (`dot`):

- macOS: `brew install graphviz`
- Ubuntu/Debian: `sudo apt-get install graphviz`

## Tests

The tests compare gradients against PyTorch:

```bash
python -m pip install pytest torch
python -m pytest
```

## Running in Google Colab

PyPI install:

```python
!pip -q install micrograd numpy matplotlib scikit-learn
```

Or use the latest GitHub version:

```python
!git clone https://github.com/karpathy/micrograd.git
!pip -q install -e micrograd
!pip -q install numpy matplotlib scikit-learn
```

## License

MIT

