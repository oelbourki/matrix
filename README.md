# Matrix: linear algebra from scratch, in Python and CUDA

**The core operations behind machine learning, written without NumPy or cuBLAS: once in plain Python to understand them, and once in CUDA to run them in parallel on a GPU.**

| Operation | Python | CUDA |
|---|---|---|
| Add, subtract, scale, interpolate (vectors and matrices) | Yes | GPU |
| Dot product and norms (L1, L2, infinity) | Yes | GPU, with parallel reductions |
| Matrix × vector, matrix × matrix, transpose | Yes | GPU |
| Row echelon form, rank, trace | Yes | CPU |
| Determinant and inverse, up to 4×4 | Yes | CPU |

Determinant, inverse and row reduction stay on the CPU: at these sizes, copying the data to the GPU would take longer than the calculation.

## Python

It needs Python 3.7+ and nothing else.

```python
from python.math42 import Matrix, Vector

a = Matrix([[1, 2], [3, 4]])
b = Matrix([[5, 6], [7, 8]])

print(a.mul_mat(b))        # matrix product
print(a.determinant())     # -2
print(a.inverse())
print(Vector([1, 2, 3]).dot(Vector([4, 5, 6])))
```

Run the 58 tests:

```bash
python3 python/test.py
```

## CUDA

You need an NVIDIA GPU (Turing or newer) and a CUDA Toolkit that supports it.

```bash
cd cuda
make test         # check the results against known values
make benchmark    # compare the GPU with one CPU core
```

The kernels are in [`cuda/matrix_ops.cu`](cuda/matrix_ops.cu). Each one computes many output elements at the same time, one per GPU thread. The norms and dot product combine their partial results through shared memory. Every function copies its inputs to the GPU and the result back, so it can be called from ordinary C++ code.

### Benchmark

`make benchmark` multiplies square matrices from 64×64 to 2048×2048. It prints a table with the median of 5 runs and checks that both versions agree. The GPU time includes the copies, so small matrices can be slower on the GPU.

## Limits

- Determinant and inverse stop at 4×4.
- The CUDA version uses single precision.
- This is a learning project. For real workloads, use NumPy, PyTorch or cuBLAS.

---

Started as a project of the [42](https://42.fr) curriculum, extended with the CUDA version by [Otmane El Bourki](https://oelbourki.com).
