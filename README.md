# StaticSparse.jl

Linear algebra on families of sparse matrices that all share **one sparsity
pattern**, on the CPU or on a CUDA GPU.

> **Status:** v0.1, experimental. The CPU path is tested on Julia 1.10+ (CI on
> Linux and macOS). The CUDA path is implemented but not yet tested on hardware.

## Installation

StaticSparse is not registered yet. Install it from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/MayEcon/StaticSparse")
```

The pattern (CSC `colptr` + `rowval`) is stored once in an immutable
`SparsePattern`. Each `SharedSparseMatrix` holds a reference to that pattern
plus its own value vector, so:

* `A + B`, `α*A`, `lincomb(c, As)`, `axpy!`, Hadamard products … are plain
  vector operations on the values (and run unchanged on the GPU);
* a symbolic factorization is computed once and reused for every matrix
  (`factorize_pattern` / `refactor!`);
* a transpose plan computed once turns every `Aᵀ` into a single gather.

```julia
using StaticSparse, SparseArrays, LinearAlgebra

As = share_pattern([sprand(1000, 1000, 0.01) + 10I for _ in 1:50])  # common (union) pattern
P  = pattern(As[1])                     # every As[i] points at this object

B = lincomb(rand(50), As)               # one pass over values, same pattern
y = B * rand(1000)                      # SparseArrays' CSC kernel (CPU)

F = factorize_pattern(As[1])            # symbolic + numeric (UMFPACK LU)
for A in As
    refactor!(F, A)                     # numeric only, symbolic reused
    x = F \ rand(1000)
end
G = factorize_pattern(Spd; kind=:cholesky)   # Spd symmetric pos. def.; or :ldlt (CHOLMOD)
```

### Batches: many matrices as one value matrix

```julia
B = SharedSparseBatch(As)               # nnz × 50 value matrix, one pattern
L = lincomb(c, B)                       # one BLAS gemv instead of 50 passes
lincomb!(out, c, B)                     # same, no allocation
LB = lincomb(C, B)                      # K × J coefficients -> J matrices, one gemm
Y = B * x                               # n × 50: column k = B[k] * x
B[3]                                    # SharedSparseMatrix viewing column 3 (no copy)
```

### GPU

```julia
using CUDA                              # loads StaticSparseCUDAExt
P32 = convert_indices(Int32, P)         # cuSPARSE prefers Int32 indices
As32 = [with_values(P32, Float32.(nonzeros(A))) for A in As]
Pg, Ag = adapt_shared(CuArray, As32)    # pattern copied to the GPU once
y = Ag[1] * CUDA.rand(Float32, 1000)    # cuSPARSE SpMV, zero-copy wrapper
C = lincomb(rand(Float32, 50), Ag)   # values-only, on the GPU
```

`cusparse(A)` gives a zero-copy `CuSparseMatrixCSC` view for anything else
in CUDA.jl's sparse API. `adapt(CuArray, A)` / `cu(A)` also work for a single
matrix, but copy its pattern; `adapt_shared` keeps one copy for the family.

## Main API

| | |
|---|---|
| `SparsePattern(S)`, `SparsePattern(m, n, colptr, rowval)` | immutable pattern (validated on CPU) |
| `SharedSparseMatrix(S)`, `SharedSparseMatrix(P, nzval)`, `with_values` | build matrices |
| `share_pattern(mats)`, `project(P, S)` | put `SparseMatrixCSC`s on a common pattern |
| `SparseMatrixCSC(A)` (copy), `as_sparsecsc(A)` (zero-copy, CPU) | convert back |
| `+ - * / lincomb lincomb! axpy! axpby! rmul! lmul! dot norm map_nonzeros` | value arithmetic |
| `D * A`, `A * D`, `lmul!(D, A)`, `rmul!(A, D)` with `D::Diagonal` | row/column scaling, pattern kept (also for batches) |
| `A*x`, `A'*x`, `mul!(y, A, x, α, β)` | products (SparseArrays on CPU, cuSPARSE on GPU) |
| `x'*A`, `mul!(y', x', A, α, β)`, `x'*B` (batch: K × n) | row-vector products, e.g. distribution updates `μ'P` |
| `SharedSparseBatch`, `batchsize`, `matsize`, `B[k]` | K matrices as one `nnz × K` value matrix |
| `lincomb(c, B)`, `lincomb(C, B)`, `lincomb!`, `B * x`, `mul!(Y, B, x)` | batch combinations (gemv/gemm) and products |
| `TransposePlan`, `transpose_values(!)` | shared-pattern transposes |
| `factorize_pattern`, `refactor!`, `F \ b`, `ldiv!` | factorization reuse (CPU) |
| `adapt_shared`, `convert_indices`, `cusparse` | devices |

## Benchmarks (CPU)

`benchmark/bench_cpu.jl` compares against plain SparseArrays on a 5-point grid
stencil (a discretized 2-D state space), K = 20 matrices on one pattern.
Apple M3, Julia 1.12.4, one thread, n = 90,000 (nnz ≈ 449k):

| operation | SparseArrays | StaticSparse | speedup |
|---|---:|---:|---:|
| `A + B` | 1.03 ms | 72.9 µs | 14× |
| `A + B` (equal but not identical pattern objects) | 999 µs | 185 µs | 5.4× |
| linear combination of 20 (in place) | 37.8 ms | 1.85 ms | 20× |
| linear combination of 20, `SharedSparseBatch` (gemv)¹ | 40.8 ms | 1.53 ms | 27× |
| 8 linear combinations of 20, `SharedSparseBatch` (gemm)¹ | 500 ms | 3.38 ms | 148× |
| apply all 20 matrices to one `x` (`B * x`)¹ | 8.91 ms | 8.85 ms | 1.0× |
| Hadamard `A .* B` | 1.02 ms | 76.8 µs | 13× |
| `A * x`, `A' * x` | 327 µs, 227 µs | same | 1.0× |
| materialize transpose | 745 µs | 195 µs | 3.8× |
| LU: fresh `lu` vs `refactor!` | 186 ms | 122 ms | 1.5× |
| Cholesky: fresh vs `refactor!` | 56.4 ms | 39.7 ms | 1.4× |

¹ From a second run (BLAS with 4 threads); timings between runs vary by about 10–20%.

Value-only operations win by an order of magnitude, and batching the values
roughly halves a linear combination again (one gemv instead of K passes);
several combinations at once via gemm are where batches shine. Products use
the same SpMV kernel as SparseArrays, so `B * x` (K separate SpMVs) gains
nothing yet; a fused kernel that reads the pattern once for all K matrices is a
possible follow-up. Refactorization helps, but numeric factorization dominates.

```sh
julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
julia --project=benchmark benchmark/bench_cpu.jl            # N = 100 300, K = 20
julia --project=benchmark benchmark/bench_cpu.jl 100 300 700 K=50
```

## Running the tests

```sh
julia --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'     # CPU
```

GPU (on a machine with an NVIDIA GPU):

```sh
julia --project=test/gpuenv -e 'using Pkg; Pkg.develop(path="."); Pkg.add("CUDA")'
julia --project=test/gpuenv test/gpu.jl
```

## Design choices (v0.1, open to change)

1. **Pattern identity.** Operations accept two matrices if their patterns are
   the same object (O(1) check) *or* structurally equal (O(nnz) compare).
   Different patterns are an error rather than a silent union.
2. **Immutable pattern, mutable values.** `setindex!` works only at stored
   positions; structure-changing SparseArrays functions (`dropzeros!`,
   `fkeep!`, …) must not be called on these matrices.
3. **Subtype of `AbstractSparseMatrixCSC`**, so CPU code gets SparseArrays'
   indexing, printing and kernels for free.
4. **Broadcasting** (`A .+ B`) still goes through SparseArrays and returns a
   `SparseMatrixCSC`; use the value operations or `map_nonzeros` to stay on
   the shared pattern.
5. **Factorizations are CPU-only** (UMFPACK / CHOLMOD). Values are converted to
   `Float64`/`ComplexF64` and indices to `Int` when needed (one copy).
6. **GPU via cuSPARSE** (CUDA only), not a vendor-neutral KernelAbstractions
   kernel.

## License

MIT, see [LICENSE](LICENSE).
