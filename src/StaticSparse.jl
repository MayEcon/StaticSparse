"""
    StaticSparse

Linear algebra on families of sparse matrices that all share one sparsity
pattern. The pattern (CSC `colptr` + `rowval`) is stored once in an immutable
[`SparsePattern`](@ref); each [`SharedSparseMatrix`](@ref) holds only a
reference to that pattern plus its own vector of stored values. Addition,
scaling and linear combinations are therefore plain vector operations on the
values, and a symbolic factorization computed once can be reused for every
matrix in the family (see [`PatternFactorization`](@ref)).

Storage is generic (`AbstractVector`), so the same types hold CPU `Vector`s or
GPU `CuVector`s. CUDA support lives in the `StaticSparseCUDAExt` extension and
loads automatically with `using CUDA`.
"""
module StaticSparse

using LinearAlgebra
using SparseArrays
using SparseArrays: AbstractSparseMatrixCSC, getcolptr
import Adapt

export SparsePattern, SharedSparseMatrix, SharedSparseBatch, batchsize, matsize,
       pattern, with_values, samepattern, checkpattern,
       share_pattern, project, as_sparsecsc,
       lincomb, lincomb!, map_nonzeros, map_nonzeros!,
       convert_indices, adapt_shared,
       TransposePlan, transpose_values, transpose_values!,
       PatternFactorization, factorize_pattern, refactor!,
       cusparse

include("pattern.jl")
include("matrix.jl")
include("arithmetic.jl")
include("batch.jl")
include("diagonal.jl")
include("rowvec.jl")
include("transpose.jl")
include("factorization.jl")
include("device.jl")

"""
    cusparse(A::SharedSparseMatrix)

Zero-copy `CUDA.CUSPARSE.CuSparseMatrixCSC` view of a GPU-resident matrix
(shares the pattern's index vectors and `A`'s values). Defined when CUDA.jl is
loaded. Do not change its structure.
"""
function cusparse end

end # module
