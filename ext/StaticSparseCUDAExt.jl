module StaticSparseCUDAExt

# GPU support: a SharedSparseMatrix whose pattern and values are CuVectors.
# Products go through cuSPARSE by wrapping the shared index vectors and the
# matrix's values in a CuSparseMatrixCSC *without copying*.

using StaticSparse
using StaticSparse: SharedSparseMatrix, SparsePattern
using CUDA
using CUDA.CUSPARSE: CuSparseMatrixCSC
using LinearAlgebra

const CuSSM{Tv,Ti} = SharedSparseMatrix{Tv,Ti,<:SparsePattern{Ti,<:CuVector{Ti}},<:CuVector{Tv}}

StaticSparse.cusparse(A::CuSSM{Tv,Ti}) where {Tv,Ti} =
    CuSparseMatrixCSC{Tv,Ti}(A.pattern.colptr, A.pattern.rowval, A.nzval, size(A))

const CuVecOrMat{T} = Union{CuVector{T},CuMatrix{T}}

LinearAlgebra.mul!(y::CuVecOrMat, A::CuSSM, x::CuVecOrMat, α::Number, β::Number) =
    (mul!(y, StaticSparse.cusparse(A), x, α, β); y)
LinearAlgebra.mul!(y::CuVecOrMat, A::Adjoint{<:Any,<:CuSSM}, x::CuVecOrMat, α::Number, β::Number) =
    (mul!(y, adjoint(StaticSparse.cusparse(parent(A))), x, α, β); y)
LinearAlgebra.mul!(y::CuVecOrMat, A::Transpose{<:Any,<:CuSSM}, x::CuVecOrMat, α::Number, β::Number) =
    (mul!(y, transpose(StaticSparse.cusparse(parent(A))), x, α, β); y)

_out(x::CuVector, T, m) = similar(x, T, m)
_out(x::CuMatrix, T, m) = similar(x, T, m, size(x, 2))

Base.:*(A::CuSSM, x::CuVecOrMat) =
    mul!(_out(x, promote_type(eltype(A), eltype(x)), size(A, 1)), A, x, true, false)
Base.:*(A::Adjoint{<:Any,<:CuSSM}, x::CuVecOrMat) =
    mul!(_out(x, promote_type(eltype(A), eltype(x)), size(A, 1)), A, x, true, false)
Base.:*(A::Transpose{<:Any,<:CuSSM}, x::CuVecOrMat) =
    mul!(_out(x, promote_type(eltype(A), eltype(x)), size(A, 1)), A, x, true, false)

end # module
