# Row-vector ("right") products: yᵀ = xᵀ A, e.g. updating a distribution μ' P.
#
# Out of place, `x' * A` and `transpose(x) * A` already work through
# LinearAlgebra (they compute A' * x). This file adds the in-place forms and
# the batch versions.

const _TVec = Transpose{<:Any,<:AbstractVector}
const _AVec = Adjoint{<:Any,<:AbstractVector}

"""
    mul!(transpose(y), transpose(x), A::SharedSparseMatrix, α=true, β=false)
    mul!(y', x', A::SharedSparseMatrix, α=true, β=false)

In-place row-vector product `yᵀ = α xᵀ A + β yᵀ` (or with adjoints). Computed
as `mul!(y, transpose(A), x, α, β)`, so it uses the same kernel as `A' * x`
(SparseArrays on the CPU, cuSPARSE on the GPU) and does not allocate.
"""
function LinearAlgebra.mul!(y::_TVec, x::_TVec, A::SSM, α::Number, β::Number)
    mul!(parent(y), transpose(A), parent(x), α, β)
    return y
end
function LinearAlgebra.mul!(y::_AVec, x::_AVec, A::SSM, α::Number, β::Number)
    mul!(parent(y), adjoint(A), parent(x), conj(α), conj(β))
    return y
end
LinearAlgebra.mul!(y::_TVec, x::_TVec, A::SSM) = mul!(y, x, A, true, false)
LinearAlgebra.mul!(y::_AVec, x::_AVec, A::SSM) = mul!(y, x, A, true, false)

# --- batches ---------------------------------------------------------------------------
"""
    transpose(x) * B::SharedSparseBatch -> K × n matrix
    x' * B
    mul!(Y::AbstractMatrix, transpose(x), B, α=true, β=false)

Row-vector product with every matrix of the batch: row `k` of the result is
`xᵀ B[k]` (or `x' B[k]`). `Y` must be `K × n`.
"""
function LinearAlgebra.mul!(Y::AbstractMatrix, x::Union{_TVec,_AVec}, B::SSB, α::Number, β::Number)
    m, n = matsize(B)
    K = batchsize(B)
    length(parent(x)) == m || throw(DimensionMismatch("row vector has length $(length(parent(x))) but matrices have $m rows"))
    size(Y) == (K, n) || throw(DimensionMismatch("Y must be $K×$n, got $(size(Y))"))
    # x' A = transpose(conj(x)) A, so both cases reduce to transpose products.
    v = x isa _TVec ? parent(x) : conj(parent(x))
    if Y isa StridedMatrix && v isa StridedVector && B.values isa Array
        # CPU: write each row of Y directly (strided view, no allocation for transpose(x))
        for k in 1:K
            mul!(view(Y, k, :), transpose(B[k]), v, α, β)
        end
    else
        # Device storage: contiguous n × K workspace, then one transpose.
        T = similar(Y, n, K)
        for k in 1:K
            mul!(view(T, :, k), transpose(B[k]), v, true, false)
        end
        Y .= α .* permutedims(T) .+ β .* Y
    end
    return Y
end
LinearAlgebra.mul!(Y::AbstractMatrix, x::Union{_TVec,_AVec}, B::SSB) = mul!(Y, x, B, true, false)

Base.:*(x::Union{_TVec,_AVec}, B::SSB) =
    mul!(similar(B.values, promote_type(eltype(x), eltype(B.values)), batchsize(B), matsize(B)[2]), x, B, true, false)
