"""
    SharedSparseBatch(P::SparsePattern, values::AbstractMatrix)
    SharedSparseBatch(mats)                       # from SharedSparseMatrix values on one pattern
    SharedSparseBatch(P, K, T=Float64)            # K zero matrices

`K` sparse matrices on one shared pattern, stored as a single `nnz × K` value
matrix: column `k` holds the stored values of matrix `k`.

Because the values form one dense matrix, a linear combination of all `K`
matrices is one matrix-vector product (`values * c`, BLAS `gemv` on the CPU,
cuBLAS on the GPU), and `J` combinations at once are one matrix-matrix product.

`B[k]` is the `k`-th matrix as a `SharedSparseMatrix` whose values are a *view*
into column `k` (no copy; writing to it writes into the batch).
"""
struct SharedSparseBatch{Tv,Ti<:Integer,P<:SparsePattern{Ti},M<:AbstractMatrix{Tv}}
    pattern::P
    values::M
    function SharedSparseBatch(P::SparsePattern{Ti}, values::AbstractMatrix{Tv}) where {Tv,Ti}
        size(values, 1) == nnz(P) ||
            throw(DimensionMismatch("pattern has $(nnz(P)) stored entries but values has $(size(values, 1)) rows"))
        new{Tv,Ti,typeof(P),typeof(values)}(P, values)
    end
end

const SSB = SharedSparseBatch

function SharedSparseBatch(mats::AbstractVector{<:SSM})
    isempty(mats) && throw(ArgumentError("need at least one matrix"))
    A1 = first(mats)
    _checkpatterns(A1, mats)
    T = mapreduce(eltype, promote_type, mats)
    V = similar(A1.nzval, T, nnz(A1), length(mats))
    for (k, A) in enumerate(mats)
        copyto!(view(V, :, k), A.nzval)
    end
    return SSB(A1.pattern, V)
end

SharedSparseBatch(P::SparsePattern, K::Integer, ::Type{T}=Float64) where {T} =
    SSB(P, zeros(T, nnz(P), K))

pattern(B::SSB) = B.pattern
_pat(B::SSB) = B.pattern

"""
    batchsize(B::SharedSparseBatch)

Number of matrices `K` in the batch (also `length(B)`).
"""
batchsize(B::SSB) = size(B.values, 2)
Base.length(B::SSB) = batchsize(B)
Base.IteratorEltype(::Type{<:SSB}) = Base.EltypeUnknown()
Base.firstindex(B::SSB) = 1
Base.lastindex(B::SSB) = batchsize(B)
Base.keys(B::SSB) = Base.OneTo(batchsize(B))
SparseArrays.nnz(B::SSB) = nnz(B.pattern)

"""
    matsize(B::SharedSparseBatch)

`(m, n)`, the size of each matrix in the batch.
"""
matsize(B::SSB) = size(B.pattern)

Base.getindex(B::SSB, k::Integer) = SSM(B.pattern, view(B.values, :, k))
function Base.setindex!(B::SSB, A::SSM, k::Integer)
    checkpattern(B, A)
    copyto!(view(B.values, :, k), A.nzval)
    return B
end
Base.iterate(B::SSB, k::Int=1) = k > batchsize(B) ? nothing : (B[k], k + 1)

Base.copy(B::SSB) = SSB(B.pattern, copy(B.values))
Base.similar(B::SSB) = SSB(B.pattern, similar(B.values))
Base.similar(B::SSB, ::Type{T}) where {T} = SSB(B.pattern, similar(B.values, T))
Base.similar(B::SSB, ::Type{T}, K::Integer) where {T} = SSB(B.pattern, similar(B.values, T, nnz(B), K))
Base.zero(B::SSB) = SSB(B.pattern, zero(B.values))
Base.:(==)(A::SSB, B::SSB) = samepattern(A, B) && A.values == B.values

function Base.show(io::IO, B::SSB{Tv,Ti}) where {Tv,Ti}
    m, n = matsize(B)
    print(io, "SharedSparseBatch{", Tv, ",", Ti, "}: ", batchsize(B), " matrices of size ",
          m, "×", n, " with ", nnz(B), " stored entries each")
end

# --- arithmetic on the value matrix ----------------------------------------------------
Base.:+(A::SSB, B::SSB) = (checkpattern(A, B); SSB(A.pattern, A.values .+ B.values))
Base.:-(A::SSB, B::SSB) = (checkpattern(A, B); SSB(A.pattern, A.values .- B.values))
Base.:-(A::SSB) = SSB(A.pattern, .-A.values)
Base.:*(α::Number, A::SSB) = SSB(A.pattern, α .* A.values)
Base.:*(A::SSB, α::Number) = SSB(A.pattern, A.values .* α)
Base.:/(A::SSB, α::Number) = SSB(A.pattern, A.values ./ α)

"""
    lincomb(c::AbstractVector, B::SharedSparseBatch) -> SharedSparseMatrix
    lincomb(C::AbstractMatrix, B::SharedSparseBatch) -> SharedSparseBatch

`sum(c[k] * B[k])` as one matrix-vector product of the value matrix with `c`.
With a `K × J` coefficient matrix `C`, returns the batch of `J` combinations
(column `j` uses `C[:, j]`) as one matrix-matrix product.
"""
function lincomb(c::AbstractVector, B::SSB)
    length(c) == batchsize(B) || throw(DimensionMismatch("need one coefficient per matrix ($(batchsize(B)))"))
    return SSM(B.pattern, B.values * c)
end
function lincomb(C::AbstractMatrix, B::SSB)
    size(C, 1) == batchsize(B) || throw(DimensionMismatch("coefficient matrix needs $(batchsize(B)) rows"))
    return SSB(B.pattern, B.values * C)
end

"""
    lincomb!(out::SharedSparseMatrix, c::AbstractVector, B::SharedSparseBatch)
    lincomb!(out::SharedSparseBatch, C::AbstractMatrix, B::SharedSparseBatch)

In-place [`lincomb`](@ref) (no allocation): `mul!` into `out`'s values.
"""
function lincomb!(out::SSM, c::AbstractVector, B::SSB)
    checkpattern(out, B)
    length(c) == batchsize(B) || throw(DimensionMismatch("need one coefficient per matrix ($(batchsize(B)))"))
    mul!(out.nzval, B.values, c)
    return out
end
function lincomb!(out::SSB, C::AbstractMatrix, B::SSB)
    checkpattern(out, B)
    mul!(out.values, B.values, C)
    return out
end

# --- products: apply every matrix of the batch -----------------------------------------
"""
    mul!(Y::AbstractMatrix, B::SharedSparseBatch, x::AbstractVector, α=true, β=false)
    mul!(Y::AbstractMatrix, B::SharedSparseBatch, X::AbstractMatrix, α=true, β=false)

Column `k` of `Y` becomes `α * B[k] * x + β * Y[:, k]` (same `x` for every
matrix), or `α * B[k] * X[:, k] + β * Y[:, k]` (one vector per matrix).
`B * x` and `B * X` allocate `Y` (size `m × K`).
"""
function LinearAlgebra.mul!(Y::AbstractMatrix, B::SSB, x::AbstractVector, α::Number, β::Number)
    _checkbatchmul(Y, B, size(x, 1))
    for k in 1:batchsize(B)
        mul!(view(Y, :, k), B[k], x, α, β)
    end
    return Y
end
function LinearAlgebra.mul!(Y::AbstractMatrix, B::SSB, X::AbstractMatrix, α::Number, β::Number)
    _checkbatchmul(Y, B, size(X, 1))
    size(X, 2) == batchsize(B) || throw(DimensionMismatch("X needs one column per matrix ($(batchsize(B)))"))
    for k in 1:batchsize(B)
        mul!(view(Y, :, k), B[k], view(X, :, k), α, β)
    end
    return Y
end
LinearAlgebra.mul!(Y::AbstractMatrix, B::SSB, x::AbstractVecOrMat) = mul!(Y, B, x, true, false)

function _checkbatchmul(Y, B, nx)
    m, n = matsize(B)
    nx == n || throw(DimensionMismatch("matrices are $m×$n but the vector has length $nx"))
    size(Y) == (m, batchsize(B)) || throw(DimensionMismatch("Y must be $m×$(batchsize(B)), got $(size(Y))"))
    return nothing
end

Base.:*(B::SSB, x::AbstractVecOrMat) =
    mul!(similar(B.values, promote_type(eltype(B.values), eltype(x)), matsize(B)[1], batchsize(B)), B, x, true, false)

Adapt.adapt_structure(to, B::SSB) = SSB(Adapt.adapt(to, B.pattern), Adapt.adapt(to, B.values))
