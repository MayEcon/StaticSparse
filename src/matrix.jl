"""
    SharedSparseMatrix(P::SparsePattern, nzval)
    SharedSparseMatrix(S::SparseMatrixCSC)           # new pattern from S
    SharedSparseMatrix(P::SparsePattern, S::SparseMatrixCSC)   # = project(P, S)

Sparse matrix whose structure is the shared pattern `P` and whose stored
values are `nzval` (length `nnz(P)`, same ordering as `P.rowval`).

It subtypes `SparseArrays.AbstractSparseMatrixCSC`, so on the CPU it works with
SparseArrays' generic code (indexing, printing, `A*x`, `A'*x`, `Matrix(A)`, ...).
Operations between matrices with the same pattern return `SharedSparseMatrix`
values that point at that same pattern object.
"""
struct SharedSparseMatrix{Tv,Ti<:Integer,P<:SparsePattern{Ti},V<:AbstractVector{Tv}} <: AbstractSparseMatrixCSC{Tv,Ti}
    pattern::P
    nzval::V
    function SharedSparseMatrix(P::SparsePattern{Ti}, nzval::AbstractVector{Tv}) where {Tv,Ti}
        length(nzval) == nnz(P) ||
            throw(DimensionMismatch("pattern has $(nnz(P)) stored entries but got $(length(nzval)) values"))
        new{Tv,Ti,typeof(P),typeof(nzval)}(P, nzval)
    end
end

const SSM = SharedSparseMatrix

SharedSparseMatrix(S::SparseMatrixCSC) = SharedSparseMatrix(SparsePattern(S), copy(nonzeros(S)))
SharedSparseMatrix(P::SparsePattern, S::SparseMatrixCSC) = project(P, S)

"""
    pattern(A::SharedSparseMatrix)

The shared [`SparsePattern`](@ref) object (not a copy).
"""
pattern(A::SSM) = A.pattern

"""
    with_values(A_or_P, nzval)

New matrix on the same pattern as `A` (or on pattern `P`) with the given
stored values.
"""
with_values(P::SparsePattern, nzval::AbstractVector) = SSM(P, nzval)
with_values(A::SSM, nzval::AbstractVector) = SSM(A.pattern, nzval)

# --- AbstractSparseMatrixCSC interface ------------------------------------------
Base.size(A::SSM) = (A.pattern.m, A.pattern.n)
SparseArrays.getcolptr(A::SSM) = A.pattern.colptr
SparseArrays.rowvals(A::SSM) = A.pattern.rowval
SparseArrays.nonzeros(A::SSM) = A.nzval
SparseArrays.nnz(A::SSM) = length(A.nzval)

# Writing is allowed only at positions in the pattern (the pattern is fixed).
function Base.setindex!(A::SSM, v, i::Integer, j::Integer)
    k = _slot(A.pattern, i, j)
    if k == 0
        iszero(v) && return A
        throw(ArgumentError("($i, $j) is not in the shared pattern; the pattern is immutable"))
    end
    @inbounds A.nzval[k] = v
    return A
end

# --- pattern checks ---------------------------------------------------------------
"""
    samepattern(A, B, ...)

`true` if all arguments (matrices or patterns) have the same structure. Fast
(O(1)) when they share the pattern object, O(nnz) otherwise.
"""
samepattern(A) = true
samepattern(A, B, Cs...) = _pat(A) == _pat(B) && samepattern(B, Cs...)
_pat(A::SSM) = A.pattern
_pat(P::SparsePattern) = P

"""
    checkpattern(A, B, ...)

Throw a `DimensionMismatch` unless all arguments share the same structure.
"""
function checkpattern(As...)
    samepattern(As...) || throw(DimensionMismatch(
        "matrices do not share a sparsity pattern; use `project` or `share_pattern` to put them on a common one"))
    return nothing
end

# Loop version for long collections (avoids splatting thousands of arguments).
function _checkpatterns(A, mats)
    for B in mats
        checkpattern(A, B)
    end
    return nothing
end

# --- conversion -------------------------------------------------------------------
"""
    as_sparsecsc(A::SharedSparseMatrix{Tv,Ti,<:SparsePattern{Ti,Vector{Ti}},Vector{Tv}})

Zero-copy `SparseMatrixCSC` that *aliases* the pattern's index vectors and
`A`'s values. Use it to call SparseArrays/SuiteSparse routines without copying.
Do not change its structure (that would corrupt the shared pattern).
"""
as_sparsecsc(A::SSM{Tv,Ti,<:SparsePattern{Ti,Vector{Ti}},Vector{Tv}}) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}(A.pattern.m, A.pattern.n, A.pattern.colptr, A.pattern.rowval, A.nzval)

# Independent copy.
SparseArrays.SparseMatrixCSC(A::SSM) =
    SparseMatrixCSC(A.pattern.m, A.pattern.n, collect(A.pattern.colptr), collect(A.pattern.rowval), collect(A.nzval))
SparseArrays.SparseMatrixCSC{Tv,Ti}(A::SSM) where {Tv,Ti} =
    SparseMatrixCSC{Tv,Ti}(A.pattern.m, A.pattern.n, Ti.(collect(A.pattern.colptr)),
                           Ti.(collect(A.pattern.rowval)), Tv.(collect(A.nzval)))
SparseArrays.sparse(A::SSM) = SparseMatrixCSC(A)
Base.convert(::Type{SparseMatrixCSC}, A::SSM) = SparseMatrixCSC(A)

"""
    project(P::SparsePattern, S::SparseMatrixCSC; check=true)

The matrix on pattern `P` whose values are `S`'s entries at `P`'s positions
(zero where `S` has nothing stored). With `check=true` it is an error for `S`
to have a nonzero outside `P`; explicit stored zeros outside `P` are fine.
"""
function project(P::SparsePattern{Ti,Vector{Ti}}, S::SparseMatrixCSC{Tv}; check::Bool=true) where {Ti,Tv}
    size(S) == size(P) || throw(DimensionMismatch("matrix is $(size(S)), pattern is $(size(P))"))
    v = zeros(Tv, nnz(P))
    Pc, Pr = P.colptr, P.rowval
    Sc, Sr, Sv = getcolptr(S), rowvals(S), nonzeros(S)
    @inbounds for j in 1:P.n
        p, pend = Int(Pc[j]), Int(Pc[j+1]) - 1
        for k in Sc[j]:(Sc[j+1]-1)
            r = Sr[k]
            while p <= pend && Pr[p] < r
                p += 1
            end
            if p <= pend && Pr[p] == r
                v[p] = Sv[k]
                p += 1
            elseif check && !iszero(Sv[k])
                throw(ArgumentError("entry ($r, $j) = $(Sv[k]) is not in the pattern"))
            end
        end
    end
    return SSM(P, v)
end
project(P::SparsePattern, A::SSM; check::Bool=true) =
    A.pattern === P ? A : project(P, SparseMatrixCSC(A); check=check)

"""
    share_pattern(mats) -> Vector{SharedSparseMatrix}

Put a collection of `SparseMatrixCSC`s of equal size on one common pattern:
the union of their structures (explicitly stored zeros are kept). All returned
matrices point at the same `SparsePattern` object.
"""
function share_pattern(mats)
    isempty(mats) && throw(ArgumentError("need at least one matrix"))
    S1 = first(mats)
    m, n = size(S1)
    # Union of structures; the all-ones values cannot cancel.
    U = SparseMatrixCSC(m, n, copy(getcolptr(S1)), copy(rowvals(S1)), ones(nnz(S1)))
    for S in Iterators.drop(mats, 1)
        size(S) == (m, n) || throw(DimensionMismatch("all matrices must be $m×$n"))
        U = U + SparseMatrixCSC(m, n, copy(getcolptr(S)), copy(rowvals(S)), ones(nnz(S)))
    end
    P = SparsePattern(U)
    return [project(P, S) for S in mats]
end

# --- basics -------------------------------------------------------------------------
Base.copy(A::SSM) = SSM(A.pattern, copy(A.nzval))
Base.similar(A::SSM) = SSM(A.pattern, similar(A.nzval))
Base.similar(A::SSM, ::Type{T}) where {T} = SSM(A.pattern, similar(A.nzval, T))
Base.zero(A::SSM) = SSM(A.pattern, zero(A.nzval))
Base.copyto!(B::SSM, A::SSM) = (checkpattern(A, B); copyto!(B.nzval, A.nzval); B)
Base.fill!(A::SSM, x) = (fill!(A.nzval, x); A)

function Base.:(==)(A::SSM, B::SSM)
    size(A) == size(B) || return false
    samepattern(A, B) && return A.nzval == B.nzval
    return SparseMatrixCSC(A) == SparseMatrixCSC(B)
end

function Base.show(io::IO, ::MIME"text/plain", A::SSM{Tv,Ti,P,V}) where {Tv,Ti,P,V}
    if V <: Array && P <: SparsePattern{Ti,Vector{Ti}}
        print(io, "SharedSparseMatrix of ")
        show(io, MIME"text/plain"(), as_sparsecsc(A))
    else
        # Device storage: avoid scalar indexing.
        print(io, m_by_n(A), " SharedSparseMatrix{", Tv, ",", Ti, "} on ", nameof(V),
              " with ", nnz(A), " stored entries")
    end
end
m_by_n(A) = string(size(A, 1), "×", size(A, 2))
