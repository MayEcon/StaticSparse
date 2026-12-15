"""
    SparsePattern(m, n, colptr, rowval)
    SparsePattern(S::SparseMatrixCSC)

Immutable CSC sparsity structure of an `m × n` matrix: column `j` owns stored
positions `colptr[j]:colptr[j+1]-1`, whose row indices are `rowval[...]`
(sorted, unique within a column). Many [`SharedSparseMatrix`](@ref) values
point at the same pattern object.

`colptr`/`rowval` may be any `AbstractVector{Ti}` (e.g. `Vector{Int}` or
`CuVector{Int32}`). The pattern is never mutated by this package; do not mutate
its vectors yourself.

When built from CPU vectors the structure is validated; GPU patterns are
assumed valid (validate on the CPU before moving).
"""
struct SparsePattern{Ti<:Integer,V<:AbstractVector{Ti}}
    m::Int
    n::Int
    colptr::V
    rowval::V
    function SparsePattern{Ti,V}(m::Integer, n::Integer, colptr::V, rowval::V;
                                 check::Bool=true) where {Ti<:Integer,V<:AbstractVector{Ti}}
        m >= 0 && n >= 0 || throw(ArgumentError("dimensions must be non-negative, got ($m, $n)"))
        length(colptr) == n + 1 ||
            throw(ArgumentError("colptr must have length n+1 = $(n+1), got $(length(colptr))"))
        check && colptr isa Array && _validate_pattern(m, n, colptr, rowval)
        new{Ti,V}(Int(m), Int(n), colptr, rowval)
    end
end

SparsePattern(m::Integer, n::Integer, colptr::V, rowval::V; check::Bool=true) where {Ti<:Integer,V<:AbstractVector{Ti}} =
    SparsePattern{Ti,V}(m, n, colptr, rowval; check=check)

# A SparseMatrixCSC is already valid, so skip the check. Copies, so that later
# changes to S cannot change the pattern.
SparsePattern(S::SparseMatrixCSC) =
    SparsePattern(size(S, 1), size(S, 2), copy(getcolptr(S)), copy(rowvals(S)); check=false)

function _validate_pattern(m, n, colptr, rowval)
    colptr[1] == 1 || throw(ArgumentError("colptr[1] must be 1"))
    nnz = colptr[end] - 1
    length(rowval) == nnz ||
        throw(ArgumentError("rowval has length $(length(rowval)) but colptr implies $nnz stored entries"))
    @inbounds for j in 1:n
        lo, hi = colptr[j], colptr[j+1] - 1
        hi >= lo - 1 || throw(ArgumentError("colptr must be non-decreasing (column $j)"))
        prev = 0
        for k in lo:hi
            r = rowval[k]
            1 <= r <= m || throw(ArgumentError("row index $r out of range 1:$m in column $j"))
            r > prev || throw(ArgumentError("row indices must be sorted and unique within column $j"))
            prev = r
        end
    end
    return nothing
end

Base.size(P::SparsePattern) = (P.m, P.n)
Base.size(P::SparsePattern, d::Integer) = d == 1 ? P.m : d == 2 ? P.n : 1
SparseArrays.nnz(P::SparsePattern) = length(P.rowval)
SparseArrays.getcolptr(P::SparsePattern) = P.colptr
SparseArrays.rowvals(P::SparsePattern) = P.rowval
Base.eltype(::Type{<:SparsePattern{Ti}}) where {Ti} = Ti

"""
    P == Q

Structural equality. `===` (same object) is checked first and is O(1);
otherwise this compares the index vectors, which is O(nnz).
"""
Base.:(==)(P::SparsePattern, Q::SparsePattern) =
    P === Q || (P.m == Q.m && P.n == Q.n && length(P.rowval) == length(Q.rowval) &&
                P.colptr == Q.colptr && P.rowval == Q.rowval)

Base.hash(P::SparsePattern, h::UInt) = hash(P.n, hash(P.m, hash(length(P.rowval), h)))

function Base.show(io::IO, P::SparsePattern{Ti,V}) where {Ti,V}
    print(io, "SparsePattern{", Ti, "}(", P.m, "×", P.n, ", nnz=", nnz(P))
    V <: Array || print(io, ", ", nameof(V))
    print(io, ")")
end

"""
    convert_indices(::Type{Ti}, P::SparsePattern)

Copy of `P` with index type `Ti` (e.g. `Int32`, which cuSPARSE prefers and
halves index memory).
"""
convert_indices(::Type{Ti}, P::SparsePattern{Ti}) where {Ti<:Integer} = P
convert_indices(::Type{Ti}, P::SparsePattern) where {Ti<:Integer} =
    SparsePattern(P.m, P.n, Ti.(P.colptr), Ti.(P.rowval); check=false)

# Locate the stored slot of (i, j), or 0 if (i, j) is not in the pattern. CPU only.
function _slot(P::SparsePattern, i::Integer, j::Integer)
    @boundscheck (1 <= i <= P.m && 1 <= j <= P.n) || throw(BoundsError(P, (i, j)))
    lo, hi = Int(P.colptr[j]), Int(P.colptr[j+1]) - 1
    k = searchsortedfirst(view(P.rowval, lo:hi), i) + lo - 1
    return (k <= hi && P.rowval[k] == i) ? k : 0
end
