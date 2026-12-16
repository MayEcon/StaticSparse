# Scaling by diagonal matrices keeps the pattern: (D*A)[i,j] = d[i] * A[i,j] and
# (A*D)[i,j] = A[i,j] * d[j], so only the stored values change.
#
#   D * A, lmul!(D, A)   row scaling:    nzval[p] *= d[rowval[p]]
#   A * D, rmul!(A, D)   column scaling: nzval[p] *= d[j] for p in column j
#
# The same operations work on a SharedSparseBatch (every matrix is scaled).

function _checkrowdiag(D::Diagonal, P::SparsePattern)
    length(D.diag) == P.m ||
        throw(DimensionMismatch("diagonal has length $(length(D.diag)) but the matrix has $(P.m) rows"))
    return nothing
end
function _checkcoldiag(D::Diagonal, P::SparsePattern)
    length(D.diag) == P.n ||
        throw(DimensionMismatch("diagonal has length $(length(D.diag)) but the matrix has $(P.n) columns"))
    return nothing
end

# d[rowval[p]] for every stored slot p, as a lazy (non-allocating) view.
_rowfactors(D::Diagonal, P::SparsePattern) = view(D.diag, P.rowval)

# d[col(p)] for every stored slot p. CPU patterns use a column loop instead
# (see below); this path is for device storage and allocates one nnz vector.
function _colfactors(D::Diagonal, P::SparsePattern)
    colptr = collect(P.colptr)
    cols = Vector{eltype(P.rowval)}(undef, nnz(P))
    for j in 1:P.n
        for p in colptr[j]:(colptr[j+1]-1)
            cols[p] = j
        end
    end
    return D.diag[copyto!(similar(P.rowval), cols)]
end

# Column scaling of a value vector or an nnz × K value matrix, in place.
function _scalecols!(vals::AbstractVecOrMat, D::Diagonal, P::SparsePattern{Ti,Vector{Ti}}) where {Ti}
    if vals isa StridedVecOrMat && D.diag isa Array
        d = D.diag
        @inbounds for j in 1:P.n
            s = d[j]
            for p in P.colptr[j]:(P.colptr[j+1]-1)
                for k in axes(vals, 2)
                    vals[p, k] *= s
                end
            end
        end
    else
        vals .*= _colfactors(D, P)
    end
    return vals
end
_scalecols!(vals::AbstractVecOrMat, D::Diagonal, P::SparsePattern) = (vals .*= _colfactors(D, P); vals)

# --- SharedSparseMatrix ------------------------------------------------------------------
"""
    lmul!(D::Diagonal, A::SharedSparseMatrix)

Scale row `i` of `A` by `D[i, i]`, in place. The pattern is unchanged.
"""
function LinearAlgebra.lmul!(D::Diagonal, A::SSM)
    _checkrowdiag(D, A.pattern)
    A.nzval .*= _rowfactors(D, A.pattern)
    return A
end

"""
    rmul!(A::SharedSparseMatrix, D::Diagonal)

Scale column `j` of `A` by `D[j, j]`, in place. The pattern is unchanged.
"""
function LinearAlgebra.rmul!(A::SSM, D::Diagonal)
    _checkcoldiag(D, A.pattern)
    _scalecols!(A.nzval, D, A.pattern)
    return A
end

function Base.:*(D::Diagonal, A::SSM)
    _checkrowdiag(D, A.pattern)
    return SSM(A.pattern, _rowfactors(D, A.pattern) .* A.nzval)
end
function Base.:*(A::SSM, D::Diagonal)
    _checkcoldiag(D, A.pattern)
    B = similar(A, promote_type(eltype(A), eltype(D)))
    copyto!(B.nzval, A.nzval)
    return rmul!(B, D)
end

# --- SharedSparseBatch -------------------------------------------------------------------
function LinearAlgebra.lmul!(D::Diagonal, B::SSB)
    _checkrowdiag(D, B.pattern)
    B.values .*= _rowfactors(D, B.pattern)        # broadcasts over the K columns
    return B
end
function LinearAlgebra.rmul!(B::SSB, D::Diagonal)
    _checkcoldiag(D, B.pattern)
    _scalecols!(B.values, D, B.pattern)
    return B
end
function Base.:*(D::Diagonal, B::SSB)
    _checkrowdiag(D, B.pattern)
    return SSB(B.pattern, _rowfactors(D, B.pattern) .* B.values)
end
function Base.:*(B::SSB, D::Diagonal)
    _checkcoldiag(D, B.pattern)
    C = similar(B, promote_type(eltype(B.values), eltype(D)))
    copyto!(C.values, B.values)
    return rmul!(C, D)
end
