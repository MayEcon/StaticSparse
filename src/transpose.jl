"""
    TransposePlan(P::SparsePattern)

Precomputed transpose of a pattern: `plan.pattern` is the pattern of `Aᵀ` and
`plan.perm` maps values, so that for any `A` on `P`,
`transpose(A) == SharedSparseMatrix(plan.pattern, A.nzval[plan.perm])`.
Build it once, then [`transpose_values`](@ref) is a single gather per matrix
and every transposed matrix shares `plan.pattern`.

(The CSC pattern of `Aᵀ` is also the CSR layout of `A`.)
"""
struct TransposePlan{P<:SparsePattern,Q<:SparsePattern,W<:AbstractVector{Int}}
    source::P
    pattern::Q
    perm::W
end

function TransposePlan(P::SparsePattern{Ti,Vector{Ti}}) where {Ti}
    # Tag every stored entry with its slot number; transposing carries the tags.
    S = SparseMatrixCSC{Int,Ti}(P.m, P.n, P.colptr, P.rowval, collect(1:nnz(P)))
    St = copy(transpose(S))
    Pt = SparsePattern(P.n, P.m, getcolptr(St), rowvals(St); check=false)
    return TransposePlan(P, Pt, nonzeros(St))
end

"""
    transpose_values(plan, A)

`transpose(A)` as a `SharedSparseMatrix` on `plan.pattern`.
"""
function transpose_values(plan::TransposePlan, A::SSM)
    checkpattern(plan.source, A)
    return SSM(plan.pattern, A.nzval[plan.perm])
end

"""
    transpose_values!(At, plan, A)

In-place [`transpose_values`](@ref) into `At`, which must be on `plan.pattern`.
"""
function transpose_values!(At::SSM, plan::TransposePlan, A::SSM)
    checkpattern(plan.source, A)
    checkpattern(plan.pattern, At)
    At.nzval .= view(A.nzval, plan.perm)
    return At
end
