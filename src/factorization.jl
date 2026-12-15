"""
    PatternFactorization

A sparse factorization tied to a [`SparsePattern`](@ref). The symbolic
analysis (fill-reducing ordering, elimination tree, memory layout) is done once
by [`factorize_pattern`](@ref); [`refactor!`](@ref) then redoes only the
numeric factorization for another matrix on the same pattern.

Solve with `F \\ b` or `ldiv!(x, F, b)`.

Backends (CPU): `:lu` → UMFPACK, `:cholesky` and `:ldlt` → CHOLMOD. These
support `Float64` and `ComplexF64` values with `Int` indices (other index types
are converted once). For `:cholesky`/`:ldlt` the matrix must be stored with
both triangles and be symmetric/Hermitian; it is wrapped in `Hermitian`.
"""
mutable struct PatternFactorization{P<:SparsePattern,F}
    const pattern::P
    const kind::Symbol
    fact::F
end

const _SuiteSparseTv = Union{Float64,ComplexF64}
# Zero-copy when the storage already is what SuiteSparse takes; otherwise copy
# (to Int indices and Float64/ComplexF64 values).
_factor_input(A::SSM{Tv,Int,<:SparsePattern{Int,Vector{Int}},Vector{Tv}}) where {Tv<:_SuiteSparseTv} = as_sparsecsc(A)
_factor_input(A::SSM) = SparseMatrixCSC{_ss_eltype(eltype(A)),Int}(A)
_ss_eltype(::Type{T}) where {T<:Real} = Float64
_ss_eltype(::Type{T}) where {T<:Complex} = ComplexF64

"""
    factorize_pattern(A::SharedSparseMatrix; kind=:lu, kwargs...)

Symbolic + numeric factorization of `A`. Keep the result and call
[`refactor!`](@ref) for other matrices on `A`'s pattern. `kwargs` go to
`lu`/`cholesky`/`ldlt` (e.g. `check=false`, `shift=σ` for CHOLMOD).
"""
function factorize_pattern(A::SSM; kind::Symbol=:lu, kwargs...)
    S = _factor_input(A)
    F = if kind === :lu
        lu(S; kwargs...)
    elseif kind === :cholesky
        cholesky(Hermitian(S); kwargs...)
    elseif kind === :ldlt
        ldlt(Hermitian(S); kwargs...)
    else
        throw(ArgumentError("kind must be :lu, :cholesky or :ldlt, got :$kind"))
    end
    return PatternFactorization(A.pattern, kind, F)
end

"""
    refactor!(F::PatternFactorization, A::SharedSparseMatrix; kwargs...)

Numeric refactorization of `A` reusing `F`'s symbolic analysis. `A` must have
`F`'s pattern. Returns `F`.
"""
function refactor!(F::PatternFactorization, A::SSM; kwargs...)
    checkpattern(F.pattern, A)
    S = _factor_input(A)
    if F.kind === :lu
        lu!(F.fact, S; kwargs...)              # UMFPACK: reuse_symbolic=true by default
    elseif F.kind === :cholesky
        cholesky!(F.fact, Hermitian(S); kwargs...)
    else
        ldlt!(F.fact, Hermitian(S); kwargs...)
    end
    return F
end

Base.:\(F::PatternFactorization, b::AbstractVecOrMat) = F.fact \ b
function LinearAlgebra.ldiv!(x::AbstractVecOrMat, F::PatternFactorization, b::AbstractVecOrMat)
    if F.kind === :lu
        ldiv!(x, F.fact, b)            # UMFPACK solves in place
    else
        copyto!(x, F.fact \ b)         # CHOLMOD allocates its own result
    end
    return x
end
Base.size(F::PatternFactorization) = size(F.pattern)

function Base.show(io::IO, F::PatternFactorization)
    print(io, "PatternFactorization(:", F.kind, ", ", F.pattern, ")")
end
