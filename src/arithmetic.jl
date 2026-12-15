# Every operation here is a vector operation on the stored values. They use
# broadcasting on `nzval`, so they run unchanged on GPU arrays.

Base.:+(A::SSM, B::SSM) = (checkpattern(A, B); SSM(A.pattern, A.nzval .+ B.nzval))
Base.:-(A::SSM, B::SSM) = (checkpattern(A, B); SSM(A.pattern, A.nzval .- B.nzval))
Base.:-(A::SSM) = SSM(A.pattern, .-A.nzval)
Base.:*(α::Number, A::SSM) = SSM(A.pattern, α .* A.nzval)
Base.:*(A::SSM, α::Number) = SSM(A.pattern, A.nzval .* α)
Base.:/(A::SSM, α::Number) = SSM(A.pattern, A.nzval ./ α)
Base.:\(α::Number, A::SSM) = SSM(A.pattern, α .\ A.nzval)

Base.conj(A::SSM) = SSM(A.pattern, conj.(A.nzval))
Base.real(A::SSM) = SSM(A.pattern, real.(A.nzval))
Base.imag(A::SSM) = SSM(A.pattern, imag.(A.nzval))

LinearAlgebra.rmul!(A::SSM, α::Number) = (A.nzval .*= α; A)
LinearAlgebra.lmul!(α::Number, A::SSM) = (A.nzval .= α .* A.nzval; A)
LinearAlgebra.axpy!(α::Number, X::SSM, Y::SSM) = (checkpattern(X, Y); Y.nzval .+= α .* X.nzval; Y)
LinearAlgebra.axpby!(α::Number, X::SSM, β::Number, Y::SSM) =
    (checkpattern(X, Y); Y.nzval .= α .* X.nzval .+ β .* Y.nzval; Y)

"""
    dot(A, B)

Frobenius inner product `sum(conj(A) .* B)` on a shared pattern.
"""
LinearAlgebra.dot(A::SSM, B::SSM) = (checkpattern(A, B); dot(A.nzval, B.nzval))

"""
    norm(A, p=2)

Entrywise `p`-norm (`p=2` is the Frobenius norm), as for `SparseMatrixCSC`.
"""
LinearAlgebra.norm(A::SSM, p::Real=2) = norm(A.nzval, p)

"""
    lincomb(coeffs, mats)

`sum(coeffs[i] * mats[i])` for matrices on one shared pattern, computed as a
single combination of their value vectors.
"""
function lincomb(coeffs, mats)
    length(coeffs) == length(mats) || throw(DimensionMismatch("need one coefficient per matrix"))
    isempty(mats) && throw(ArgumentError("need at least one matrix"))
    A1 = first(mats)
    _checkpatterns(A1, mats)
    T = promote_type(mapreduce(typeof, promote_type, coeffs), mapreduce(eltype, promote_type, mats))
    C = SSM(A1.pattern, similar(A1.nzval, T))
    return lincomb!(C, coeffs, mats)
end

"""
    lincomb!(C, coeffs, mats)

In-place [`lincomb`](@ref): overwrite `C`'s values with
`sum(coeffs[i] * mats[i].nzval)`. `C` must share the pattern.
"""
function lincomb!(C::SSM, coeffs, mats)
    length(coeffs) == length(mats) || throw(DimensionMismatch("need one coefficient per matrix"))
    _checkpatterns(C, mats)
    fill!(C.nzval, zero(eltype(C.nzval)))
    for (c, A) in zip(coeffs, mats)
        C.nzval .+= c .* A.nzval
    end
    return C
end

"""
    map_nonzeros(f, A, Bs...)

Apply `f` elementwise to the stored values of matrices sharing one pattern.
Requires `f(0, 0, ...) == 0`, so that the result keeps the same sparsity
(e.g. `map_nonzeros(*, A, B)` is the Hadamard product, `map_nonzeros(abs, A)`).
"""
function map_nonzeros(f, A::SSM, Bs::SSM...)
    checkpattern(A, Bs...)
    _check_zero_preserving(f, A, Bs...)
    return SSM(A.pattern, f.(A.nzval, map(B -> B.nzval, Bs)...))
end

"""
    map_nonzeros!(f, C, A, Bs...)

In-place [`map_nonzeros`](@ref) writing into `C`.
"""
function map_nonzeros!(f, C::SSM, A::SSM, Bs::SSM...)
    checkpattern(C, A, Bs...)
    _check_zero_preserving(f, A, Bs...)
    C.nzval .= f.(A.nzval, map(B -> B.nzval, Bs)...)
    return C
end

function _check_zero_preserving(f, As...)
    iszero(f(map(A -> zero(eltype(A)), As)...)) ||
        throw(ArgumentError("f must map zeros to zero to keep the shared pattern"))
    return nothing
end
