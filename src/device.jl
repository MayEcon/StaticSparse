# Moving data between devices with Adapt.jl. `adapt(CuArray, A)` or `cu(A)`
# move one matrix (pattern included). To move a whole family and keep ONE
# copy of the pattern on the device, use `adapt_shared`.

Adapt.adapt_structure(to, P::SparsePattern) =
    SparsePattern(P.m, P.n, Adapt.adapt(to, P.colptr), Adapt.adapt(to, P.rowval); check=false)

Adapt.adapt_structure(to, A::SSM) = SSM(Adapt.adapt(to, A.pattern), Adapt.adapt(to, A.nzval))

Adapt.adapt_structure(to, T::TransposePlan) =
    TransposePlan(Adapt.adapt(to, T.source), Adapt.adapt(to, T.pattern), Adapt.adapt(to, T.perm))

"""
    adapt_shared(to, mats) -> (P_dev, mats_dev)

Move a collection of matrices that share one pattern to another storage type
(e.g. `CuArray`, or `Array` to come back), copying the pattern once. All
returned matrices point at the single moved pattern `P_dev`.

    using CUDA
    P_gpu, As_gpu = adapt_shared(CuArray, As)
"""
function adapt_shared(to, mats)
    A1 = first(mats)
    _checkpatterns(A1, mats)
    P = Adapt.adapt(to, A1.pattern)
    return P, [SSM(P, Adapt.adapt(to, A.nzval)) for A in mats]
end
