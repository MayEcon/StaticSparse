using StaticSparse
using SparseArrays, LinearAlgebra
using Random

using Test

Random.seed!(1234)

# Random n×n matrix with a nonzero diagonal (so it is factorizable).
randsp(n, d) = sprand(n, n, d) + 10I

@testset "StaticSparse" begin

@testset "SparsePattern" begin
    S = randsp(20, 0.1)
    P = SparsePattern(S)
    @test size(P) == (20, 20)
    @test nnz(P) == nnz(S)
    @test P == SparsePattern(S)                 # structural equality
    @test P !== SparsePattern(S)
    @test SparsePattern(S) == P && samepattern(P, SparsePattern(S))
    @test convert_indices(Int32, P).rowval isa Vector{Int32}
    @test convert_indices(Int32, P) == convert_indices(Int32, P)
    # validation
    @test_throws ArgumentError SparsePattern(2, 2, [1, 2, 3], [1])        # bad nnz
    @test_throws ArgumentError SparsePattern(2, 2, [1, 3, 3], [2, 1])     # unsorted
    @test_throws ArgumentError SparsePattern(2, 2, [1, 2, 3], [1, 3])     # out of range
    @test_throws ArgumentError SparsePattern(2, 2, [1, 2], [1])           # colptr length
    # pattern is a copy: changing S afterwards does not change P
    P2 = SparsePattern(S)
    @test P2.rowval !== rowvals(S) && P2.colptr !== SparseArrays.getcolptr(S)
end

@testset "construction and conversion" begin
    S = randsp(15, 0.2)
    A = SharedSparseMatrix(S)
    @test A isa SparseArrays.AbstractSparseMatrixCSC
    @test size(A) == size(S)
    @test A == S
    @test Matrix(A) == Matrix(S)
    @test SparseMatrixCSC(A) == S
    @test SparseMatrixCSC(A) isa SparseMatrixCSC{Float64,Int}
    @test sparse(A) == S
    @test A[3, 3] == S[3, 3]
    @test nnz(A) == nnz(S)

    # zero-copy view aliases values
    B = as_sparsecsc(A)
    B.nzval[1] = 42.0
    @test A.nzval[1] == 42.0
    @test rowvals(B) === pattern(A).rowval

    # with_values / similar / zero share the pattern object
    v = rand(nnz(A))
    C = with_values(A, v)
    @test pattern(C) === pattern(A)
    @test pattern(similar(A)) === pattern(A)
    @test pattern(zero(A)) === pattern(A) && iszero(nonzeros(zero(A)))
    @test eltype(similar(A, Float32)) == Float32
    @test_throws DimensionMismatch with_values(A, rand(nnz(A) + 1))

    # setindex! only inside the pattern
    D = copy(A)
    i, j = findnz(S)[1][1], findnz(S)[2][1]
    D[i, j] = -7.0
    @test D[i, j] == -7.0
    @test pattern(D) === pattern(A)
    k = findfirst(iszero, Matrix(S))
    @test_throws ArgumentError (D[k] = 1.0)
    D[k] = 0.0                                   # writing a structural zero is a no-op
    @test nnz(D) == nnz(A)
end

@testset "project and share_pattern" begin
    n = 12
    S1, S2, S3 = randsp(n, 0.1), randsp(n, 0.1), randsp(n, 0.15)
    As = share_pattern([S1, S2, S3])
    P = pattern(As[1])
    @test all(A -> pattern(A) === P, As)
    @test As[1] == S1 && As[2] == S2 && As[3] == S3
    @test nnz(P) == nnz((!iszero).(S1) .| (!iszero).(S2) .| (!iszero).(S3))

    # subset pattern projects; entries outside the pattern error
    A = project(P, S1)
    @test A == S1 && pattern(A) === P
    @test SharedSparseMatrix(P, S2) == S2
    bad = sparse([1], [1], [1.0], n, n)
    small = SparsePattern(sparse([2], [2], [1.0], n, n))
    @test_throws ArgumentError project(small, bad)
    @test iszero(Matrix(project(small, bad; check=false)))
    # explicit zero outside the pattern is fine
    z = SparseMatrixCSC(n, n, [1; fill(2, n)], [1], [0.0])
    @test iszero(Matrix(project(small, z)))
end

@testset "arithmetic on values" begin
    n = 30
    As = share_pattern([randsp(n, 0.1) for _ in 1:4])
    A, B, C, D = As
    M(X) = Matrix(X)
    P = pattern(A)

    for X in (A + B, A - B, -A, 2.5 * A, A * 2.5, A / 4, 4 \ A)
        @test pattern(X) === P
    end
    @test M(A + B) ≈ M(A) + M(B)
    @test M(A - B) ≈ M(A) - M(B)
    @test M(-A) == -M(A)
    @test M(2.5 * A) ≈ 2.5 * M(A)
    @test M(A / 4) ≈ M(A) / 4

    c = [0.5, -1.0, 2.0, 3.0]
    L = lincomb(c, As)
    @test pattern(L) === P
    @test M(L) ≈ sum(c[i] * M(As[i]) for i in 1:4)
    L2 = lincomb((1, 2.0), (A, B))               # mixed coefficient types
    @test eltype(L2) == Float64 && M(L2) ≈ M(A) + 2M(B)
    out = similar(A)
    @test lincomb!(out, c, As) === out && M(out) ≈ M(L)

    Y = copy(B); axpy!(2.0, A, Y);       @test M(Y) ≈ 2M(A) + M(B)
    Y = copy(B); axpby!(2.0, A, 3.0, Y); @test M(Y) ≈ 2M(A) + 3M(B)
    Y = copy(A); rmul!(Y, 3.0);          @test M(Y) ≈ 3M(A)
    Y = copy(A); lmul!(3.0, Y);          @test M(Y) ≈ 3M(A)

    @test dot(A, B) ≈ dot(M(A), M(B))
    @test norm(A) ≈ norm(M(A))
    @test norm(A, 1) ≈ norm(vec(M(A)), 1)

    H = map_nonzeros(*, A, B)
    @test pattern(H) === P && M(H) ≈ M(A) .* M(B)
    @test M(map_nonzeros(abs, A)) == abs.(M(A))
    @test_throws ArgumentError map_nonzeros(x -> x + 1, A)
    H2 = similar(A); map_nonzeros!(-, H2, A, B)
    @test M(H2) ≈ M(A) - M(B)

    Ac = with_values(A, complex.(nonzeros(A), nonzeros(B)))
    @test M(real(Ac)) == M(A) && M(imag(Ac)) == M(B)
    @test M(conj(Ac)) == conj.(M(Ac))

    # different patterns are rejected
    E = SharedSparseMatrix(randsp(n, 0.1))
    @test !samepattern(A, E)
    @test_throws DimensionMismatch A + E
    @test_throws DimensionMismatch lincomb([1.0, 1.0], [A, E])
    @test_throws DimensionMismatch axpy!(1.0, A, E)
    # equal-but-distinct pattern objects are accepted
    F = SharedSparseMatrix(SparsePattern(SparseMatrixCSC(A)), copy(nonzeros(A)))
    @test pattern(F) !== P && samepattern(A, F)
    @test M(A + F) ≈ 2M(A)
    @test A == F
end

@testset "products" begin
    n, m = 25, 18
    S = sprand(n, m, 0.2)
    A = SharedSparseMatrix(S)
    x, xt = rand(m), rand(n)
    X = rand(m, 3)
    @test A * x ≈ S * x
    @test A' * xt ≈ S' * xt
    @test transpose(A) * xt ≈ transpose(S) * xt
    @test A * X ≈ S * X
    y = rand(n); y0 = copy(y)
    mul!(y, A, x, 2.0, 3.0)
    @test y ≈ 2 * (S * x) + 3 * y0
    # complex
    Ac = with_values(A, complex.(nonzeros(A), rand(nnz(A))))
    @test Ac' * xt ≈ Matrix(Ac)' * xt
end

@testset "TransposePlan" begin
    n, m = 14, 9
    As = share_pattern([sprand(n, m, 0.3) for _ in 1:3])
    plan = TransposePlan(pattern(As[1]))
    @test size(plan.pattern) == (m, n)
    Ats = [transpose_values(plan, A) for A in As]
    @test all(At -> pattern(At) === plan.pattern, Ats)
    for (A, At) in zip(As, Ats)
        @test Matrix(At) == transpose(Matrix(A))
    end
    out = similar(Ats[1])
    @test Matrix(transpose_values!(out, plan, As[2])) == transpose(Matrix(As[2]))
    @test_throws DimensionMismatch transpose_values(plan, SharedSparseMatrix(sprand(n, m, 0.3)))
end

@testset "factorization reuse" begin
    n = 60
    # unsymmetric: LU (UMFPACK)
    As = share_pattern([randsp(n, 0.05) for _ in 1:5])
    F = factorize_pattern(As[1])
    b = rand(n)
    @test F \ b ≈ Matrix(As[1]) \ b
    for A in As[2:end]
        refactor!(F, A)
        @test F \ b ≈ Matrix(A) \ b
        x = similar(b); ldiv!(x, F, b)
        @test x ≈ Matrix(A) \ b
    end
    # different pattern rejected
    @test_throws DimensionMismatch refactor!(F, SharedSparseMatrix(randsp(n, 0.05)))

    # symmetric positive definite: Cholesky and LDLᵀ (CHOLMOD)
    base = sprand(n, n, 0.05)
    Ss = [(R = base .* rand(); R + R' + 2n * I) for _ in 1:4]
    Bs = share_pattern(Ss)
    for kind in (:cholesky, :ldlt)
        G = factorize_pattern(Bs[1]; kind=kind)
        @test G \ b ≈ Matrix(Bs[1]) \ b
        for B in Bs[2:end]
            refactor!(G, B)
            @test G \ b ≈ Matrix(B) \ b
            x = similar(b); ldiv!(x, G, b)
            @test x ≈ Matrix(B) \ b
        end
    end
    @test_throws ArgumentError factorize_pattern(Bs[1]; kind=:qr)

    # Int32 indices / Float32 values get converted for SuiteSparse
    A32 = SharedSparseMatrix(convert_indices(Int32, pattern(As[1])), Float32.(nonzeros(As[1])))
    F32 = factorize_pattern(A32)
    @test F32 \ b ≈ Matrix{Float64}(Matrix(A32)) \ b
end

@testset "SharedSparseBatch" begin
    n, K = 40, 6
    As = share_pattern([randsp(n, 0.08) for _ in 1:K])
    P = pattern(As[1])
    B = SharedSparseBatch(As)
    M(X) = Matrix(X)
    @test batchsize(B) == K == length(B)
    @test matsize(B) == (n, n) && nnz(B) == nnz(P)
    @test pattern(B) === P
    @test all(k -> B[k] == As[k] && pattern(B[k]) === P, 1:K)
    @test B[end] == As[end]
    @test length(collect(B)) == K
    @test occursin("SharedSparseBatch", sprint(show, B))
    @test_throws DimensionMismatch SharedSparseBatch(P, zeros(nnz(P) + 1, 2))
    @test_throws DimensionMismatch SharedSparseBatch([As[1], SharedSparseMatrix(randsp(n, 0.08))])

    # B[k] is a view: writes go into the batch
    Bc = copy(B)
    Bc[2].nzval .= 0
    @test iszero(Bc.values[:, 2]) && !iszero(B.values[:, 2])
    Bc[2] = As[3]
    @test Bc[2] == As[3]

    # linear combinations as gemv / gemm
    c = rand(K)
    L = lincomb(c, B)
    @test pattern(L) === P
    @test M(L) ≈ M(lincomb(c, As))
    out = similar(As[1])
    @test lincomb!(out, c, B) === out && M(out) ≈ M(L)
    @test_throws DimensionMismatch lincomb(rand(K + 1), B)
    C = rand(K, 3)
    LB = lincomb(C, B)
    @test batchsize(LB) == 3 && pattern(LB) === P
    for j in 1:3
        @test M(LB[j]) ≈ M(lincomb(C[:, j], As))
    end
    outB = SharedSparseBatch(P, 3)
    @test lincomb!(outB, C, B) === outB && outB == LB
    @test batchsize(SharedSparseBatch(P, 4, Float32)) == 4

    # arithmetic
    B2 = SharedSparseBatch(reverse(As))
    @test M((B + B2)[1]) ≈ M(As[1]) + M(As[end])
    @test M((B - B2)[2]) ≈ M(As[2]) - M(As[end-1])
    @test M((2.0 * B)[3]) ≈ 2M(As[3]) && (B * 2.0) == (2.0 * B)
    @test M((B / 2)[1]) ≈ M(As[1]) / 2 && M((-B)[1]) == -M(As[1])
    @test_throws DimensionMismatch B + SharedSparseBatch([SharedSparseMatrix(randsp(n, 0.08))])

    # products: same x for all, or one column per matrix
    x = rand(n)
    Y = B * x
    @test size(Y) == (n, K)
    @test all(k -> Y[:, k] ≈ M(As[k]) * x, 1:K)
    X = rand(n, K)
    Z = B * X
    @test all(k -> Z[:, k] ≈ M(As[k]) * X[:, k], 1:K)
    Y2 = ones(n, K)
    mul!(Y2, B, x, 2.0, 3.0)
    @test all(k -> Y2[:, k] ≈ 2 * (M(As[k]) * x) .+ 3, 1:K)
    @test_throws DimensionMismatch mul!(zeros(n, K + 1), B, x)
    @test_throws DimensionMismatch B * rand(n, K + 1)

    # factorization works on batch members (views get copied for SuiteSparse)
    F = factorize_pattern(B[1])
    b = rand(n)
    for k in 2:K
        refactor!(F, B[k])
        @test F \ b ≈ M(As[k]) \ b
    end

    # Adapt round trip
    @test StaticSparse.Adapt.adapt(Array, B) == B
end

@testset "diagonal scaling" begin
    m, n, K = 30, 20, 4
    As = share_pattern([sprand(m, n, 0.15) for _ in 1:K])
    A, P = As[1], pattern(As[1])
    Dl = Diagonal(rand(m))
    Dr = Diagonal(rand(n))
    M(X) = Matrix(X)

    L = Dl * A
    @test L isa SharedSparseMatrix && pattern(L) === P
    @test M(L) ≈ Dl * M(A)
    R = A * Dr
    @test R isa SharedSparseMatrix && pattern(R) === P
    @test M(R) ≈ M(A) * Dr
    @test M(Dl * A * Dr) ≈ Dl * M(A) * Dr

    X = copy(A); @test lmul!(Dl, X) === X && M(X) ≈ Dl * M(A)
    X = copy(A); @test rmul!(X, Dr) === X && M(X) ≈ M(A) * Dr

    # element types promote
    Ai = with_values(A, ones(Int, nnz(A)))
    @test eltype(Diagonal(fill(0.5, m)) * Ai) == Float64
    @test eltype(Ai * Diagonal(fill(0.5, n))) == Float64

    # size checks
    @test_throws DimensionMismatch Diagonal(rand(n)) * A
    @test_throws DimensionMismatch A * Diagonal(rand(m))
    @test_throws DimensionMismatch lmul!(Diagonal(rand(n)), copy(A))
    @test_throws DimensionMismatch rmul!(copy(A), Diagonal(rand(m)))

    # batches scale every matrix
    B = SharedSparseBatch(As)
    DB = Dl * B
    @test DB isa SharedSparseBatch && pattern(DB) === P
    @test all(k -> M(DB[k]) ≈ Dl * M(As[k]), 1:K)
    BD = B * Dr
    @test BD isa SharedSparseBatch
    @test all(k -> M(BD[k]) ≈ M(As[k]) * Dr, 1:K)
    Bc = copy(B); lmul!(Dl, Bc); @test Bc == DB
    Bc = copy(B); rmul!(Bc, Dr); @test all(k -> M(Bc[k]) ≈ M(BD[k]), 1:K)
    @test_throws DimensionMismatch Diagonal(rand(n)) * B
    # batch products still work with a vector after the Diagonal methods
    x = rand(n)
    @test (B * x)[:, 1] ≈ M(As[1]) * x
end

@testset "row-vector products" begin
    m, n, K = 25, 15, 3
    As = share_pattern([sprand(m, n, 0.2) for _ in 1:K])
    A = As[1]
    M(X) = Matrix(X)
    x = rand(m)

    # out of place (via LinearAlgebra)
    @test x' * A ≈ x' * M(A)
    @test transpose(x) * A ≈ transpose(x) * M(A)

    # in place, no allocation of the result
    y = zeros(n)
    @test mul!(transpose(y), transpose(x), A) == transpose(y)
    @test y ≈ vec(transpose(x) * M(A))
    y0 = rand(n); y = copy(y0)
    mul!(y', x', A, 2.0, 3.0)
    @test y ≈ 2 .* vec(x' * M(A)) .+ 3 .* y0

    # complex values: adjoint conjugates x, transpose does not
    Ac = with_values(A, complex.(nonzeros(A), rand(nnz(A))))
    xc = complex.(rand(m), rand(m))
    @test xc' * Ac ≈ xc' * M(Ac)
    yc0 = complex.(rand(n), rand(n)); yc = copy(yc0)
    mul!(yc', xc', Ac, 2.0 + 1.0im, 0.5 - 1.0im)
    @test yc' ≈ (2.0 + 1.0im) * (xc' * M(Ac)) + (0.5 - 1.0im) * yc0'
    yc = copy(yc0)
    mul!(transpose(yc), transpose(xc), Ac, 2.0 + 1.0im, 0.5 - 1.0im)
    @test transpose(yc) ≈ (2.0 + 1.0im) * (transpose(xc) * M(Ac)) + (0.5 - 1.0im) * transpose(yc0)

    # batches: row k is x' * B[k]
    B = SharedSparseBatch(As)
    Y = x' * B
    @test size(Y) == (K, n)
    @test all(k -> Y[k, :] ≈ vec(x' * M(As[k])), 1:K)
    @test transpose(x) * B ≈ Y
    Y0 = rand(K, n); Y2 = copy(Y0)
    mul!(Y2, x', B, 2.0, 3.0)
    @test Y2 ≈ 2 .* Y .+ 3 .* Y0
    Bc = SharedSparseBatch([with_values(Ac, complex.(nonzeros(Ak), 1.0)) for Ak in As])
    Yc = xc' * Bc
    @test all(k -> Yc[k, :] ≈ vec(xc' * M(Bc[k])), 1:K)
    @test_throws DimensionMismatch rand(m + 1)' * B
    @test_throws DimensionMismatch mul!(zeros(K, n + 1), x', B)
end

@testset "Adapt round trip (CPU)" begin
    As = share_pattern([randsp(10, 0.2) for _ in 1:3])
    P2, Bs = adapt_shared(Array, As)
    @test all(B -> pattern(B) === P2, Bs)
    @test all(Bs .== As)
end

end # top testset

# GPU tests run only when CUDA.jl is installed and a GPU is present:
#   julia --project -e 'using Pkg; Pkg.test()' does not install CUDA;
#   run test/gpu.jl from an environment that has CUDA.jl.
