# GPU tests. Run from an environment that has CUDA.jl and StaticSparse, e.g.
#   julia --project=test/gpuenv test/gpu.jl
# (see README for the one-time setup).
using StaticSparse, SparseArrays, LinearAlgebra, Test
using CUDA

if !CUDA.functional()
    @info "CUDA not functional on this machine; skipping GPU tests"
else
CUDA.allowscalar(false)

@testset "StaticSparse on CUDA" begin
    n = 200
    cpu = share_pattern([sprand(n, n, 0.02) + 10I for _ in 1:3])
    P32 = convert_indices(Int32, pattern(cpu[1]))       # cuSPARSE prefers Int32 indices
    cpu32 = [with_values(P32, Float32.(nonzeros(A))) for A in cpu]

    Pg, gpu = adapt_shared(CuArray, cpu32)
    @test all(A -> pattern(A) === Pg, gpu)
    @test Pg.rowval isa CuVector{Int32}
    @test sprint(show, MIME"text/plain"(), gpu[1]) isa String   # no scalar indexing

    x = CUDA.rand(Float32, n)
    xc = Array(x)
    for (Ag, Ac) in zip(gpu, cpu32)
        @test Array(Ag * x) ≈ Ac * xc
        @test Array(Ag' * x) ≈ Ac' * xc
        @test Array(transpose(Ag) * x) ≈ transpose(Ac) * xc
        y = CUDA.ones(Float32, n)
        mul!(y, Ag, x, 2f0, 3f0)
        @test Array(y) ≈ 2 .* (Ac * xc) .+ 3
    end

    X = CUDA.rand(Float32, n, 4)
    @test Array(gpu[1] * X) ≈ cpu32[1] * Array(X)

    # value-only arithmetic stays on the GPU and keeps the pattern
    L = lincomb([1f0, -2f0, 0.5f0], gpu)
    @test pattern(L) === Pg && L.nzval isa CuVector
    @test Array(L.nzval) ≈ nonzeros(lincomb([1f0, -2f0, 0.5f0], cpu32))
    S = gpu[1] + 2f0 * gpu[2]
    @test Array(S.nzval) ≈ nonzeros(cpu32[1] + 2f0 * cpu32[2])
    @test norm(gpu[1]) ≈ norm(cpu32[1])
    @test dot(gpu[1], gpu[2]) ≈ dot(cpu32[1], cpu32[2])
    H = map_nonzeros(*, gpu[1], gpu[2])
    @test Array(H.nzval) ≈ nonzeros(cpu32[1]) .* nonzeros(cpu32[2])

    # batch: lincomb as cuBLAS gemv, products per matrix
    Bg = SharedSparseBatch(gpu)
    @test Bg.values isa CuMatrix
    cg = CUDA.rand(Float32, 3)
    @test Array(lincomb(cg, Bg).nzval) ≈ nonzeros(lincomb(Array(cg), cpu32))
    Yg = Bg * x
    @test Array(Yg) ≈ reduce(hcat, [A * xc for A in cpu32])

    # row-vector products on the GPU
    yg = CUDA.zeros(Float32, n)
    mul!(transpose(yg), transpose(x), gpu[1])
    @test Array(yg) ≈ vec(transpose(xc) * cpu32[1])
    @test Array(transpose(x) * Bg) ≈ reduce(vcat, [transpose(xc) * A for A in cpu32])

    # diagonal scaling on the GPU
    dg = CUDA.rand(Float32, n)
    @test Array((Diagonal(dg) * gpu[1]).nzval) ≈ nonzeros(Diagonal(Array(dg)) * cpu32[1])
    @test Array((gpu[1] * Diagonal(dg)).nzval) ≈ nonzeros(cpu32[1] * Diagonal(Array(dg)))

    # transpose plan on the GPU
    plan = TransposePlan(P32)
    gplan = CUDA.cu(plan)          # moves via Adapt; perm stays Int
    At = transpose_values(gplan, gpu[1])
    @test Array(At * x) ≈ transpose(cpu32[1]) * xc

    # back to the CPU
    P2, back = adapt_shared(Array, gpu)
    @test all(back .== cpu32)
end
end
