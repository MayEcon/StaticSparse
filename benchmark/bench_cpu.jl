# CPU benchmark: StaticSparse vs plain SparseArrays.
#
# Setup (once):   julia --project=benchmark -e 'using Pkg; Pkg.instantiate()'
# Run:            julia --project=benchmark benchmark/bench_cpu.jl [N1 N2 ...] [K=20]
#
# Matrices live on an N×N grid (5-point stencil, n = N² rows), the typical
# shape of a discretized 2-D state space. K matrices share that pattern and
# differ only in values. Grid sizes default to N = 100 and 300
# (n = 10,000 and 90,000). Results are printed as a Markdown table and also
# written to benchmark/results_cpu.md.

using StaticSparse, SparseArrays, LinearAlgebra, Random, Printf
using BenchmarkTools

Random.seed!(1)
BenchmarkTools.DEFAULT_PARAMETERS.seconds = 2.0

grid_sizes = [parse(Int, a) for a in ARGS if !startswith(a, "K=")]
isempty(grid_sizes) && (grid_sizes = [100, 300])
kargs = filter(a -> startswith(a, "K="), ARGS)
K = isempty(kargs) ? 20 : parse(Int, kargs[end][3:end])

# (row, col) index lists of a 5-point stencil on an N×N grid, diagonal included.
function stencil(N)
    idx(i, j) = (j - 1) * N + i
    rows, cols = Int[], Int[]
    for j in 1:N, i in 1:N
        k = idx(i, j)
        for (ii, jj) in ((i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if 1 <= ii <= N && 1 <= jj <= N
                push!(rows, k); push!(cols, idx(ii, jj))
            end
        end
    end
    return rows, cols, N^2
end

# Unsymmetric, diagonally dominant (off-diagonal row sum < 4 < diagonal).
general(rows, cols, n) = sparse(rows, cols, rand(length(rows)), n, n) + 5.0 * LinearAlgebra.I
# Symmetric positive definite (off-diagonal row sum < 8 < diagonal).
function spd(rows, cols, n)
    R = sparse(rows, cols, rand(length(rows)), n, n)
    return R + R' + 10.0 * LinearAlgebra.I
end

# What you would write with SparseArrays alone.
function sa_lincomb(c, Ss)
    L = c[1] * Ss[1]
    for i in 2:length(Ss)
        L = L + c[i] * Ss[i]
    end
    return L
end

# Apply each SparseMatrixCSC to the same x, one column of Y per matrix.
function sa_apply_all!(Y, Ss, x)
    for k in eachindex(Ss)
        mul!(view(Y, :, k), Ss[k], x)
    end
    return Y
end

fmt(t) = t < 1e-6 ? @sprintf("%.0f ns", t * 1e9) :
         t < 1e-3 ? @sprintf("%.1f µs", t * 1e6) :
         t < 1    ? @sprintf("%.2f ms", t * 1e3) : @sprintf("%.2f s", t)

results = Tuple{Int,Int,String,Float64,Float64}[]   # (n, nnz, op, t_sparsearrays, t_staticsparse)

for N in grid_sizes
    rows, cols, n = stencil(N)
    @info "Grid N=$N (n=$n), K=$K matrices"

    Ss = [general(rows, cols, n) for _ in 1:K]           # SparseMatrixCSC
    As = share_pattern(Ss)                               # same matrices, shared pattern
    Ps = [spd(rows, cols, n) for _ in 1:2]
    Bs = share_pattern(Ps)
    S1, S2, A1, A2 = Ss[1], Ss[2], As[1], As[2]
    @assert A1 == S1 && A2 == S2
    nz = nnz(S1)
    c = rand(K)
    x, y = rand(n), zeros(n)
    out = similar(A1)
    # A copy of A2 whose pattern is equal but a different object (O(nnz) check)
    A2eq = SharedSparseMatrix(SparsePattern(SparseMatrixCSC(A2)), copy(nonzeros(A2)))

    push!(results, (n, nz, "A + B",
        (@belapsed $S1 + $S2), (@belapsed $A1 + $A2)))
    push!(results, (n, nz, "A + B (equal, not identical pattern)",
        (@belapsed $S1 + $S2), (@belapsed $A1 + $A2eq)))
    push!(results, (n, nz, "lincomb of K=$K",
        (@belapsed sa_lincomb($c, $Ss)), (@belapsed lincomb($c, $As))))
    push!(results, (n, nz, "lincomb! of K=$K (in place)",
        (@belapsed sa_lincomb($c, $Ss)), (@belapsed lincomb!($out, $c, $As))))
    Bt = SharedSparseBatch(As)                           # nnz × K value matrix
    push!(results, (n, nz, "lincomb! of K=$K, SharedSparseBatch (gemv)",
        (@belapsed sa_lincomb($c, $Ss)), (@belapsed lincomb!($out, $c, $Bt))))
    Cm = rand(K, 8)
    outB = SharedSparseBatch(pattern(A1), 8)
    push!(results, (n, nz, "8 lincombs of K=$K, SharedSparseBatch (gemm)",
        (@belapsed [sa_lincomb($Cm[:, j], $Ss) for j in 1:8]), (@belapsed lincomb!($outB, $Cm, $Bt))))
    Yb = zeros(n, K)
    push!(results, (n, nz, "apply all K to one x (B * x)",
        (@belapsed sa_apply_all!($Yb, $Ss, $x)), (@belapsed mul!($Yb, $Bt, $x))))
    push!(results, (n, nz, "Hadamard A .* B",
        (@belapsed $S1 .* $S2), (@belapsed map_nonzeros(*, $A1, $A2))))
    push!(results, (n, nz, "A * x (mul!)",
        (@belapsed mul!($y, $S1, $x)), (@belapsed mul!($y, $A1, $x))))
    push!(results, (n, nz, "A' * x (mul!)",
        (@belapsed mul!($y, $(S1'), $x)), (@belapsed mul!($y, $(A1'), $x))))

    plan = TransposePlan(pattern(A1))
    At = transpose_values(plan, A1)
    push!(results, (n, nz, "materialize transpose",
        (@belapsed copy(transpose($S1))), (@belapsed transpose_values!($At, $plan, $A1))))

    # Factorizations: SparseArrays column = fresh factorization each time
    # (symbolic + numeric); StaticSparse column = numeric refactorization only.
    F = factorize_pattern(A1)
    push!(results, (n, nz, "LU (UMFPACK)",
        (@belapsed lu($S2)), (@belapsed refactor!($F, $A2))))
    G = factorize_pattern(Bs[1]; kind=:cholesky)
    P2, B2 = Ps[2], Bs[2]
    push!(results, (n, nnz(P2), "Cholesky (CHOLMOD)",
        (@belapsed cholesky(Hermitian($P2))), (@belapsed refactor!($G, $B2))))
    b = rand(n)
    push!(results, (n, nz, "refactor + solve (LU)",
        (@belapsed lu($S2) \ $b), (@belapsed refactor!($F, $A2) \ $b)))
end

io = IOBuffer()
println(io, "| n | nnz | operation | SparseArrays | StaticSparse | speedup |")
println(io, "|---:|---:|---|---:|---:|---:|")
for (n, nz, op, ta, tb) in results
    @printf(io, "| %d | %d | %s | %s | %s | %.1f× |\n", n, nz, op, fmt(ta), fmt(tb), ta / tb)
end
table = String(take!(io))
println()
print(table)
println("\nJulia ", VERSION, ", ", Sys.CPU_NAME, ", threads = ", Threads.nthreads(), ", BLAS threads = ", BLAS.get_num_threads())
write(joinpath(@__DIR__, "results_cpu.md"), table)
