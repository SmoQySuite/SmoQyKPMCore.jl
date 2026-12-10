@testitem "Workspace Allocation" begin

    using LinearAlgebra

    _zeros_like = SmoQyKPMCore._zeros_like

    # dense inputs give a zeroed dense array of the same element type
    for X in (rand(Float32, 5), rand(ComplexF64, 5, 2), view(rand(5, 4), :, 1:2))
        tmp = _zeros_like(X, size(X)..., 3)
        @test tmp isa Array{eltype(X), ndims(X)+1}
        @test size(tmp) == (size(X)..., 3)
        @test iszero(tmp)
    end

    # structured inputs fall back to a dense array
    D = Diagonal(rand(5))
    tmp = _zeros_like(D, size(D)..., 3)
    @test tmp isa Array{Float64, 3}
    @test iszero(tmp)

    # default workspaces give the same results as explicitly passed ones
    A = Matrix(SymTridiagonal(zeros(8), ones(7)))
    bounds = (-2.5, 2.5)
    kpm_expansion = KPMExpansion(x -> exp(-x^2), bounds, 10)
    R = [cos(0.3*i*n) for i in 1:8, n in 1:3]
    @test kpm_dot(A, kpm_expansion, R) ≈ kpm_dot(A, kpm_expansion, R, zeros(8, 3, 3))
    @test kpm_mul(A, kpm_expansion, R) ≈ kpm_mul(A, kpm_expansion.buf[1:10], bounds, R, zeros(8, 3, 3))

    # kpm_mul with a KPMExpansion accepts and uses an explicitly passed workspace
    tmp = zeros(8, 3, 3)
    @test kpm_mul(A, kpm_expansion, R, tmp) ≈ kpm_mul(A, kpm_expansion, R)
    @test !iszero(tmp)
end
