@testitem "Matrix kpm_eval" begin

    using LinearAlgebra

    # function to expand, and its exact action on a Hermitian matrix via eigendecomposition
    func(x) = exp(-x^2)
    function exact(A)
        e, V = eigen(Hermitian(Matrix(A)))
        return V * Diagonal(func.(e)) * V'
    end

    # expansion parameters
    N = 12
    M = 60
    bounds = (-2.5, 2.5)
    kpm_expansion = KPMExpansion(func, bounds, M)
    coefs = kpm_expansion.buf[1:M]

    # dense real symmetric matrix with spectrum inside bounds
    X = [sin(i*j) + cos(i+j) for i in 1:N, j in 1:N]
    X = (X + X') / 2
    X *= 2 / opnorm(X)

    # dense complex hermitian matrix with spectrum inside bounds
    Z = [sin(i*j) + im*cos(i-2j) for i in 1:N, j in 1:N]
    Z = (Z + Z') / 2
    Z *= 2 / opnorm(Z)

    # nearest-neighbor chain with spectrum in [-2, 2]
    T = SymTridiagonal(zeros(N), ones(N-1))

    # real matrices, in both dense and structured forms
    for A in (X, Symmetric(X), Hermitian(X), T)
        F = kpm_eval(A, kpm_expansion)
        @test F isa Matrix{Float64}
        @test F ≈ exact(A) atol = 1e-10
        @test kpm_eval(A, coefs, bounds) ≈ F
    end

    # complex hermitian matrices, in both dense and structured forms
    for A in (Z, Hermitian(Z))
        F = kpm_eval(A, coefs, bounds)
        @test F isa Matrix{ComplexF64}
        @test F ≈ exact(A) atol = 1e-10
    end

    # diagonal input now returns a dense matrix with the expected diagonal
    D = Diagonal(collect(range(-2.0, 2.0, length = N)))
    F = kpm_eval(D, kpm_expansion)
    @test F isa Matrix{Float64}
    @test F ≈ exact(D) atol = 1e-10
end
