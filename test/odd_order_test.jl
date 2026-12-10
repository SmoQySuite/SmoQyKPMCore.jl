@testitem "Odd and Even Expansion Orders" begin

    using LinearAlgebra

    # system size and number of vectors
    N = 12
    Nᵣᵥ = 4

    # dense real symmetric matrix with spectrum inside bounds
    A = [sin(i*j) + cos(i+j) for i in 1:N, j in 1:N]
    A = (A + A') / 2
    A *= 2 / opnorm(A)
    bounds = (-2.5, 2.5)

    # deterministic vectors
    R = [cos(0.3*i*n) + 0.1*n for i in 1:N, n in 1:Nᵣᵥ]

    # function to expand
    func(x) = exp(-x^2)

    # matrix-vector multiply that counts how many times it is called
    count = Ref(0)
    A_counting(y, x) = (count[] += 1; mul!(y, A, x))

    for M in 1:11

        # R-only moments agree with general U,V moments
        μ_UV = kpm_moments(M, A, bounds, R, R)
        μ_R = kpm_moments(M, A, bounds, R)
        @test μ_R ≈ μ_UV

        # R-only moments only need cld(M,2) matrix-vector products
        count[] = 0
        μ_count = kpm_moments(M, A_counting, bounds, R)
        @test count[] == cld(M, 2)
        @test μ_count ≈ μ_R

        # R-only inner product agrees with general U,V inner product
        kpm_expansion = KPMExpansion(func, bounds, M)
        S_UV = kpm_dot(A, kpm_expansion, R, R)
        S_R = kpm_dot(A, kpm_expansion, R)
        @test S_R ≈ S_UV

        # R-only inner product only needs cld(M,2) matrix-vector products
        count[] = 0
        S_count = kpm_dot(A_counting, kpm_expansion, R)
        @test count[] == cld(M, 2)
        @test S_count ≈ S_R

        # scalar evaluation agrees with matrix evaluation on a diagonal matrix
        x = collect(range(-2.0, 2.0, length = 7))
        F_scalar = [kpm_eval(xi, kpm_expansion) for xi in x]
        F_matrix = diag(kpm_eval(Diagonal(x), kpm_expansion))
        @test F_scalar ≈ F_matrix
    end

    # a single coefficient gives a constant, c₀⋅T₀ = c₀
    @test kpm_eval(0.3, [0.7], bounds) == 0.7
end
