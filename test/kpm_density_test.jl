@testitem "KPM Density" begin

    using LinearAlgebra

    # system size
    L = 32

    # 1D chain shifted so the spectrum lies in [1, 5], i.e. not centered on zero
    H = Matrix(SymTridiagonal(fill(3.0, L), fill(-1.0, L-1)))

    # bounds on spectrum that are not centered on zero
    bounds = (0.5, 5.75)
    W = bounds[2] - bounds[1]
    c = (bounds[1] + bounds[2]) / 2

    # number of moments
    M = 64

    # using the identity for R gives the exact trace, so μ₀ = L
    R = Matrix{Float64}(I, L, L) * sqrt(L)
    μ = kpm_moments(M, H, bounds, R)
    @test μ[1] ≈ L

    # evaluate density at P points
    P = 256
    ρ, ϵ = kpm_density(P, μ, bounds)

    # energies span the bounds and are correctly centered
    @test all(bounds[1] .< ϵ .< bounds[2])
    @test sum(ϵ) / P ≈ c

    # Chebyshev-Gauss quadrature weights, exact for the polynomial expansion
    x = (ϵ .- c) ./ (W/2)
    w = (π/P) .* sqrt.(1 .- x.^2) .* (W/2)

    # integral of density equals μ₀ = L
    @test dot(w, ρ) ≈ L

    # first moment of density equals tr[H]
    @test dot(w, ϵ .* ρ) ≈ tr(H)

    # second moment of density equals tr[H²]
    @test dot(w, ϵ.^2 .* ρ) ≈ tr(H^2)

    # passing the bandwidth W is equivalent to passing bounds (-W/2, W/2)
    ρW, ϵW = kpm_density(P, μ, W)
    ρb, ϵb = kpm_density(P, μ, (-W/2, W/2))
    @test ρW ≈ ρb
    @test ϵW ≈ ϵb
end
