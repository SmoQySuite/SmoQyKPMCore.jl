@testitem "Jackson Kernel" begin

    # closed-form values for M = 3 coefficients, where M + 1 = 4
    @test apply_jackson_kernel(ones(3)) ≈ [1.0, sqrt(2)/2, 1/4]

    # closed-form values for M = 2 coefficients, where M + 1 = 3
    @test apply_jackson_kernel(ones(2)) ≈ [1.0, 1/2]

    # general properties of the kernel for larger M
    M = 50
    g = apply_jackson_kernel(ones(M))
    # the zeroth coefficient is unchanged
    @test g[1] ≈ 1.0
    # all damping factors are strictly positive, including the last one
    @test all(>(0), g)
    @test g[end] > 1e-6
    # damping factors are monotonically decreasing
    @test issorted(g, rev = true)

    # in-place version modifies the input
    c = randn(M)
    c′ = copy(c)
    apply_jackson_kernel!(c′)
    @test c′ ≈ c .* g

    # in-place version for KPMExpansion is consistent with vector version
    func(x) = exp(-x^2)
    bounds = (-2.0, 2.0)
    kpm_expansion = KPMExpansion(func, bounds, M)
    coefs = kpm_expansion.buf[1:M]
    apply_jackson_kernel!(kpm_expansion)
    @test kpm_expansion.buf[1:M] ≈ coefs .* g
end
