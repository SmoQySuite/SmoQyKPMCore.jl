@testitem "Operator Forms" begin

    using LinearAlgebra

    # custom operator type that only supports the three-argument mul!
    struct ChainOperator
        L::Int
    end
    function LinearAlgebra.mul!(y::AbstractVecOrMat, H::ChainOperator, x::AbstractVecOrMat)
        L = H.L
        for i in 1:L
            @views @. y[i,:] = x[mod1(i+1,L),:] + x[mod1(i-1,L),:]
        end
        return y
    end

    # same operator as a dense matrix and as a function
    L = 10
    H = zeros(L, L)
    for i in 1:L
        H[i, mod1(i+1,L)] = H[mod1(i+1,L), i] = 1.0
    end
    H_func(y, x) = mul!(y, H, x)
    H_op = ChainOperator(L)

    bounds = (-2.1, 2.1)
    func(x) = exp(-x^2)

    v = [cos(0.7*i) + 0.1 for i in 1:L]
    R = [cos(0.3*i*n) + 0.1*n for i in 1:L, n in 1:3]

    # exact F(H) for comparison
    e, V = eigen(Symmetric(H))
    F_exact = V * Diagonal(func.(e)) * V'

    for M in (1, 2, 3, 30)
        kpm_expansion = KPMExpansion(func, bounds, M)
        coefs = kpm_expansion.buf[1:M]

        # results using the dense matrix
        w = kpm_mul(H, coefs, bounds, R)
        S = kpm_dot(H, coefs, bounds, R, R)
        μ = kpm_moments(M, H, bounds, R, R)

        # all operator forms agree
        for A in (H_func, H_op)
            @test kpm_mul(A, coefs, bounds, R) ≈ w
            @test kpm_mul(A, coefs, bounds, v) ≈ kpm_mul(H, coefs, bounds, v)
            @test kpm_dot(A, coefs, bounds, R, R) ≈ S
            @test kpm_dot(A, coefs, bounds, R) ≈ S
            @test kpm_moments(M, A, bounds, R, R) ≈ μ
            @test kpm_moments(M, A, bounds, R) ≈ μ
        end

        # in-place multiplication where input and output are the same array
        u = copy(R)
        kpm_lmul!(H, coefs, u, bounds)
        @test u ≈ w
        u = copy(R)
        kpm_lmul!(H_op, kpm_expansion, u)
        @test u ≈ w

        # for a well converged expansion, compare against the exact result
        if M == 30
            @test w ≈ F_exact * R
            @test kpm_eval(H, kpm_expansion) ≈ F_exact
        end
    end
end
