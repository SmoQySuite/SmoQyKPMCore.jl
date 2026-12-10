@testitem "Lanczos" begin

    using LinearAlgebra

    # system size and number of starting vectors
    N = 12
    Nv = 3

    # dense real symmetric matrix
    A = [sin(i*j) + cos(i+j) for i in 1:N, j in 1:N]
    A = (A + A') / 2

    # positive definite matrix used as non-trivial S
    S = Diagonal([1.0 + 0.1*i for i in 1:N])

    # deterministic starting vectors
    V = [cos(0.3*i*n) + 0.1*n for i in 1:N, n in 1:Nv]

    # a single Lanczos iteration gives the Rayleigh quotient
    for n in 1:Nv
        v = V[:,n]
        α₁ = dot(v, A*v) / dot(v, v)
        T = lanczos(1, copy(v), A)
        @test size(T) == (1, 1)
        @test T[1,1] ≈ α₁
    end

    # matrix version with a single iteration
    Ts = lanczos(1, copy(V), A)
    @test length(Ts) == Nv
    for n in 1:Nv
        v = V[:,n]
        @test Ts[n][1,1] ≈ dot(v, A*v) / dot(v, v)
    end

    # matrix version agrees column-by-column with vector version, with and without S
    for niters in (1, 2, 5, N), S′ in (I, S)
        Tm = lanczos(niters, copy(V), A, S′)
        for n in 1:Nv
            T = lanczos(niters, V[:,n], A, S′)
            @test Tm[n] ≈ T
        end
    end

    # with a full set of iterations the extremal eigenvalues are reproduced
    T = lanczos(N, V[:,1], A)
    @test eigmin(T) ≈ eigmin(A)
    @test eigmax(T) ≈ eigmax(A)

    # lanczos does not modify its input, and agrees with lanczos! applied to a copy
    for v in (V[:,1], V)
        v₀ = copy(v)
        Tv = lanczos(5, v, A)
        @test v == v₀
        αs = zeros(5, size(v)[2:end]...)
        βs = zeros(4, size(v)[2:end]...)
        T! = lanczos!(αs, βs, copy(v), A)
        @test Tv == T!
    end

    # lanczos leaves a zero input vector unmodified
    v = zeros(N)
    T = lanczos(5, v, A)
    @test iszero(v)
    @test all(isfinite, T)

    # a zero column in the matrix of starting vectors is replaced by a random vector
    V₀ = copy(V)
    V₀[:,2] .= 0
    Tm = lanczos(5, V₀, A)
    @test all(T -> all(isfinite, T), Tm)
    # columns that were not zero are unaffected
    @test Tm[1] ≈ lanczos(5, V[:,1], A)
    @test Tm[3] ≈ lanczos(5, V[:,3], A)

    # running past the dimension of the Krylov space stays finite and still
    # reproduces the extremal eigenvalues, with and without S
    for S′ in (I, S)
        Tks = lanczos(2N, V, A, S′)
        Tk = lanczos(2N, V[:,1], A, S′)
        @test all(isfinite, Tk)
        @test all(T -> all(isfinite, T), Tks)
        λ = eigvals(Matrix(A) * Matrix(S′ * I(N)))
        @test eigmin(Tk) ≈ minimum(real, λ)
        @test eigmax(Tk) ≈ maximum(real, λ)
    end
end
