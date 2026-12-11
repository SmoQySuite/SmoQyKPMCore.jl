@doc raw"""
    kpm_coefs(func::Function, bounds, M::Int, N::Int = 2*M)
    
Calculate and return the Chebyshev expansion coefficients.
Refer to [`kpm_coefs!`](@ref) for more information.
"""
function kpm_coefs(func::Function, bounds, M::Int, N::Int = 2*M)

    coefs = zeros(eltype(bounds), M)
    buf = zeros(eltype(bounds), N)
    r2rplan = FFTW.plan_r2r!(buf, FFTW.REDFT10)
    kpm_coefs!(
        coefs, func, bounds, buf, r2rplan
    )

    return coefs
end

@doc raw"""
    kpm_coefs!(
        coefs::AbstractVector{T}, func::Function, bounds,
        buf::AbstractVector{T} = zeros(T, 2*length(coefs)),
        r2rplan = FFTW.plan_r2r!(buf, FFTW.REDFT10)
    ) where {T<:AbstractFloat}

Calculate and record the first `M = length(coefs)` Chebyshev polynomial expansion coefficients in the vector `coefs`
for the function `func` on the interval `(bounds[1], bounds[2])`. Here `length(buf)` is the number of
Chebyshev nodes on the interval at which `func` is evaluated when performing Chebyshev-Gauss
quadrature to compute the Chebyshev polynomial expansion coefficients.
"""
function kpm_coefs!(
    coefs::AbstractVector{T}, func::Function, bounds,
    buf::AbstractVector{T} = zeros(T, 2*length(coefs)),
    r2rplan = FFTW.plan_r2r!(buf, FFTW.REDFT10)
) where {T<:AbstractFloat}

    M = length(coefs)
    N = length(buf)
    @assert N ≥ M
    @assert eltype(bounds) == T
    a, b = _rescaling_coefficients(bounds)
    for i in eachindex(buf)
        A′ = cos((i-0.5)π / N)
        A = (A′ - b)/a
        buf[i] = func(A)
    end
    mul!(buf, r2rplan, buf)
    buf ./= N
    buf[1] /= 2
    @views @. coefs = buf[1:M]

    return nothing
end


@doc raw"""
    kpm_moments(
        M::Int, A::TA, bounds, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a vector, calculate and return the first ``M`` moments as
```math
\mu_m = \langle R | T_m(A^\prime) | R \rangle
```
where ``A^\prime`` is the rescaled version of ``A`` using the `bounds`.
If ``R`` is a matrix then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle R_n | T_m(A^\prime) | R_n \rangle,
```
where ``| R_n \rangle`` is the n'th column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments(
    M::Int, A::TA, bounds, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    μ = zeros(eltype(R), M)
    kpm_moments!(μ, A, bounds, R, tmp)

    return μ
end

@doc raw"""
    kpm_moments(
        M::Int, A::TA, bounds, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are vectors then calculate and return the first ``M`` moments
```math
\mu_m = \langle U | T_m(A^\prime) | V \rangle,
```
where ``A^\prime`` is the rescaled version of ``A`` using the `bounds`.
If ``U`` and ``V`` are matrices then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle U_n | T_m(A^\prime) | V_n \rangle,
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the n'th columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments(
    M::Int, A::TA, bounds, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    μ = zeros(eltype(U), M)
    kpm_moments!(μ, A, bounds, U, V, tmp)

    return μ
end

@doc raw"""
    kpm_moments!(
        μ::AbstractVector, A::TA, bounds, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a vector, calculate and return the first ``M`` moments as
```math
\mu_m = \langle R | T_m(A^\prime) | R \rangle
```
where ``A^\prime`` is the rescaled version of ``A`` using the `bounds`.
If ``R`` is a matrix then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle R_n | T_m(A^\prime) | R_n \rangle,
```
where ``| R_n \rangle`` is the n'th column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments!(
    μ::AbstractVector, A::TA, bounds, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    αₘ   = selectdim(tmp, ndims(tmp), 1)
    αₘ₋₁ = selectdim(tmp, ndims(tmp), 2)
    αₘ₋₂ = selectdim(tmp, ndims(tmp), 3)
    # order of expansion
    N = length(μ)
    # number of iterations, each of which computes up to two moments
    Nₙ = cld(N, 2)
    # number of random vectors
    Nᵣᵥ = size(R, 2)
    # calculate rescaling coefficients
    a, b = _rescaling_coefficients(bounds)
    # α₁ = R
    copyto!(αₘ₋₂, R)
    # α₂ = A′⋅α₁ where A′ is scaled A
    _scaled_matrix_multiply!(αₘ₋₁, A, αₘ₋₂, a, b)
    # μ₁ = tr[Rᵀ⋅R]
    μ₁ = dot(αₘ₋₂, αₘ₋₂)/Nᵣᵥ
    # μ₂ = tr[Rᵀ⋅α₂]
    μ₂ = dot(αₘ₋₁, αₘ₋₂)/Nᵣᵥ
    # iterate over remaining terms in sum
    for n in 1:Nₙ
        # μ₂ₘ₋₁ = 2⋅αₘ₋₂ᵀ⋅αₘ₋₂ - μ₁
        μ[2*n-1] = 2 * dot(αₘ₋₂,αₘ₋₂)/Nᵣᵥ - μ₁
        # μ₂ₘ = 2⋅αₘ₋₁ᵀ⋅αₘ₋₂ - μ₂, skipped on the last iteration if N is odd
        if 2*n ≤ N
            μ[2*n] = 2 * dot(αₘ₋₁,αₘ₋₂)/Nᵣᵥ - μ₂
        end
        # the next Chebyshev vector is not needed after the last iteration
        n == Nₙ && break
        # advance recurrence, after which αₘ₋₁ holds the next Chebyshev vector
        αₘ, αₘ₋₁, αₘ₋₂ = _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A, a, b)
    end

    return nothing
end

@doc raw"""
    kpm_moments!(
        μ::AbstractVector, A::TA, bounds, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are vectors then calculate and return the first ``M`` moments
```math
\mu_m = \langle U | T_m(A^\prime) | V \rangle,
```
where ``A^\prime`` is the rescaled version of ``A`` using the `bounds`.
If ``U`` and ``V`` are matrices then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle U_n | T_m(A^\prime) | V_n \rangle,
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the n'th columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments!(
    μ::AbstractVector, A::TA, bounds, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    αₘ = selectdim(tmp, ndims(tmp), 1)
    αₘ₋₁ = selectdim(tmp, ndims(tmp), 2)
    αₘ₋₂ = selectdim(tmp, ndims(tmp), 3)

    λmin, λmax = bounds
    a, b = _rescaling_coefficients(λmin, λmax)
    # order of expansion
    N = length(μ)
    # number of random vectors
    Nᵣᵥ = size(U, 2)
    # αₘ₋₂ = T₀(A′)⋅V = V
    copyto!(αₘ₋₂, V)
    # μ₁ = Uᵀ⋅T₀(A′)⋅V
    μ[1] = dot(U, αₘ₋₂)/Nᵣᵥ
    N == 1 && return nothing
    # αₘ₋₁ = T₁(A′)⋅V = A′⋅V
    _scaled_matrix_multiply!(αₘ₋₁, A, αₘ₋₂, a, b)
    # μ₂ = Uᵀ⋅T₁(A′)⋅V
    μ[2] = dot(U, αₘ₋₁)/Nᵣᵥ
    # iterate over remaining orders of expansion n = 3,...,N
    for n in 3:N
        # advance recurrence, after which αₘ₋₁ holds the next Chebyshev vector
        αₘ, αₘ₋₁, αₘ₋₂ = _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A, a, b)
        # μₘ = Uᵀ⋅Tₘ(A′)⋅V
        μ[n] = dot(U, αₘ₋₁)/Nᵣᵥ
    end

    return nothing
end


@doc raw"""
    kpm_density(
        N::Int, μ::T, W
    ) where {T<:AbstractVector}

Given the KPM moments ``\mu``, evaluate the corresponding spectral
density ``\rho(\epsilon)`` at ``N`` energy points ``\epsilon``, where
``W`` is the spectral bandwidth or the bounds of the spectrum.
This function returns both ``\rho(\epsilon)`` and ``\epsilon``.
"""
function kpm_density(
    N::Int, μ::T, W
) where {T<:AbstractVector}

    ρ = T(undef, N)
    ϵ = T(undef, N)
    kpm_density!(ρ, ϵ, μ, W)

    return (ρ, ϵ)
end

@doc raw"""
    kpm_density!(
        ρ::AbstractVector{T},
        ϵ::AbstractVector{T},
        μ::AbstractVector{T},
        bounds,
        r2rplan = FFTW.plan_r2r!(ρ, FFTW.REDFT01)
    ) where {T<:AbstractFloat}

Given the KPM moments ``\mu``, calculate the spectral density ``\rho(\epsilon)``
and corresponding energies ``\epsilon`` where it is evaluated. Here `bounds`
bounds the eigenspectrum, `(bounds[1], bounds[2])`.

The density is evaluated at the `N = length(ρ)` Chebyshev nodes ``x_k = \cos(\pi (k - 1/2)/N)``,
mapped to the energies ``\epsilon_k = x_k W/2 + (\lambda_{\rm min} + \lambda_{\rm max})/2``
where ``W = \lambda_{\rm max} - \lambda_{\rm min}``, such that
```math
\rho(\epsilon_k) = \frac{2}{W} \frac{1}{\pi \sqrt{1 - x_k^2}} \left[ \mu_0 + 2 \sum_{m=1}^{M-1} \mu_m T_m(x_k) \right].
```
The density is normalized such that ``\int \rho(\epsilon) \, d\epsilon = \mu_0``.
Note that the energies ``\epsilon_k`` are returned in descending order.
"""
function kpm_density!(
    ρ::AbstractVector{T},
    ϵ::AbstractVector{T},
    μ::AbstractVector{T},
    bounds,
    r2rplan = FFTW.plan_r2r!(ρ, FFTW.REDFT01)
) where {T<:AbstractFloat}

    @assert length(ρ) == length(ϵ)
    @assert length(ρ) ≥ length(μ)
    λmin, λmax = bounds
    W = λmax - λmin
    c = (λmax + λmin)/2
    N = length(ρ)
    fill!(ρ, 0)
    copyto!(ρ, μ)
    mul!(ρ, r2rplan, ρ)
    @. ϵ  = cos(π*((1:N)-0.5)/N)
    @. ρ *= (2/W) / (π*sqrt(1-ϵ^2))
    @. ϵ  = ϵ*(W/2) + c

    return nothing
end

@doc raw"""
    kpm_density!(
        ρ::AbstractVector{T},
        ϵ::AbstractVector{T},
        μ::AbstractVector{T},
        W::T,
        r2rplan = FFTW.plan_r2r!(ρ, FFTW.REDFT01)
    ) where {T<:AbstractFloat}

Given the KPM moments ``\mu``, calculate the spectral density ``\rho(\epsilon)``
and corresponding energies ``\epsilon`` where it is evaluated.
Here ``W`` is the spectral bandwidth, and the spectrum is assumed to be centered
on zero, i.e. this is equivalent to passing `bounds = (-W/2, W/2)`.
"""
function kpm_density!(
    ρ::AbstractVector{T},
    ϵ::AbstractVector{T},
    μ::AbstractVector{T},
    W::T,
    r2rplan = FFTW.plan_r2r!(ρ, FFTW.REDFT01)
) where {T<:AbstractFloat}

    kpm_density!(ρ, ϵ, μ, (-W/2, W/2), r2rplan)

    return nothing
end

@doc raw"""
    kpm_dot(
        coefs::T, moments::T
    ) where {T<:AbstractVector}

Calculate the inner product
```math
\langle c | \mu \rangle = \sum_{m=1}^M c_m \cdot \mu_m,
```
where ``c_m`` are the KPM expansion coefficients, and ``\mu_m`` are the KPM moments.
"""
function kpm_dot(
    coefs::T, moments::T
) where {T<:AbstractVector}

    return dot(coefs, moments)
end

@doc raw"""
    kpm_dot(
        A::TA, coefs::AbstractVector, bounds, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a single vector, then calculate the inner product
```math
\begin{align*}
S & = \langle R | F(A^\prime) | R \rangle \\
  & = \sum_{m=1}^M \langle R | c_m T_m(A^\prime) | R \rangle
\end{align*},
```
where ``A^\prime`` is the scaled version of ``A`` using the `bounds`.
If ``R`` is a matrix, then calculate
```math
\begin{align*}
S & = \langle R | F(A^\prime) | R \rangle \\
 & = \frac{1}{N} \sum_{n=1}^N \sum_{m=1}^M \langle R_n | c_m T_m(A^\prime) | R_n \rangle
\end{align*},
```
where ``| R_n \rangle`` is a column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_dot(
    A::TA, coefs::AbstractVector, bounds, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    αₘ   = selectdim(tmp, ndims(tmp), 1)
    αₘ₋₁ = selectdim(tmp, ndims(tmp), 2)
    αₘ₋₂ = selectdim(tmp, ndims(tmp), 3)
    # order of expansion
    N = length(coefs)
    # number of iterations, each of which accounts for up to two terms
    Nₙ = cld(N, 2)
    # number of random vectors
    Nᵣᵥ = size(R, 2)
    # initialize S = 0
    S = zero(eltype(R))
    # calculate rescaling coefficients
    a, b = _rescaling_coefficients(bounds)
    # α₁ = R
    copyto!(αₘ₋₂, R)
    # α₂ = A′⋅α₁ where A′ is scaled A
    _scaled_matrix_multiply!(αₘ₋₁, A, αₘ₋₂, a, b)
    # μ₁ = tr[Rᵀ⋅R] = tr[α₁ᵀ⋅α₁]
    μ₁ = dot(αₘ₋₂, αₘ₋₂)/Nᵣᵥ
    # μ₂ = tr[α₂ᵀ⋅R] = tr[α₂ᵀ⋅α₁]
    μ₂ = dot(αₘ₋₁, αₘ₋₂)/Nᵣᵥ
    # iterate over remaining terms in sum
    for n in 1:Nₙ
        # S = S + c₂ₘ₋₁⋅(2⋅αₘ₋₂ᵀ⋅αₘ₋₂ - μ₁)
        S += coefs[2*n-1] * (2 * dot(αₘ₋₂,αₘ₋₂)/Nᵣᵥ - μ₁)
        # S = S + c₂ₘ⋅(2⋅αₘ₋₁ᵀ⋅αₘ₋₂ - μ₂), skipped on the last iteration if N is odd
        if 2*n ≤ N
            S += coefs[2*n] * (2 * dot(αₘ₋₁,αₘ₋₂)/Nᵣᵥ - μ₂)
        end
        # the next Chebyshev vector is not needed after the last iteration
        n == Nₙ && break
        # advance recurrence, after which αₘ₋₁ holds the next Chebyshev vector
        αₘ, αₘ₋₁, αₘ₋₂ = _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A, a, b)
    end

    return S
end

@doc raw"""
    kpm_dot(
        A::TA, coefs::AbstractVector, bounds, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are single vectors, then calculate the inner product
```math
\begin{align*}
S & = \langle U | F(A^\prime) | V \rangle \\
  & = \sum_{m=1}^M \langle U | c_m T_m(A^\prime) | V \rangle
\end{align*},
```
where ``A^\prime`` is the scaled version of ``A`` using the `bounds`.
If ``U`` and ``V`` are matrices, then calculate
```math
\begin{align*}
S & = \langle U | F(A^\prime) | V \rangle \\
  & = \frac{1}{N} \sum_{n=1}^N \sum_{m=1}^M \langle U_n | c_m T_m(A^\prime) | V_n \rangle
\end{align*},
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_dot(
    A::TA, coefs::AbstractVector, bounds, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    αₘ = selectdim(tmp, ndims(tmp), 1)
    αₘ₋₁ = selectdim(tmp, ndims(tmp), 2)
    αₘ₋₂ = selectdim(tmp, ndims(tmp), 3)
    λmin, λmax = bounds
    a, b = _rescaling_coefficients(λmin, λmax)
    # order of expansion
    N = length(coefs)
    # number of random vectors
    Nᵣᵥ = size(U, 2)
    # αₘ₋₂ = T₀(A′)⋅V = V
    copyto!(αₘ₋₂, V)
    # S = c₁⋅⟨U|T₀(A′)|V⟩
    S = coefs[1] * dot(U, αₘ₋₂) / Nᵣᵥ
    N == 1 && return S
    # αₘ₋₁ = T₁(A′)⋅V = A′⋅V
    _scaled_matrix_multiply!(αₘ₋₁, A, αₘ₋₂, a, b)
    # S = S + c₂⋅⟨U|T₁(A′)|V⟩
    S += coefs[2] * dot(U, αₘ₋₁) / Nᵣᵥ
    # iterate over remaining orders of expansion n = 3,...,N
    for n in 3:N
        # advance recurrence, after which αₘ₋₁ holds the next Chebyshev vector
        αₘ, αₘ₋₁, αₘ₋₂ = _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A, a, b)
        # S = S + cₘ⋅⟨U|Tₘ(A′)|V⟩
        S += coefs[n] * dot(U, αₘ₋₁) / Nᵣᵥ
    end

    return S
end


@doc raw"""
    kpm_mul(
        A::TA, coefs::AbstractVector, bounds, v::T, tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluate and return the vector ``v^\prime = F(A) \cdot v`` where ``F(A)`` is represented by the Chebyshev expansion.
For more information refer to [`kpm_mul!`](@ref).

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_mul(
    A::TA, coefs::AbstractVector, bounds, v::T, tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    v′ = similar(v)
    kpm_mul!(v′, A, coefs, bounds, v, tmp)

    return v′
end

@doc raw"""
    kpm_mul!(
        v′::T, A::TA, coefs::AbstractVector, bounds, v::T,
        tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluates ``v^\prime = F(A) \cdot v``, writing the result to ``v^\prime``, where ``F(A)`` is represented by the Chebyshev expansion.
Here `A` is either a function that can be called as `A(u,v)` to evaluate
``u = A\cdot v``, modifying `u` in-place, or is a type for which the operation `mul!(u, A, v)` is defined.
Passing a closure as `A` adds no allocations; see [The operator argument](@ref operator_argument).
The vector `coefs` contains Chebyshev expansion coefficients to approximate ``F(A)``, where the eigenspectrum
of ``A`` is contained in the interval `(bounds[1], bounds[2])` specified by the `bounds` argument.
The vector `v` is the vector getting multiplied by the Chebyshev expansion for ``F(A)``.
Lastly, `tmp` is an array used to avoid dynamic memory allocations.
"""
function kpm_mul!(
    v′::T, A::TA, coefs::AbstractVector, bounds, v::T,
    tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    αₘ = selectdim(tmp, ndims(tmp), 1)
    αₘ₋₁ = selectdim(tmp, ndims(tmp), 2)
    αₘ₋₂ = selectdim(tmp, ndims(tmp), 3)
    λmin, λmax = bounds
    a, b = _rescaling_coefficients(λmin, λmax)
    # order of expansion
    N = length(coefs)
    # αₘ₋₂ = T₀(A′)⋅v = v, copied first so that v′ and v may alias
    copyto!(αₘ₋₂, v)
    # v′ = c₁⋅T₀(A′)⋅v
    @. v′ = coefs[1] * αₘ₋₂
    N == 1 && return nothing
    # αₘ₋₁ = T₁(A′)⋅v = A′⋅v
    _scaled_matrix_multiply!(αₘ₋₁, A, αₘ₋₂, a, b)
    # v′ = v′ + c₂⋅T₁(A′)⋅v
    axpy!(coefs[2], αₘ₋₁, v′)
    # iterate over remaining orders of expansion n = 3,...,N
    for n in 3:N
        # advance recurrence, after which αₘ₋₁ holds the next Chebyshev vector
        αₘ, αₘ₋₁, αₘ₋₂ = _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A, a, b)
        # v′ = v′ + cₘ⋅Tₘ(A′)⋅v
        axpy!(coefs[n], αₘ₋₁, v′)
    end

    return nothing
end


@doc raw"""
    kpm_lmul!(
        A::TA, coefs::AbstractVector, v::T, bounds,
        tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluates ``v = F(A) \cdot v``, modifying ``v`` in-place, where ``F(A)`` is represented by the Chebyshev expansion.
Here `A` is either a function that can be called as `A(u,v)` to evaluate
``u = A\cdot v``, modifying `u` in-place, or is a type for which the operation `mul!(u, A, v)` is defined.
Passing a closure as `A` adds no allocations; see [The operator argument](@ref operator_argument).
The vector `coefs` contains Chebyshev expansion coefficients to approximate ``F(A)``, where the eigenspectrum
of ``A`` is contained in the interval `(bounds[1], bounds[2])` specified by the `bounds` argument.
The vector `v` is the vector getting multiplied by the Chebyshev expansion for ``F(A)``.
Lastly, `tmp` is an array used to avoid dynamic memory allocations.

!!! note
    Unlike [`kpm_mul!`](@ref) and the other functions in this package, here `v` comes *before* `bounds`
    in the argument list, i.e. `kpm_lmul!(A, coefs, v, bounds)` rather than `kpm_lmul!(A, coefs, bounds, v)`.
"""
function kpm_lmul!(
    A::TA, coefs::AbstractVector, v::T, bounds,
    tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    kpm_mul!(v, A, coefs, bounds, v, tmp)

    return nothing
end


@doc raw"""
    kpm_eval(x::AbstractFloat, coefs, bounds)

Evaluate ``F(x)`` where ``x`` is a real number in the interval `bounds[1] < x < bounds[2]`,
and the function ``F(\bullet)`` is represented by a Chebyshev expansion with coefficients given
by the vector `coefs`.
"""
function kpm_eval(x::AbstractFloat, coefs, bounds)

    # calculate rescaling coefficients
    a, b = _rescaling_coefficients(bounds)
    # calculate x′, a rescaling of x
    x′ = a * x + b
    # T₁, T₂ = 1, x′
    T₁, T₂ = one(x′), x′
    # F = c₁⋅T₁
    F = coefs[1]*T₁
    # F = c₁⋅T₁ + c₂⋅T₂, if there is more than one coefficient
    if length(coefs) ≥ 2
        F += coefs[2]*T₂
    end
    # rename Tₘ₋₁, Tₘ₋₂ = T₂, T₁
    Tₘ₋₁, Tₘ₋₂ = T₂, T₁
    for cₘ in @view coefs[3:end]
        # Tₘ = 2⋅x′⋅Tₘ₋₁ - Tₘ₋₂
        Tₘ = 2*x′*Tₘ₋₁ - Tₘ₋₂
        # F = cₘ⋅Tₘ + F
        F = cₘ * Tₘ + F
        # rename Tₘ₋₁, Tₘ₋₂ = Tₘ, Tₘ₋₁
        Tₘ₋₁, Tₘ₋₂ = Tₘ, Tₘ₋₁
    end

    return F
end

@doc raw"""
    kpm_eval(A::AbstractMatrix, coefs, bounds)

Evaluate and return the matrix ``F(A)``, where ``A`` is an operator with strictly real eigenvalues that
fall in the interval `(bounds[1], bounds[2])` specified by the `bounds` argument, and the function
``F(\bullet)`` is represented by a Chebyshev expansion with coefficients given by the vector `coefs`.
The result is always returned as a dense `Matrix`, regardless of the type of `A`.
"""
function kpm_eval(A::AbstractMatrix, coefs, bounds)

    F = Matrix{promote_type(eltype(A), eltype(coefs))}(undef, size(A))
    kpm_eval!(
        F, A, coefs, bounds
    )

    return F
end

@doc raw"""
    kpm_eval!(
        F::AbstractMatrix, A::TA, coefs::AbstractVector, bounds,
        tmp = similar(F, size(F)..., 3)
    ) where {TA}

Evaluate and write the matrix ``F(A)`` to `F`, where ``A`` is an operator with strictly real eigenvalues that
fall in the interval `(bounds[1], bounds[2])` specified by the `bounds` argument, and the function
``F(\bullet)`` is represented by a Chebyshev expansion with coefficients given by the vector `coefs`.
Lastly, `tmp` is used to avoid dynamic memory allocations.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_eval!(
    F::AbstractMatrix, A::TA, coefs::AbstractVector, bounds,
    tmp = _zeros_like(F, size(F)..., 3)
) where {TA}

    copyto!(F, I)
    kpm_mul!(F, A, coefs, bounds, F, tmp)

    return nothing
end

@doc raw"""
    apply_jackson_kernel!(coefs)

Modify the Chebyshev expansion coefficients by applying the Jackson kernel to them.
For ``M`` = `length(coefs)` coefficients, the ``m``'th coefficient (``m = 0, \dots, M-1``)
is multiplied by
```math
g_m = \frac{(M - m + 1) \cos\left(\frac{\pi m}{M+1}\right) + \sin\left(\frac{\pi m}{M+1}\right) \cot\left(\frac{\pi}{M+1}\right)}{M+1}.
```
"""
function apply_jackson_kernel!(coefs)

    Mp = length(coefs) + 1
    for (m, i) in enumerate(eachindex(coefs))
        m -= 1
        coefs[i] *= ((Mp-m)*cos(m*π/Mp) + sin(m*π/Mp)/tan(π/Mp))/Mp
    end

    return nothing
end

@doc raw"""
    apply_jackson_kernel(coefs)

Return the Chebyshev expansion coefficients transformed by the Jackson kernel.
"""
function apply_jackson_kernel(coefs)

    jackson_coefs = copy(coefs)
    apply_jackson_kernel!(jackson_coefs)

    return jackson_coefs
end

# calculate rescaling coefficient for given bounds
_rescaling_coefficients(bounds) = _rescaling_coefficients(bounds[1], bounds[2]) 

function _rescaling_coefficients(λ_min, λ_max)

    λ_diff = λ_max - λ_min
    λ_sum  = λ_max + λ_min
    return 2/λ_diff, -λ_sum/λ_diff
end

# evaluate y = A′⋅x = (a⋅A + b)⋅x , modifying y in-place where A′ is the scaled version of A
function _scaled_matrix_multiply!(y, A::TA, x, a, b) where {TA}

    # y = A⋅x
    _matrix_multiply!(y, A, x)
    # a⋅y + b⋅x = a⋅A⋅x + b⋅x = (a⋅A + b)⋅x = A′⋅x
    axpby!(b, x, a, y)

    return nothing
end

# Advance the Chebyshev recurrence by one step, computing Tₘ(A′)⋅v = 2⋅A′⋅αₘ₋₁ - αₘ₋₂,
# where αₘ₋₁ = Tₘ₋₁(A′)⋅v, αₘ₋₂ = Tₘ₋₂(A′)⋅v, A′ = a⋅A + b⋅I is the scaled version of A,
# and αₘ is a free buffer. Returns the three buffers renamed as (αₘ, αₘ₋₁, αₘ₋₂) for the
# next step, such that the returned αₘ₋₁ holds Tₘ(A′)⋅v and the returned αₘ is free.
# For an AbstractMatrix the five-argument mul! is used to compute the result in-place in
# αₘ₋₂, requiring two passes over the vectors instead of three. Otherwise A only needs to
# support the three-argument mul!(y, A, x), or be callable as A(y, x), and the result is
# written to the free buffer αₘ.
function _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A::AbstractMatrix, a, b)

    # αₘ₋₂ = 2a⋅A⋅αₘ₋₁ - αₘ₋₂
    mul!(αₘ₋₂, A, αₘ₋₁, 2a, -1)
    # αₘ₋₂ = αₘ₋₂ + 2b⋅αₘ₋₁ = 2⋅(a⋅A + b)⋅αₘ₋₁ - αₘ₋₂
    axpy!(2b, αₘ₋₁, αₘ₋₂)

    return αₘ, αₘ₋₂, αₘ₋₁
end

function _chebyshev_step!(αₘ, αₘ₋₁, αₘ₋₂, A::TA, a, b) where {TA}

    # αₘ = A′⋅αₘ₋₁
    _scaled_matrix_multiply!(αₘ, A, αₘ₋₁, a, b)
    # αₘ = 2⋅αₘ - αₘ₋₂
    axpby!(-1, αₘ₋₂, 2, αₘ)

    return αₘ₋₂, αₘ, αₘ₋₁
end

# evaluate y = A⋅x, modifying y in-place
_matrix_multiply!(y, A::Function, x) = A(y,x)
_matrix_multiply!(y, A, x) = mul!(y, A, x)

# allocate a zero-initialized workspace array of size `dims` with the same element type as `X`,
# on the same device as `X` (e.g. a CuArray for a CuArray input). Falls back to a dense Array
# if `similar` does not return a dense array, e.g. for sparse inputs.
function _zeros_like(X, dims...)

    tmp = similar(X, dims...)
    if !(tmp isa DenseArray)
        tmp = Array{eltype(X)}(undef, dims...)
    end
    fill!(tmp, zero(eltype(tmp)))

    return tmp
end