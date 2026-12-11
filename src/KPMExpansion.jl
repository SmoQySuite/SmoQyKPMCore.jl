@doc raw"""
    mutable struct KPMExpansion{T<:AbstractFloat, Tfft<:FFTW.r2rFFTWPlan}

A type to represent the Chebyshev polynomial expansion used in the KPM algorithm.

# Fields
- `M::Int`: Order of the Chebyshev polynomial expansion.
- `bounds::NTuple{2,T}`: Bounds on eigenspectrum in the KPM algorithm.
- `buf::Vector{T}`: The first `M` elements of this vector contain the Chebyshev expansion coefficients.
- `r2rplan::Tfft`: Plan for performing DCT to efficiently calculate the Chebyshev expansion coefficients via Chebyshev-Gauss quadrature.
"""
mutable struct KPMExpansion{T<:AbstractFloat, Tfft<:FFTW.r2rFFTWPlan}

    M::Int
    bounds::NTuple{2,T}
    buf::Vector{T}
    r2rplan::Tfft
end

@doc raw"""
    KPMExpansion(func::Function, bounds, M::Int, N::Int = 2*M)

Initialize an instance of the [`KPMExpansion`](@ref) type to approximate the univariate function
`func`, called as `func(x)`, with an order `M` Chebyshev polynomial expansion on the interval
`bounds[1] < x < bounds[2]`. Here, `N ≥ M` is the number of points at which `func` is evaluated
on that specified interval, which are then used to calculate the expansion coefficients
via Chebyshev-Gauss quadrature.
"""
function KPMExpansion(func::Function, bounds, M::Int, N::Int = 2*M)

    @assert N ≥ M
    @assert (length(bounds) == 2) && (bounds[1] < bounds[2]) && (eltype(bounds) <: AbstractFloat)
    buf = zeros(eltype(bounds), N)
    r2rplan = FFTW.plan_r2r!(buf, FFTW.REDFT10)
    kpm_expansion = KPMExpansion(M, tuple(bounds...), buf, r2rplan)
    _kpm_coefs!(kpm_expansion, func)

    return kpm_expansion
end

# recompute the coefficients for an existing KPMExpansion
function _kpm_coefs!(kpm_expansion::KPMExpansion, func::Function)

    coefs = @view kpm_expansion.buf[1:kpm_expansion.M]
    kpm_coefs!(
        coefs, func, kpm_expansion.bounds, kpm_expansion.buf, kpm_expansion.r2rplan
    )

    return nothing
end


@doc raw"""
    kpm_update!(
        kpm_expansion::KPMExpansion{T}, func::Function, bounds, M::Int, N::Int = 2*M
    ) where {T<:AbstractFloat}

In-place update an instance of [`KPMExpansion`](@ref) to reflect new values for eigenspectrum `bounds`,
expansion order `M`, and number of points at which the expanded function is evaluated when computing the
expansion coefficients. This includes recomputing the expansion coefficients.
"""
function kpm_update!(
    kpm_expansion::KPMExpansion{T}, func::Function, bounds, M::Int, N::Int = 2*M
) where {T<:AbstractFloat}

    @assert N ≥ M
    @assert (length(bounds) == 2) && (bounds[1] < bounds[2]) && (eltype(bounds) == T)
    kpm_expansion.bounds = tuple(bounds...)
    kpm_expansion.M = M
    resize!(kpm_expansion.buf, N)
    kpm_expansion.r2rplan = FFTW.plan_r2r!(kpm_expansion.buf, FFTW.REDFT10)
    _kpm_coefs!(kpm_expansion, func)

    return nothing
end


@doc raw"""
    kpm_update_bounds!(
        kpm_expansion::KPMExpansion{T}, func::Function, bounds
    ) where {T<:AbstractFloat}

In-place update an instance of [`KPMExpansion`](@ref) to reflect new values for eigenspectrum `bounds`,
recomputing the expansion coefficients.
"""
function kpm_update_bounds!(
    kpm_expansion::KPMExpansion{T}, func::Function, bounds
) where {T<:AbstractFloat}

    @assert (length(bounds) == 2) && (bounds[1] < bounds[2]) && (eltype(bounds) == T)
    kpm_expansion.bounds = tuple(bounds...)
    _kpm_coefs!(kpm_expansion, func)

    return nothing
end


@doc raw"""
    kpm_update_order!(
        kpm_expansion::KPMExpansion, func::Function, M::Int, N::Int = 2*M
    )

In-place update the expansion order `M` for an instance of [`KPMExpansion`](@ref),
recomputing the expansion coefficients. It is also possible to update the number of
points `N` the function `func` is evaluated at to calculate the expansion coefficients.
"""
function kpm_update_order!(
    kpm_expansion::KPMExpansion, func::Function, M::Int, N::Int = 2*M
)

    @assert N ≥ M
    kpm_expansion.M = M
    resize!(kpm_expansion.buf, N)
    kpm_expansion.r2rplan = FFTW.plan_r2r!(kpm_expansion.buf, FFTW.REDFT10)
    _kpm_coefs!(kpm_expansion, func)

    return nothing
end


@doc raw"""
    kpm_moments(
        A::TA, kpm_expansion::KPMExpansion, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a vector, calculate and return the first `kpm_expansion.M` moments as
```math
\mu_m = \langle R | T_m(A^\prime) | R \rangle
```
where ``A^\prime`` is the rescaled version of ``A`` using the `kpm_expansion.bounds`.
If ``R`` is a matrix then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle R_n | T_m(A^\prime) | R_n \rangle,
```
where ``| R_n \rangle`` is the n'th column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments(
    A::TA, kpm_expansion::KPMExpansion, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    μ = zeros(eltype(R), kpm_expansion.M)
    kpm_moments!(μ, A, kpm_expansion.bounds, R, tmp)

    return μ
end

@doc raw"""
    kpm_moments(
        A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are vectors then calculate and return the first `kpm_expansion.M` moments
```math
\mu_m = \langle U | T_m(A^\prime) | V \rangle,
```
where ``A^\prime`` is the rescaled version of ``A`` using the `kpm_expansion.bounds`.
If ``U`` and ``V`` are matrices then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle U_n | T_m(A^\prime) | V_n \rangle,
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the n'th columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments(
    A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    μ = zeros(eltype(U), kpm_expansion.M)
    kpm_moments!(μ, A, kpm_expansion.bounds, U, V, tmp)

    return μ
end

@doc raw"""
    kpm_moments!(
        μ::AbstractVector, A::TA, kpm_expansion::KPMExpansion, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a vector, calculate and return the first ``M`` moments as
```math
\mu_m = \langle R | T_m(A^\prime) | R \rangle
```
where ``A^\prime`` is the rescaled version of ``A`` using the `kpm_expansion.bounds`.
If ``R`` is a matrix then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle R_n | T_m(A^\prime) | R_n \rangle,
```
where ``| R_n \rangle`` is the n'th column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments!(
    μ::AbstractVector, A::TA, kpm_expansion::KPMExpansion, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    @assert length(μ) == kpm_expansion.M
    kpm_moments!(μ, A, kpm_expansion.bounds, R, tmp)

    return nothing
end

@doc raw"""
    kpm_moments!(
        μ::AbstractVector, A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are vectors then calculate and return the first ``M`` moments
```math
\mu_m = \langle U | T_m(A^\prime) | V \rangle,
```
where ``A^\prime`` is the rescaled version of ``A`` using the `kpm_expansion.bounds`.
If ``U`` and ``V`` are matrices then calculate the moments as
```math
\mu_m = \frac{1}{N} \sum_{n=1}^N \langle U_n | T_m(A^\prime) | V_n \rangle,
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the n'th columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_moments!(
    μ::AbstractVector, A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    @assert length(μ) == kpm_expansion.M
    kpm_moments!(μ, A, kpm_expansion.bounds, U, V, tmp)

    return nothing
end


@doc raw"""
    kpm_dot(
        kpm_expansion::KPMExpansion, moments::AbstractVector
    )

Calculate the inner product
```math
\langle c | \mu \rangle = \sum_{m=1}^M c_m \cdot \mu_m,
```
where ``c_m`` are the KPM expansion coefficients, and ``\mu_m`` are the moments.
Refer to [`kpm_moments`](@ref) to see how to calculate the moments.
"""
function kpm_dot(
    kpm_expansion::KPMExpansion, moments::AbstractVector
)

    (; buf, M) = kpm_expansion
    coefs = @view buf[1:M]
    return dot(coefs, moments)
end

@doc raw"""
    kpm_dot(
        A::TA, kpm_expansion::KPMExpansion, R::T,
        tmp = similar(R, size(R)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``R`` is a single vector, then calculate the inner product
```math
\begin{align*}
S & = \langle R | F(A) | R \rangle \\
  & = \sum_{m=1}^M \langle R | c_m T_m(A^\prime) | R \rangle
\end{align*},
```
where ``A^\prime`` is the scaled version of ``A`` using the `kpm_expansion.bounds`.
If ``R`` is a matrix, then calculate
```math
\begin{align*}
S & = \langle R | F(A) | R \rangle \\
  & = \frac{1}{N} \sum_{n=1}^N \sum_{m=1}^M \langle R_n | c_m T_m(A^\prime) | R_n \rangle
\end{align*},
```
where ``| R_n \rangle`` is a column of ``R``.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_dot(
    A::TA, kpm_expansion::KPMExpansion, R::T,
    tmp = _zeros_like(R, size(R)..., 3)
) where {T<:AbstractVecOrMat, TA}

    (; M, bounds, buf) = kpm_expansion
    coefs = @view buf[1:M]
    S = kpm_dot(A, coefs, bounds, R, tmp)

    return S
end

@doc raw"""
    kpm_dot(
        A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
        tmp = similar(V, size(V)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

If ``U`` and ``V`` are single vectors, then calculate the inner product
```math
\begin{align*}
S & = \langle U | F(A) | V \rangle \\
  & = \sum_{m=1}^M \langle U | c_m T_m(A^\prime) | V \rangle
\end{align*},
```
where ``A^\prime`` is the scaled version of ``A`` using the `kpm_expansion.bounds`.
If ``U`` and ``V`` are matrices, then calculate
```math
\begin{align*}
S & = \langle U | F(A) | V \rangle \\
  & = \frac{1}{N} \sum_{n=1}^N \sum_{m=1}^M \langle U_n | c_m T_m(A^\prime) | V_n \rangle
\end{align*},
```
where ``| U_n \rangle`` and ``| V_n \rangle`` are the columns of each matrix.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_dot(
    A::TA, kpm_expansion::KPMExpansion, U::T, V::T,
    tmp = _zeros_like(V, size(V)..., 3)
) where {T<:AbstractVecOrMat, TA}

    (; M, bounds, buf) = kpm_expansion
    coefs = @view buf[1:M]
    S = kpm_dot(A, coefs, bounds, U, V, tmp)

    return S
end


@doc raw"""
    kpm_mul(
        A::TA, kpm_expansion::KPMExpansion, v::T,
        tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluate and return the vector ``v^\prime = F(A) \cdot v`` where ``F(A)`` is represented by the Chebyshev expansion.
For more information refer to [`kpm_mul!`](@ref).

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_mul(
    A::TA, kpm_expansion::KPMExpansion, v::T,
    tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    v′ = similar(v)
    kpm_mul!(v′, A, kpm_expansion, v, tmp)

    return v′
end

@doc raw"""
    kpm_mul!(
        v′::T, A::TA, kpm_expansion::KPMExpansion, v::T,
        tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluates ``v^\prime = F(A) \cdot v``, writing the result to ``v^\prime``, where ``F(A)`` is represented by the Chebyshev expansion.
Here `A` is either a function that can be called as `A(u,v)` to evaluate
``u = A\cdot v``, modifying `u` in-place, or is a type for which the operation `mul!(u, A, v)` is defined.
Passing a closure as `A` adds no allocations; see [The operator argument](@ref operator_argument).
Lastly, the array `tmp` is used to avoid dynamic memory allocations.
"""
function kpm_mul!(
    v′::T, A::TA, kpm_expansion::KPMExpansion, v::T,
    tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    (; M, bounds, buf) = kpm_expansion
    coefs = @view buf[1:M]
    kpm_mul!(v′, A, coefs, bounds, v, tmp)

    return nothing
end


@doc raw"""
    kpm_lmul!(
        A::TA, kpm_expansion::KPMExpansion, v::T,
        tmp = similar(v, size(v)..., 3)
    ) where {T<:AbstractVecOrMat, TA}

Evaluates ``v = F(A) \cdot v``, modifying ``v`` in-place, where ``F(A)`` is represented by the Chebyshev expansion.
Here `A` is either a function that can be called as `A(u,v)` to evaluate
``u = A\cdot v``, modifying `u` in-place, or is a type for which the operation `mul!(u, A, v)` is defined.
Passing a closure as `A` adds no allocations; see [The operator argument](@ref operator_argument).
Lastly, the array `tmp` is used to avoid dynamic memory allocations.
"""
function kpm_lmul!(
    A::TA, kpm_expansion::KPMExpansion, v::T,
    tmp = _zeros_like(v, size(v)..., 3)
) where {T<:AbstractVecOrMat, TA}

    kpm_mul!(v, A, kpm_expansion, v, tmp)

    return nothing
end


@doc raw"""
    kpm_eval(x::T, kpm_expansion::KPMExpansion{T}) where {T<:AbstractFloat}

Evaluate ``F(x)`` where ``x`` is a real number in the interval `kpm_expansion.bounds[1] < x < kpm_expansion.bounds[2]`,
and the function ``F(\bullet)`` is represented by the Chebyshev expansion `kpm_expansion`.
"""
function kpm_eval(x::T, kpm_expansion::KPMExpansion{T}) where {T<:AbstractFloat}

    (; buf, bounds, M) = kpm_expansion
    coefs = @view buf[1:M]
    F = kpm_eval(x, coefs, bounds)

    return F
end

@doc raw"""
    kpm_eval(A::AbstractMatrix{T}, kpm_expansion::KPMExpansion{T}) where {T<:AbstractFloat}

Evaluate and return the matrix ``F(A)``, where ``A`` is an operator with strictly real eigenvalues
and the function ``F(\bullet)`` is represented by the Chebyshev expansion `kpm_expansion`.
The result is always returned as a dense `Matrix`, regardless of the type of `A`.
"""
function kpm_eval(A::AbstractMatrix{T}, kpm_expansion::KPMExpansion{T}) where {T<:AbstractFloat}

    F = Matrix{T}(undef, size(A))
    kpm_eval!(F, A, kpm_expansion)

    return F
end

@doc raw"""
    kpm_eval!(
        F::AbstractMatrix, A::TA, kpm_expansion::KPMExpansion,
        tmp = similar(F, size(F)..., 3)
    ) where {TA}

Evaluate and write the matrix ``F(A)`` to `F`, where ``A`` is an operator with strictly real eigenvalues
and the function ``F(\bullet)`` is represented by the Chebyshev expansion `kpm_expansion`.
Lastly, the array `tmp` is used to avoid dynamic memory allocations.

Here `A` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)`
to evaluate ``y = A\cdot x`` in-place; see [The operator argument](@ref operator_argument).
"""
function kpm_eval!(
    F::AbstractMatrix, A::TA, kpm_expansion::KPMExpansion,
    tmp = _zeros_like(F, size(F)..., 3)
) where {TA}

    (; M, bounds, buf) = kpm_expansion
    coefs = @view buf[1:M]
    kpm_eval!(F, A, coefs, bounds, tmp)

    return nothing
end

@doc raw"""
    apply_jackson_kernel!(kpm_expansion::KPMExpansion)

Modify the Chebyshev expansion coefficients by applying the Jackson kernel to them.
"""
function apply_jackson_kernel!(kpm_expansion::KPMExpansion)

    (; M, buf) = kpm_expansion
    coefs = @view buf[1:M]
    apply_jackson_kernel!(coefs)

    return nothing
end