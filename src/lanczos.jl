
# Use Lanczos iterations to find a truncated tridiagonal representation of A S,
# up to similarity transformation. Here, A is any Hermitian matrix, while S is
# both Hermitian and positive definite. Traditional Lanczos uses the identity
# matrix, S = I. The extension to non-identity matrices S is as follows: Each
# matrix-vector product A v becomes A S v, and each vector inner product w† v
# becomes w† S v. The implementation below follows Wikipedia, and is the most
# stable of the four variants considered by Paige [1]. This implementation
# introduces additional vector storage so that each Lanczos iteration requires
# only one matrix-vector multiplication for A and S, respectively.

# Similar generalizations of Lanczos have been considered in [2] and [3].
#
# 1. C. C. Paige, IMA J. Appl. Math. 10, 373-381 (1972),
# https://doi.org/10.1093%2Fimamat%2F10.3.373.
# 2. H. A. van der Vorst, Math. Comp. 39, 559-561 (1982),
# https://doi.org/10.1090/s0025-5718-1982-0669648-0
# 3. M. Grüning, A. Marini, X. Gonze, Comput. Mater. Sci. 50, 2148-2156 (2011),
# https://doi.org/10.1016/j.commatsci.2011.02.021.

@doc raw"""
    lanczos(niters, v, A::TA, S::TS = I; rng = Random.default_rng()) where {TA, TS}

Use `niters` Lanczos iterations to find a truncated tridiagonal representation of ``A\cdot S``, up to similarity transformation.
The starting vector `v` is not modified. If `v` is zero, a random starting vector generated with `rng` is used instead.
Here, ``A`` is any Hermitian matrix, while ``S`` is both Hermitian and positive definite.
Each of `A` and `S` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)` to evaluate ``y = A\cdot x`` in-place;
see [The operator argument](@ref operator_argument).
Traditional Lanczos uses the identity matrix, ``S = I``.
The extension to non-identity matrices ``S`` is as follows:
Each matrix-vector product ``A\cdot v`` becomes ``(A S) \cdot v``, and each vector inner product ``w^\dagger \cdot v`` becomes ``w^\dagger \cdot S \cdot v``.
The implementation below follows Wikipedia, and is the most stable of the four variants considered by Paige [1].
This implementation introduces additional vector storage so that each Lanczos iteration requires only one matrix-vector multiplication for ``A`` and ``S``, respectively.

This function returns a [`SymTridiagonal`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.SymTridiagonal) matrix.
Note that the [`eigmin`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.eigmin)
and [`eigmax`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.eigmax) routines have
[specialized implementations](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#Elementary-operations) for a
[`SymTridiagonal`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.SymTridiagonal) matrix type.

Similar generalizations of Lanczos have been considered in [2] and [3].

1. C. C. Paige, IMA J. Appl. Math. 10, 373-381 (1972), [https://doi.org/10.1093/imamat/10.3.373](https://doi.org/10.1093/imamat/10.3.373).
2. H. A. van der Vorst, Math. Comp. 39, 559-561 (1982), [https://doi.org/10.1090/s0025-5718-1982-0669648-0](https://doi.org/10.1090/s0025-5718-1982-0669648-0).
3. M. Grüning, A. Marini, X. Gonze, Comput. Mater. Sci. 50, 2148-2156 (2011), [https://doi.org/10.1016/j.commatsci.2011.02.021](https://doi.org/10.1016/j.commatsci.2011.02.021).
"""
function lanczos(niters, v, A::TA, S::TS = I; rng = Random.default_rng()) where {TA, TS}

    αs = zeros(real(eltype(v)), niters, size(v)[2:end]...)
    βs = zeros(real(eltype(v)), niters-1, size(v)[2:end]...)

    symtridiag = lanczos!(αs, βs, copy(v), A, S; rng = rng)

    return symtridiag
end

@doc raw"""
    lanczos!(
        αs::AbstractVector, βs::AbstractVector, v::AbstractVector,
        A::TA, S::TS = I;
        tmp::AbstractMatrix = similar(v, length(v), 5),
        rng = Random.default_rng()
    ) where {TA, TS}

    lanczos!(
        αs::AbstractMatrix, βs::AbstractMatrix, v::AbstractMatrix,
        A::TA, S::TS = I;
        tmp::AbstractArray = similar(v, size(v)..., 5),
        rng = Random.default_rng()
    ) where {TA, TS}

Use Lanczos iterations to find a truncated tridiagonal representation of ``A\cdot S``, up to similarity transformation.
Here, ``A`` is any Hermitian matrix, while ``S`` is both Hermitian and positive definite.
Each of `A` and `S` may be a matrix, a type for which `mul!(y, A, x)` is defined, or a function called as `A(y, x)` to evaluate ``y = A\cdot x`` in-place;
see [The operator argument](@ref operator_argument).
Traditional Lanczos uses the identity matrix, ``S = I``.
The extension to non-identity matrices ``S`` is as follows:
Each matrix-vector product ``A\cdot v`` becomes ``(A S) \cdot v``, and each vector inner product ``w^\dagger \cdot v`` becomes ``w^\dagger \cdot S \cdot v``.
The implementation below follows Wikipedia, and is the most stable of the four variants considered by Paige [1].
This implementation introduces additional vector storage so that each Lanczos iteration requires only one matrix-vector multiplication for ``A`` and ``S``, respectively.

The number of Lanczos iterations performed equals `niters = length(αs)`, and `niters - 1 == length(βs)`.

Note that `v` is used as the starting vector and is overwritten. If `v` is zero on input, it is first filled with
random values using `rng`. If `v` is a matrix, this applies separately to each column that is zero. On output `v` contains the final Lanczos vector, not the (normalized) starting vector.
Use [`lanczos`](@ref) to leave `v` unmodified.
This function returns a [`SymTridiagonal`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.SymTridiagonal) matrix
based on the contents of the vectors `αs` and `βs`. Note that the [`eigmin`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.eigmin)
and [`eigmax`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.eigmax) routines have
[specialized implementations](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#Elementary-operations) for a
[`SymTridiagonal`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.SymTridiagonal) matrix type.

Note that if `αs`, `βs` and `v` are all matrices, then each column of `v` is treated as a separate vector, and a
vector of [`SymTridiagonal`](https://docs.julialang.org/en/v1/stdlib/LinearAlgebra/#LinearAlgebra.SymTridiagonal)
matrices of length `size(v,2)` will be returned.

Similar generalizations of Lanczos have been considered in [2] and [3].

1. C. C. Paige, IMA J. Appl. Math. 10, 373-381 (1972), [https://doi.org/10.1093/imamat/10.3.373](https://doi.org/10.1093/imamat/10.3.373).
2. H. A. van der Vorst, Math. Comp. 39, 559-561 (1982), [https://doi.org/10.1090/s0025-5718-1982-0669648-0](https://doi.org/10.1090/s0025-5718-1982-0669648-0).
3. M. Grüning, A. Marini, X. Gonze, Comput. Mater. Sci. 50, 2148-2156 (2011), [https://doi.org/10.1016/j.commatsci.2011.02.021](https://doi.org/10.1016/j.commatsci.2011.02.021).
"""
function lanczos!(
    αs::AbstractVector, βs::AbstractVector, v::AbstractVector,
    A::TA, S::TS = I;
    tmp::AbstractMatrix = _zeros_like(v, length(v), 5),
    rng = Random.default_rng()
) where {TA, TS}

    (vp, Sv, Svp, w, Sw) = eachcol(tmp)

    niters = length(αs)
    @assert niters - 1 == length(βs)
    
    if iszero(norm(v))
        randn!(rng, v)
    end

    _matrix_multiply!(Sv, S, v)
    c = sqrt(dot(v, Sv))
    @. v /= c
    @. Sv /= c

    _matrix_multiply!(w, A, Sv)
    α = dot(w, Sv)
    @. w = w - α * v
    _matrix_multiply!(Sw, S, w)
    αs[1] = real(α)

    for n in 2:niters
        # clamp at zero so rounding can never give the sqrt a negative argument
        β = sqrt(max(real(dot(Sw, w)), 0))
        iszero(β) && break
        @. vp = w / β
        @. Svp = Sw / β
        _matrix_multiply!(w, A, Svp)
        α = dot(w, Svp)
        @. w = w - α * vp - β * v
        _matrix_multiply!(Sw, S, w)
        @. v = vp
        αs[n] = real(α)
        βs[n-1] = real(β)
    end

    return SymTridiagonal(αs, βs)
end

function lanczos!(
    αs::AbstractMatrix, βs::AbstractMatrix, v::AbstractMatrix,
    A::TA, S::TS = I;
    tmp::AbstractArray = _zeros_like(v, size(v)..., 5),
    rng = Random.default_rng()
) where {TA, TS}

    (vp, Sv, Svp, w, Sw) = eachslice(tmp, dims = 3)

    niters = size(αs,1)
    @assert niters - 1 == size(βs,1)
    @assert size(αs,2) == size(βs,2) == size(v,2)
    
    for vn in eachcol(v)
        if all(iszero, vn)
            randn!(rng, vn)
        end
    end

    _matrix_multiply!(Sv, S, v)
    for (vn, Svn) in zip(eachcol(v), eachcol(Sv))
        c = sqrt(_rdot(vn, Svn))
        vn  ./= c
        Svn ./= c
    end

    _matrix_multiply!(w, A, Sv)
    α1 = @view αs[1,:]
    _vdot!(α1, w, Sv)
    @. w = w - α1' * v
    _matrix_multiply!(Sw, S, w)

    for n in 2:niters
        βnm1 = @view βs[n-1,:]
        _vdot!(βnm1, Sw, w)
        # clamp at zero so rounding can never give the sqrt a negative argument
        @. βnm1 = sqrt(max(βnm1, 0))
        any(iszero, βnm1) && break
        @. vp = w / βnm1'
        @. Svp = Sw / βnm1'
        _matrix_multiply!(w, A, Svp)
        αn = @view αs[n,:]
        _vdot!(αn, w, Svp)
        @. w = w - αn' * vp - βnm1' * v
        _matrix_multiply!(Sw, S, w)
        @. v = vp
    end

    return [SymTridiagonal(view(αs,:,n), view(βs,:,n)) for n in axes(v,2)]
end

_vdot!(uv, u, v) = map!(_rdot, uv, eachcol(u), eachcol(v))
_rdot(u,v) = real(dot(u,v))