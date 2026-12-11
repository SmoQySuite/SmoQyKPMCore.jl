# API

Note that for many methods there are two versions, one that relies on taking
an instance of the [`KPMExpansion`](@ref) type as an argument, and a lower
level one that does not.

## [The operator argument](@id operator_argument)

Every function that takes an operator `A` (and, for [`lanczos`](@ref) and [`lanczos!`](@ref), the operator `S`)
accepts it in any of the following forms:

- an `AbstractMatrix`, dense or sparse;
- any other type for which the three-argument `mul!(y, A, x)` is defined, evaluating ``y = A \cdot x`` in-place;
- a function, including a closure, that can be called as `A(y, x)` to evaluate ``y = A \cdot x`` in-place.

Each function is compiled separately for every operator type it is called with, closures included,
so passing the operator as a closure adds no dynamic memory allocations.
With a preallocated `tmp` array, a function such as [`kpm_mul!`](@ref) then allocates nothing beyond what the operator itself allocates.

The package cannot remove allocations made inside the operator.
In particular, a function that reads a non-constant global variable allocates every time it is called.
Capture the variable in a closure instead, or declare it `const`:

```julia
using LinearAlgebra

H_op = let H = H
    (y, x) -> mul!(y, H, x)
end
kpm_mul!(v′, H_op, kpm_expansion, v, tmp)
```

## Functions

- [`KPMExpansion`](@ref)
- [`kpm_update!`](@ref)
- [`kpm_update_bounds!`](@ref)
- [`kpm_update_order!`](@ref)
- [`kpm_coefs`](@ref)
- [`kpm_coefs!`](@ref)
- [`kpm_moments`](@ref)
- [`kpm_moments!`](@ref)
- [`kpm_density`](@ref)
- [`kpm_density!`](@ref)
- [`kpm_dot`](@ref)
- [`kpm_mul`](@ref)
- [`kpm_mul!`](@ref)
- [`kpm_lmul!`](@ref)
- [`kpm_eval`](@ref)
- [`kpm_eval!`](@ref)
- [`apply_jackson_kernel`](@ref)
- [`apply_jackson_kernel!`](@ref)
- [`lanczos`](@ref)
- [`lanczos!`](@ref)

```@docs
KPMExpansion
KPMExpansion(::Function, ::Any, ::Int, ::Int)
kpm_update!
kpm_update_bounds!
kpm_update_order!
kpm_coefs
kpm_coefs!
kpm_moments
kpm_moments!
kpm_density
kpm_density!
kpm_dot
kpm_mul
kpm_mul!
kpm_lmul!
kpm_eval
kpm_eval!
apply_jackson_kernel
apply_jackson_kernel!
lanczos
lanczos!
```