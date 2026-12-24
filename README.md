# ConnectedComponents.jl

**ConnectedComponents.jl** computes the connected components of a real algebraic
variety with a hypersurface removed,

```
V(G) ∖ V(f)  =  { x ∈ ℝⁿ : g₁(x) = … = g_k(x) = 0,  f(x) ≠ 0 },
```

together with the Euler characteristic of each component, using *routing functions*.
You can also sample a component and estimate its Betti numbers with
[Vietoris–Rips persistence](#persistent-homology).

It implements the algorithm of
> **Smooth Connectivity in Real Algebraic Varieties**
> *Joseph Cummings, Jonathan Hauenstein, Hoon Hong, and Clifford Smyth*
> *Numerical Algorithms, 100(1), 63–84, 2025*

See also `HypersurfaceRegions.jl` and `ProjectedHypersurfaces.jl`, which use routing
functions for the complement of a hypersurface; many ideas from those packages are used
here. Claude was used to optimize the performance of this package.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/jcu237/routing_functions.git")
```

To run the examples and tests from a checkout, run these commands from the
repository root. The project includes Ripserer. If you installed the package
in another environment, add Ripserer there with `Pkg.add("Ripserer")` to
call `ripserer` directly.

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. test/runtests.jl
```

The package re-exports [HomotopyContinuation.jl](https://www.juliahomotopycontinuation.org),
so `@var`, `differentiate`, `System`, … are available after `using ConnectedComponents`.
The first call in a session compiles a lot of code and takes a minute or so; later calls
are fast.

## Quick start

Two concentric circles:

```julia
using ConnectedComponents

@var x y
G = [(x^2 + y^2 - 1) * (x^2 + y^2 - 9)]     # the variety V(G)
r = RoutingFunction(1, [x, y])              # f = 1: remove nothing
C = connected_components(r, G)
```

```
2-element Vector{Component}:
 Component: 2 routing points of index 0, 1, χ = 0
 Component: 2 routing points of index 0, 1, χ = 0
```

Two components, each a circle (Euler characteristic 0).

## What goes in

**The variety.** `G` is a vector of polynomials (or a single polynomial, or a
HomotopyContinuation `System`). It must cut out `V(G)` with reduced equations (no repeated
factors); there may be more equations than the codimension (`RoutingCache(r, G; dim = ...)`
fixes the dimension, otherwise it is estimated). The codimension must be
positive. Empty systems, all-zero equations and `dim = length(vars)` are
unsupported. Zero-dimensional varieties are allowed.

**The removed hypersurface.** `RoutingFunction(f, vars)` builds the routing function
`r = f / gᵈ` with `g = ‖x − c‖² + 1`. The zero set of `f` is removed:

| you want | `f` |
|---|---|
| the components of `V(G)` itself | `1` |
| to cut along hypersurfaces `h₁ = 0, h₂ = 0, …` | `h₁ * h₂ * ⋯` |
| to separate by the signs of the coordinates | `x₁ * x₂ * ⋯ * xₙ` |
| to remove the singular points of `V(G)` (required, see below) | multiply by a polynomial that vanishes on `V(G)` only at those points |

Always pass `vars`, the ambient variables in the order your points are written in:
`f` may not involve all of them (a constant `f` involves none).

**Singular points must be removed.** The method needs `V(G)` to be smooth outside
`V(f)`. If `V(G)` has singular points, put them into `V(f)`. Finding the polynomial is
up to you: on `V(G)` it should vanish at the singular points and nowhere else.

```julia
@var x y z
g = x^2 + y^2 - z^2 + z^3                       # a cone point at the origin
r = RoutingFunction(z, [x, y, z])               # on V(g), z = 0 only at the origin
connected_components(r, [g])                    # the bell (χ = 1) and the funnel (χ = 0)
```

`jacobian_rank_locus(G, vars)` is a fallback (`‖∇g‖²` for a single equation). It always
contains the singular points, but it is large, and it can contain more: it vanishes
wherever the jacobian of `G` drops rank, which depends on how `G` is written. For example
it vanishes on all of `(x^2 + y^2 - 1)^2 = 0`, a smooth circle. See its docstring for the
exact criterion.

**The Jacobian of `G` must have rank equal to the codimension on `V(G) ∖ V(f)`.** Where the rank drops on a whole piece of `V(G)`
that you want to keep, no choice of `f` helps: rewrite `G` with no repeated factors. The flows warn when they start at a point of `V(G)`
where the rank drops and `f` does not vanish.

**The centre `c`.** `RoutingFunction(f, vars, c)` fixes the centre of `g`; otherwise it is
random. It must be generic: a centre of symmetry of `V(G)` (the centre of a circle, say)
makes `r` degenerate and the answer meaningless. The package warns when it detects this.

## What comes out

A vector of `Component`s, one per connected component found:

```julia
for comp in C
    comp.points                 # routing points on this component (vectors in ℝⁿ)
    comp.indices                # the Morse index of each one
    comp.euler_characteristic   # ∑ (-1)^index
end
euler_characteristic(C)         # of all of V(G) ∖ V(f)
```

The **routing points** are the critical points of `r` on `V(G) ∖ V(f)`. Every component
contains at least one, a local maximum of `|r|` (index 0). The **index** of a routing
point is the number of directions in which `|r|` increases.

## Persistent homology

Here is a unit circle with a fixed routing centre. Its expected Betti numbers
over the field with two elements are `[1, 1]` for one component and one loop.

```julia
using ConnectedComponents
using Ripserer: ripserer

@var x y
r = RoutingFunction(1, [x, y], [0.5, 0.0])
cache = RoutingCache(r, [x^2 + y^2 - 1])
C = only(connected_components(cache))
sample = sample_component(cache, C; spacing = 0.15, random_directions = 0)
@show sample.status length(sample)

D = ripserer(sample.points; dim_max = 1, modulus = 2, threshold = 0.6, sparse = true)
result = find_epsilon(D, C; dim = 1, details = true)
if isnothing(result)
    @warn "No compatible scale found"
else
    @show result.interval result.epsilon result.ambiguous
    @show betti_numbers(D, result.epsilon)
end
```

Three different scales enter the computation.

- `level` defaults to 0.5. It sets the lower bound on |r| as a fraction of
  the smallest absolute routing value on the component. This cuts off
  noncompact ends. The sampler traces the cut boundary by default.
- `spacing` sets the tangent step length. A smaller value generally gives
  more points. Check `sample.status` for `:stalled` or `:max_points`.
  For nearby components, use `sample_component(cache, Cs, i; membership_check = :strict)`
  with the full component list `Cs` to check each new candidate by flow.
- Ripserer’s `threshold` caps the edge length in the filtration.
  `betti_numbers(D, ε)` counts active bars at one edge length. Use
  unfiltered diagrams in order from H₀ for `find_epsilon`.

`find_epsilon` looks for intervals with unchanged active bars compatible
with connectivity, the Euler characteristic and the Morse inequalities.
Use the intrinsic dimension of the component. Over mod-2 coefficients,
if the original component is a manifold without boundary and you know
its compactness, pass `compact = true` or `false` to infer the top Betti
number. In that case Ripserer may stop one dimension early. The inferred
entry appears in `result.betti`. The function `betti_numbers` only reports
dimensions actually computed.

**These estimates are heuristic.** A completed sample can miss features.
Inspect `result.candidates` if `result.ambiguous` is true. Repeat at finer
spacing or different levels and use `comparisons = (D_fine,)` to retain
only Betti vectors that also occur in another run. Missing routing points
can affect both the sampled set and the Morse checks.

See the [Stiefel manifold](examples/persistence/stiefel.jl),
[3-RPR torus](examples/persistence/3RPR.jl) and
[projective Clebsch cubic](examples/persistence/clebsch.jl) examples.
Run each script separately, e.g. `julia --project=. examples/persistence/stiefel.jl`.
Higher-dimensional filtrations can require substantial time and memory.

## Step by step

`connected_components(r, G)` runs four stages. To run them yourself, build a
`RoutingCache` once and pass it to each (the `(r, G)` forms build a new cache on
every call, which repeats all the symbolic work):

```julia
cache = RoutingCache(r, G)
pts   = routing_points(cache)                 # 1. critical points of r on V(G) ∖ V(f)
idxs  = routing_point_indices(cache, pts)     # 2. their Morse indices
A, pts = find_connectivity_matrix(cache, pts) # 3. join them by gradient flow
C     = connected_components(cache, pts, A)   # 4. group into components
```

## Options

The most useful keywords (all accepted by `connected_components`; the full table is in
[PIPELINE.md §6](PIPELINE.md#6-keywords)):

| keyword | default | when to change it |
|---|---|---|
| `box` | `3.0` | `V(G)` lies far from the origin: starting points are drawn from `[-box, box]ⁿ` |
| `nstarts` | `100` | more starting points find more small components |
| `starts` | — | your own starting points, e.g. points near `V(f)` to find small components |
| `monodromy_options` | `(;)` | `(timeout = 60,)` caps the slowest stage (see below) |
| `monodromy_family` | `:centre` | `:affine` if `V(G)` is reducible and the flows may miss one of its components |
| `start_step_size`, `tol` | `0.1`, `1e-2` | scale of the paths between routing points; raise both for large varieties |
| `locus_tol` | `1e-6` | points closer than this (relative to their size) to `V(f)` count as on it |
| `verbose` | `false` | progress messages |

## Reliability and speed

- **The result is only as complete as the search for routing points.** Routing points
  are found by gradient flows from random starting points, then by monodromy on a
  polynomial system (HomotopyContinuation's `monodromy_solve`), which stops heuristically.
  A component is reported only if a routing point on it was found, and its Euler
  characteristic is right only if all of them were. Small components are the easiest to
  miss; raise `nstarts` or supply `starts`.
- **Monodromy can be slow** on large systems (many variables, or high-degree `f`). Cap it
  with `monodromy_options = (timeout = 120,)`, or skip it: `flow_to_routing_points(cache)`
  returns the routing points the flows alone find, and
  `connected_components(cache, pts)` takes them from there.
- **Reducible varieties.** By default monodromy moves the centre of the routing
  function, which only reaches the irreducible components of `V(G)` that already carry
  a routing point (or a constructed start). If the flows may miss a whole component of
  `V(G)`, use `monodromy_family = :affine`: slower, but it reaches every component.
- **Checks:** every component must contain an index-0 routing point (the package warns
  otherwise); a connected curve has χ = 0 or 1.

## Examples

| file | what it shows | time |
|---|---|---|
| [examples/01_curves.jl](examples/01_curves.jl) | circles, an elliptic curve, the twisted cubic; the step-by-step API | seconds |
| [examples/02_singular_surfaces.jl](examples/02_singular_surfaces.jl) | removing singular points with `jacobian_rank_locus` | a minute |
| [examples/kuramoto.jl](examples/kuramoto.jl) | a torus in ℝ⁶; what monodromy adds to the flows | a minute |
| [examples/3RPR.jl](examples/3RPR.jl) | a parallel manipulator; a variety thousands of units across (`box`, long paths) | a few minutes |
| [examples/clebsch_cubic.jl](examples/clebsch_cubic.jl) | the Clebsch cubic minus its 27 lines (141 regions); custom `starts` | two minutes |
| [examples/27lines.jl](examples/27lines.jl) | the same surface in another chart, two choices of `f` | five minutes |
| [examples/positive_landau.jl](examples/positive_landau.jl) | which components of a Landau variety have a positive point; `stop_when` | minutes |

## Troubleshooting

| message | meaning |
|---|---|
| `only m of n starts landed on V(G)` | `V(G)` is far from the origin (raise `box`), or `G` is not reduced / has too many equations, or `V(G)` has no real points |
| `no routing points were found` | as above, or `V(G) ∖ V(f)` is empty |
| `component(s) contain no index 0 routing point` | a path between routing points failed; try a smaller `start_step_size` or `tol` |
| `degenerate critical points` | `r` is not Morse: use a random centre `c` |
| `monodromy stopped at its timeout` | some routing points may be missing |
| `ArgumentError: G involves variables that r does not` | build `r` over all the variables: `RoutingFunction(f, vars)` |

**Name clashes.** If you also load a package that exports `connected_components` (e.g.
Graphs.jl) or `solve` (e.g. OrdinaryDiffEq.jl), qualify the call:
`ConnectedComponents.connected_components(...)`, `HomotopyContinuation.solve(...)`.

Comments and suggestions are welcome!
