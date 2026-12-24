include("analyze.jl")
Random.seed!(42)

# The first two squared leg lengths vary. The third leg has unit length.
# The rotation and the direction of that leg parametrize a torus.
@var ϕ[1:2] p[1:2] c[1:2]
R = [ϕ[1] -ϕ[2]; ϕ[2] ϕ[1]]
G = [
    sum(ϕ .^ 2) - 1,
    sum(p .^ 2) - c[1],
    sum((p + R * [1.4, 0.0] - [1.6, 0.0]) .^ 2) - c[2],
    sum((p + R * [0.7, 1.0] - [0.9, 0.6]) .^ 2) - 1,
]

cache = RoutingCache(RoutingFunction(1, [p; ϕ; c]), G; dim = 2)
# Compute H₀ and H₁ and infer β₂ = 1 from compactness.
analysis = analyze(cache; spacing = 0.2, threshold = 0.5, dim_max = 1)
