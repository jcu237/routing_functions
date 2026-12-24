include("analyze.jl")
import LinearAlgebra: dot
Random.seed!(42)

# An orthonormal pair determines a rotation by adjoining its cross product.
# V₂(ℝ³) ≅ SO(3) ≅ ℝP³ has mod-2 Betti numbers [1, 1, 1, 1].
@var p[1:3] q[1:3]
G = [dot(p, p) - 1, dot(q, q) - 1, dot(p, q)]
cache = RoutingCache(RoutingFunction(1, [p; q]), G; dim = 3)
analysis = analyze(cache; spacing = 0.48, threshold = 0.85)
