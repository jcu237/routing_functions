include("analyze.jl")
import LinearAlgebra: dot, cross, diag
Random.seed!(42)

@var p[1:3] q[1:3]

vars = [p; q]

# Stiefel manifold V₂(R³)
G_stiefel = [
    dot(p, p) - 1,
    dot(q, q) - 1,
    dot(p, q)
]

# Complete to a rotation matrix
R = hcat(p, q, cross(p, q))

# Recover the quadratic Veronese coordinates
M = [
    1+R[1,1]+R[2,2]+R[3,3]  R[3,2]-R[2,3]           R[1,3]-R[3,1]           R[2,1]-R[1,2];
    R[3,2]-R[2,3]            1+R[1,1]-R[2,2]-R[3,3] R[1,2]+R[2,1]           R[1,3]+R[3,1];
    R[1,3]-R[3,1]            R[1,2]+R[2,1]           1-R[1,1]+R[2,2]-R[3,3] R[2,3]+R[3,2];
    R[2,1]-R[1,2]            R[1,3]+R[3,1]           R[2,3]+R[3,2]           1-R[1,1]-R[2,2]+R[3,3]
] ./ 4

# Projective Clebsch cubic
# For M = u*uᵀ the four equations equal u times the cubic in u.
e = ones(Int, 4)
G_clebsch = M * diag(M) - sum(M) * (M * e)

# Defining equations in R⁶
G = vcat(G_stiefel, G_clebsch)

cache = RoutingCache(RoutingFunction(1, vars), G; dim = 2)
analysis = analyze(cache; spacing = 0.2, threshold = 0.85)
