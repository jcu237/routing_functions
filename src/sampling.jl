"""A sample of one closed superlevel set. boundary[i] marks a level-set point."""
struct ComponentSample <: AbstractVector{Vector{Float64}}
    component::Component
    points::Vector{Vector{Float64}}
    dimension::Int
    threshold::Float64
    spacing::Float64
    boundary::BitVector
    status::Symbol
    membership_failures::Int
end

Base.size(P::ComponentSample) = size(P.points)
Base.IndexStyle(::Type{ComponentSample}) = IndexLinear()
Base.getindex(P::ComponentSample, i::Int) = P.points[i]
function Base.show(io::IO, P::ComponentSample)
    print(io, "ComponentSample(", length(P), " points, ", count(P.boundary),
          " boundary, dim = ", P.dimension, ", threshold = ", P.threshold,
          ", spacing = ", P.spacing, ", status = ", P.status, ")")
end
Base.show(io::IO, ::MIME"text/plain", P::ComponentSample) = show(io, P)

"""
    superlevel_threshold(cache, C; level=0.5)

Return level * min |r(p)| over the routing points of C. The retraction
argument assumes this list contains all the critical points of C.
"""
function superlevel_threshold(cache::RoutingCache, C::Component; level::Real=0.5)
    0 < level < 1 || throw(ArgumentError("level must lie in (0,1)"))
    isempty(C.points) && throw(ArgumentError("no routing points"))
    all(p -> length(p) == cache.n, C.points) || throw(DimensionMismatch("wrong routing point dimension"))
    values = [evaluate_r(cache.r, p) for p in C.points]
    all(v -> isfinite(v) && v != 0 && signbit(v) == signbit(first(values)), values) ||
        throw(ArgumentError("expected finite, nonzero routing values of one sign"))
    a = Float64(level * minimum(abs, values))
    0 < a < minimum(abs, values) || throw(ArgumentError("threshold outside floating-point range"))
    return a
end

# Use the full defining system, including redundant equations. Full V is
# needed for a wide Jacobian. Copy the basis before reusing cache buffers.
function _sample_basis(cache, x)
    c, n = cache.c, cache.n
    J = jacobian_G!(cache, x)
    all(isfinite, J) || return nothing
    F = LA.svd(J; full=size(J, 1) < n)
    count(>(1e-8 * first(F.S)), F.S) == c || return nothing
    return F.V[:, c+1:end]
end

function _sample_project(cache, y, tol, radius)
    all(isfinite, y) || return nothing
    z, residual = project_to_variety_residual!(copy(y), cache; tol=tol)
    residual <= tol && LA.norm(z - y) <= radius || return nothing
    return z
end

# Newton on X for sign(r) * r = a. The tangent correction solves the
# linearized scalar equation with minimum norm. Retract after each step.
function _sample_level(cache, z, side, a, h, tol)
    start = z
    for _ in 1:12
        err = side * evaluate_r(cache.r, z) - a
        isfinite(err) || return nothing
        abs(err) <= 1e-9 * a && return z
        B = _sample_basis(cache, z)
        isnothing(B) && return nothing
        g = B * (B' * evaluate_grad_r(cache.r, z))
        gg = sum(abs2, g)
        isfinite(gg) && gg > 0 || return nothing
        z = _sample_project(cache, z - (side * err / gg) * g, tol, h/4)
        (isnothing(z) || LA.norm(z - start) > h) && return nothing
    end
    return nothing
end

# Hash at most three coordinates to keep the neighborhood search bounded
# in high ambient dimension. Always check distances in all coordinates.
function _sample_grid(points, n, radius)
    buckets = Dict{NTuple{3,Int},Vector{Int}}()
    key(x) = ntuple(i -> i <= n ? floor(Int, x[i]/radius) : 0, 3)
    function insert_point(i)
        push!(get!(Vector{Int}, buckets, key(points[i])), i)
    end
    function nearby(x)
        u, v, w = key(x)
        for i in u-1:u+1, j in v-1:v+1, k in w-1:w+1
            ids = get(buckets, (i,j,k), nothing)
            isnothing(ids) && continue
            for idx in ids
                y = points[idx]
                sum(l -> abs2(x[l]-y[l]), 1:n) < radius^2 && return true
            end
        end
        return false
    end
    return insert_point, nearby
end

"""
    sample_component(cache, C; spacing=0.05, level=0.5, max_points=20_000, ...)
    sample_component(cache, components, i; membership_check=:periodic, ...)

Grow a point cloud from the routing points of C on |r| ≥ superlevel_threshold(cache,C).
Use tangent predictors of length spacing, projection to V(G), and a minimum
separation of spacing/2 for interior points and between boundary points. Original routing points are retained.
Provide additional same-component seeds with paths=[path1, ...], where each
path is a vector of points. Set boundary=false to skip level-set tracing.
Boundary points satisfy the threshold up to relative tolerance 1e-9.

Pass rng=Random.Xoshiro(42) for repeatability. Each tangent basis contributes
both signs of every column and random_directions additional random directions.
With the indexed overload, :strict checks every new point by component_index,
:periodic checks every check_every candidates starting at the first, and :none
uses local tests alone. Failed or unresolved checks reject the candidate.

:completed means the queue exhausted, :max_points means the budget was reached,
and :stalled means no growth in positive dimension. Coverage and component
membership are heuristic. Reduce spacing and compare independent runs.
"""
function sample_component(cache::RoutingCache, C::Component; kwargs...)
    return _sample_component(cache, C, nothing, nothing; kwargs...)
end

function sample_component(cache::RoutingCache, components::AbstractVector{Component},
                          i::Integer; membership_check=:periodic, kwargs...)
    return _sample_component(cache, components[i], components, i; membership_check, kwargs...)
end

function _sample_component(cache, C, components, index;
        spacing::Real=0.05, level::Real=0.5, max_points::Integer=20_000,
        projection_tol::Real=1e-10, boundary::Bool=true, paths=(),
        rng::Random.AbstractRNG=Random.default_rng(),
        random_directions::Integer=4*(cache.n-cache.c),
        membership_check::Symbol=:none, check_every::Integer=100)
    h, tol = Float64(spacing), Float64(projection_tol)
    isfinite(h) && h > 0 || throw(ArgumentError("spacing must be finite and positive"))
    isfinite(tol) && tol > 0 || throw(ArgumentError("projection_tol must be finite and positive"))
    max_points >= length(C.points) || throw(ArgumentError("budget must fit all routing points"))
    random_directions >= 0 && check_every > 0 || throw(ArgumentError("invalid direction count or check interval"))
    membership_check in (:none, :periodic, :strict) || throw(ArgumentError("unknown membership_check"))
    isnothing(components) && membership_check != :none &&
        throw(ArgumentError("use sample_component(cache, components, i) for membership checks"))

    a = superlevel_threshold(cache, C; level)
    side = sign(evaluate_r(cache.r, first(C.points)))
    d = cache.n - cache.c
    points = Vector{Float64}[]
    flags = BitVector()
    insert_point, nearby = _sample_grid(points, cache.n, h/2)
    # An interior point near the boundary must not suppress an endpoint.
    insert_level, nearby_level = _sample_grid(points, cache.n, h/2)
    candidates = failures = 0
    result(status) = ComponentSample(C, points, d, a, h, flags, status, failures)
    function accept(z, on_level; seed=false)
        !seed && (on_level ? nearby_level(z) : nearby(z)) && return false
        value = side * evaluate_r(cache.r, z)
        isfinite(value) && (on_level ? abs(value-a) <= 1e-9*a : value >= a) || return false
        isnothing(_sample_basis(cache, z)) && return false
        if !seed
            candidates += 1
            if membership_check == :strict ||
               (membership_check == :periodic && (candidates-1) % check_every == 0)
                if component_index(cache, components, z; variety_tol=max(tol, 1e-8)) != index
                    failures += 1
                    return false
                end
            end
        end
        push!(points, z)
        push!(flags, on_level)
        insert_point(length(points))
        on_level && insert_level(length(points))
        return true
    end
    for p in C.points
        z = _sample_project(cache, p, tol, h/4)
        (isnothing(z) || !accept(z, false; seed=true)) &&
            throw(ArgumentError("could not validate a routing point at the requested tolerance"))
    end
    d == 0 && return result(:completed)
    for path in paths, p in path
        length(points) >= max_points && return result(:max_points)
        length(p) == cache.n || throw(DimensionMismatch("wrong path dimension"))
        z = _sample_project(cache, collect(Float64, p), tol, h/4)
        isnothing(z) || accept(z, false)
    end

    # The growing vector doubles as the FIFO queue. Trace the boundary
    # first at level points, then explore the interior from the same point.
    head = 1
    while head <= length(points)
        length(points) >= max_points && return result(:max_points)
        x = points[head]
        B = _sample_basis(cache, x)
        for trace in (true, false)
            trace && !flags[head] && continue
            T = B
            if trace
                d == 1 && continue
                g = B' * evaluate_grad_r(cache.r, x)
                all(isfinite, g) && !iszero(g) || continue
                T = B * LA.nullspace(transpose(g))
            end
            m = size(T, 2)
            for j in 1:(2m + random_directions)
                v = j <= m ? T[:,j] : j <= 2m ? -T[:,j-m] :
                    T * LA.normalize(randn(rng, m))
                y = x + h*v
                z = _sample_project(cache, y, tol, h/4)
                isnothing(z) && continue
                # A midpoint check helps reject steps across a deleted region.
                mid = _sample_project(cache, (x+z)/2, tol, h/4)
                isnothing(mid) && continue
                value = side * evaluate_r(cache.r, z)
                halfway = side * evaluate_r(cache.r, mid)
                isfinite(value) && isfinite(halfway) || continue
                on_level = trace || value < a || halfway < a
                if on_level
                    boundary || continue
                    z = _sample_level(cache, halfway < a && !trace ? mid : z, side, a, h, tol)
                    isnothing(z) && continue
                    LA.norm(z-x) <= 1.25h || continue
                    trace && LA.norm(z-y) > h/4 && continue
                end
                accept(z, on_level)
                length(points) >= max_points && return result(:max_points)
            end
        end
        head += 1
    end
    return result(length(points) == length(C.points) ? :stalled : :completed)
end
