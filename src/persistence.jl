function _diagram_field(D)
    isempty(D) && throw(ArgumentError("expected at least the H₀ diagram"))
    field = first(D).field
    for (i, diagram) in enumerate(D)
        diagram.dim == i - 1 || throw(ArgumentError("expected consecutive diagrams starting with H₀"))
        diagram.field == field || throw(ArgumentError("diagrams must use the same field"))
    end
    return field
end

"""
    betti_numbers(D, ε)

Count bars alive at scale `ε` in each diagram, starting with H₀. Intervals
include birth and exclude death. Counts describe the filtered complex at
this scale and depend on the coefficient field used to compute `D`.
"""
function betti_numbers(D, ε::Real)
    isfinite(ε) && ε >= 0 || throw(ArgumentError("ε must be finite and nonnegative"))
    _diagram_field(D)
    ε <= minimum(Ripserer.threshold, D) || throw(ArgumentError("ε exceeds the filtration threshold"))
    return [
        count(I -> Ripserer.birth(I) <= ε < Ripserer.death(I), diagram)
        for diagram in D
    ]
end

# Sweep all positive-length bars, keeping separate events even when an
# ending class is replaced by a new class in the same dimension.
function _routing_windows(D, m, chi, top, limit, min_ratio)
    n = length(m)
    length(D) >= n - (top !== nothing) ||
        throw(ArgumentError("compute through H_$(n-1), or supply compact and compute through H_$(n-2)"))
    cap = min(Float64(limit), minimum(Ripserer.threshold, D))
    isfinite(cap) && cap > 0 || throw(ArgumentError("supply a positive finite threshold"))
    events = Dict{Float64,Vector{Int}}()
    events[0.0] = zeros(Int, length(D))
    events[cap] = zeros(Int, length(D))
    for (i, diagram) in enumerate(D), bar in diagram
        b = Float64(Ripserer.birth(bar))
        e = min(Float64(Ripserer.death(bar)), cap)
        0 <= b < e || continue
        for (t, change) in ((b, 1), (e, -1))
            delta = get!(events, t) do
                zeros(Int, length(D))
            end
            delta[i] += change
        end
    end
    times = sort!(collect(keys(events)))
    counts = zeros(Int, length(D))
    windows = NamedTuple[]
    for j in 1:length(times)-1
        lo, hi = times[j], times[j+1]
        counts .+= events[lo]
        counts[1] == 1 || continue
        any(!iszero, @view counts[n+1:end]) && continue
        beta = counts[1:min(n, length(counts))]
        length(beta) < n && push!(beta, top)
        top !== nothing && beta[end] != top && continue
        sum(isodd(i) ? beta[i] : -beta[i] for i in 1:n) == chi || continue
        all(beta .<= m) || continue
        # M(t) - P(t) = (1+t)Q(t) with nonnegative coefficients.
        q = 0
        for i in 1:n
            q = m[i] - beta[i] - q
            q < 0 && break
        end
        q == 0 || continue
        ratio = lo == 0 ? Inf : hi/lo
        ratio >= min_ratio || continue
        epsilon = lo == 0 ? hi/2 : sqrt(lo)*sqrt(hi)
        lo < epsilon < hi || continue
        push!(windows, (; epsilon, betti=beta, interval=(lo,hi), ratio))
    end
    return sort!(windows; by=w -> w.ratio, rev=true)
end

"""
    find_epsilon(D, C; dim, compact=nothing, threshold=Inf, min_ratio=1.1,
                 comparisons=(), details=false)

Select the geometric midpoint of the widest multiplicative interval with
unchanged active bars satisfying connectivity, Euler and Morse checks.
Return nothing if none passes. Supply unfiltered Ripserer diagrams (cutoff=0)
in order from H0. Use the dimension of C, not the ambient dimension.
The upper endpoint of each interval is excluded. The search is capped at
the smaller of threshold and the recorded filtration limit.

For connected positive-dimensional manifolds without boundary over F₂,
compact=true requires top Betti number 1 and compact=false requires 0.
Only then may D omit the top dimension. Compactness refers to C itself.
Use comparisons=(D_fine, D_other_level) for additional runs of the same
component and field. Each must admit the same Betti vector on some stable
interval, possibly at a different scale. No resampling is performed.

With details=true, return the best candidate and all compatible windows.
Distinct surviving Betti vectors flag ambiguity. This is a heuristic.
"""
function find_epsilon(D, C::Component; dim::Integer, compact::Union{Nothing,Bool}=nothing,
                      threshold::Real=Inf, min_ratio::Real=1.1,
                      comparisons=(), details::Bool=false)
    dim >= 0 || throw(ArgumentError("dim must be nonnegative"))
    isfinite(min_ratio) && min_ratio >= 1 || throw(ArgumentError("min_ratio must be at least 1"))
    all(k -> 0 <= k <= dim, C.indices) || throw(ArgumentError("invalid Morse index"))
    dim == 0 && compact === false && throw(ArgumentError("a connected 0-manifold is compact"))
    m = [count(==(k), C.indices) for k in 0:dim]
    field = _diagram_field(D)
    compact !== nothing && dim > 0 && field != Ripserer.Mod{2} &&
        throw(ArgumentError("compact requires mod-2 coefficients. Otherwise compute through H_dim and omit compact."))
    top = compact === nothing || dim == 0 ? nothing : Int(compact)
    windows(X) = _routing_windows(X, m, C.euler_characteristic, top, threshold, min_ratio)
    candidates = windows(D)
    for X in comparisons
        _diagram_field(X) == field || throw(ArgumentError("comparison diagrams must use the same field"))
        matching = Set(Tuple(w.betti) for w in windows(X))
        filter!(w -> Tuple(w.betti) in matching, candidates)
    end
    isempty(candidates) && return nothing
    best = first(candidates)
    ambiguous = any(w -> w.betti != best.betti, candidates)
    details && return (; best..., ambiguous, candidates)
    ambiguous && @warn "Multiple Betti vectors pass. Inspect with details=true."
    return best.epsilon
end
