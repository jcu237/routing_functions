using ConnectedComponents
using Random
using Ripserer: ripserer

# All three examples are connected compact manifolds without boundary.
# Pass dim_max = dim - 1 to infer the top Betti number over F₂.
function analyze(cache; spacing, threshold, dim_max = cache.n - cache.c)
    C = only(connected_components(cache))
    sample = sample_component(cache, C; spacing, boundary = false)
    @show C sample
    if sample.status != :completed
        @warn "Sampling did not finish. Check spacing and the point budget."
        return nothing
    end

    diagrams = ripserer(sample.points; modulus = 2, dim_max, threshold, sparse = true)
    result = find_epsilon(diagrams, C; dim = sample.dimension, compact = true, details = true)
    if isnothing(result)
        @warn "No compatible interval found. Try finer sampling or a higher threshold."
    else
        @show result.interval result.epsilon result.betti result.ambiguous
    end
    return (; sample, diagrams, result)
end
