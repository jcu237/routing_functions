import Ripserer

@testset "Positive codimension" begin
    @var x y
    r = RoutingFunction(1, [x, y], [1.0, 0.0])
    for G in (Expression[], [0], [Expression(0), Expression(0)])
        @test_throws ArgumentError RoutingCache(r, G)
        @test_throws ArgumentError RoutingCache(r, G; dim = 1)
        @test_throws ArgumentError routing_system(r, G)
        @test_throws ArgumentError jacobian_rank_locus(G, [x, y])
        @test_throws ArgumentError codimension(G, [x, y])
    end
    @test_throws ArgumentError RoutingCache(r, [x]; dim = 2)
    @test_throws ArgumentError hessian(x^2, [x], [x, y], [0.0, 1.0]; dim = 2)
    cache = RoutingCache(r, [x, y]; dim = 0)
    point = Component([[0.0, 0.0]], [0])
    @test sample_component(cache, point).points == point.points
end

@testset "Superlevel sampling" begin
    @var x y
    for f in (-1, 1)
        r = RoutingFunction(f, [x, y], [0.0, 0.0])
        cache = RoutingCache(r, [y])
        C = Component([[0.0, 0.0]], [0])
        P = sample_component(cache, C; spacing = 0.18, random_directions = 0)
        @test P.status == :completed
        @test count(P.boundary) == 2
        @test P.threshold ≈ abs(evaluate_r(r, C.points[1])) / 2
        @test all(p -> abs(p[2]) < 1e-10 && abs(evaluate_r(r, p)) >= (1-1e-9)*P.threshold, P)
        @test all(p -> isapprox(abs(evaluate_r(r, p)), P.threshold; rtol = 1e-9), P[P.boundary])
        @test !any(sample_component(cache, C; spacing = 0.2, boundary = false).boundary)
        @test sample_component(cache, [C], 1; max_points = 1).status == :max_points
        @test_throws ArgumentError sample_component(cache, C; spacing = 0)
        @test_throws ArgumentError sample_component(cache, C; membership_check = :strict)
        @test_throws ArgumentError superlevel_threshold(cache, C; level = 1)
        @test_throws DimensionMismatch sample_component(cache, Component([[1.0]], [0]))
    end
end

@testset "Persistence on a square" begin
    points = [[0., 0.], [0., 1.], [1., 1.], [1., 0.]]
    C = Component(points[[1, 3]], [0, 1])
    D = Ripserer.ripserer(points; threshold = 2.0)
    @test betti_numbers(D, 0) == [4, 0]
    @test betti_numbers(D, 1) == [1, 1]
    @test betti_numbers(D, sqrt(2)) == [1, 0]
    @test_throws ArgumentError betti_numbers(D, 2.1)
    @test_throws ArgumentError betti_numbers(reverse(D), 1)
    result = find_epsilon(D, C; dim = 1, comparisons = (D,), details = true)
    @test result.interval == (1.0, sqrt(2))
    @test result.betti == [1, 1]
    @test !result.ambiguous
    @test find_epsilon(D, C; dim = 1, threshold = 1) === nothing
    @test find_epsilon(D, C; dim = 1, min_ratio = 2) === nothing
    @test find_epsilon(D[1:1], C; dim = 1, compact = true, details = true).betti == [1, 1]
    @test_throws ArgumentError find_epsilon(D[1:1], C; dim = 1)
    D3 = Ripserer.ripserer(points; modulus = 3, threshold = 2.0)
    @test_throws ArgumentError find_epsilon(D3, C; dim = 1, compact = true)
    @test_throws ArgumentError find_epsilon(D, C; dim = 1, comparisons = (D3,))
end

@testset "From a circle to a persistence diagram" begin
    @var x y
    r = RoutingFunction(1, [x, y], [0.5, 0.0])
    cache = RoutingCache(r, [x^2 + y^2 - 1])
    C = Component([[1.0, 0.0], [-1.0, 0.0]], [0, 1])
    sample = sample_component(cache, C; spacing = 0.15, random_directions = 0)
    @test sample.status == :completed
    @test !any(sample.boundary)
    @test all(p -> abs(sum(abs2, p) - 1) <= 1e-10, sample)
    D = Ripserer.ripserer(sample.points; threshold = 0.6, sparse = true)
    result = find_epsilon(D, C; dim = 1, details = true)
    @test result !== nothing
    @test betti_numbers(D, result.epsilon) == [1, 1]
end
