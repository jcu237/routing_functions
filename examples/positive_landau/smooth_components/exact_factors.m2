-- Factors of the routing numerator f of smooth.jl that remove the singular locus of Y and
-- nothing else.
--
-- ../results/<name>.txt (written by ../<name>.m2) lists the pieces of the singular locus
-- of Y, each with a "cut": one element of its ideal Q. A cut vanishes on V(Q), but also on
-- a hypersurface section of the regular components of Y. That is harmless when the
-- question is which components have positive points (positive.jl), but it cuts smooth
-- points out of Y, so Y ∖ V(f) has more connected components than Y ∖ Sing(Y). Here every
-- piece gets a factor whose real zeros on Y lie in the singular locus:
--
--   * elements g_1, ..., g_m of Q are chosen one at a time, each one not vanishing on any
--     irreducible component of V(P + (g_1, ..., g_{i-1})), P a regular component of Y, that
--     is not "covered". A prime is covered if V of it lies in a piece of the singular locus,
--     or in α_e = 0 or U = 0, which Y does not meet (the y equation). Each step lowers the
--     dimension of what is not covered, so this stops; if no element is found, all the
--     generators of Q are used, which always works.
--   * the factor is g_1 if m = 1 ("cut"), else g_1^2 + ... + g_m^2 ("squares"), whose real
--     zeros are those of g_1, ..., g_m.
--
-- So on Y, the real zeros of the factor lie in V(Q) ∪ (the rest of the singular locus).
-- The test is over ℂ, so it can reject a cut whose extra zeros are all non-real; the
-- result is then a higher-degree factor than needed, never a wrong one.
--
-- Only stratum 1 (Y itself) is treated, as in smooth.jl.
--
--   M2 --script examples/positive_landau/smooth_components/exact_factors.m2 par
--
-- writes smooth_components/factors/par.txt, which smooth.jl reads.

say = x -> (stdio << x << endl << flush;);
polynomials = Q -> flatten entries mingens Q;
byDegree = L -> apply(sort apply(#L, i -> (first degree L#i, size L#i, i)), d -> L#(last d));
candidates = Q -> byDegree unique(polynomials Q | flatten entries gens gb Q);

if #scriptCommandLine < 2 then error "usage: M2 --script exact_factors.m2 NAME";
name = scriptCommandLine#1;
smoothDirectory = currentFileDirectory;
landauDirectory = smoothDirectory | "../";

load(landauDirectory | "equations/" | name | ".m2");     -- R, U, alphaVariables
use R;

-- stratum 1 of ../results/<name>.txt: its components and pieces
fields = line -> separateRegexp(" \\| ", line);
polys = str -> apply(separateRegexp(" ; ", str), s -> value s);
resultLines = select(lines get(landauDirectory | "results/" | name | ".txt"),
                     l -> #l > 0 and first l != "#");
if last resultLines != "done" then error("../results/" | name | ".txt is incomplete");
regular = {}; pieces = {}; pieceNumbers = {}; stratum = 0;
scan(resultLines, l -> (
    F := fields l;
    if F#0 == "stratum" then stratum = value F#1
    else if stratum == 1 and F#0 == "component" and F#4 == "regular" then
        regular = append(regular, ideal polys F#6)
    else if stratum == 1 and F#0 == "piece" then (
        pieces = append(pieces, ideal polys F#6);
        pieceNumbers = append(pieceNumbers, value F#1))));

removed = {U} | alphaVariables;
covered = B -> any(removed, h -> h % B == 0) or any(pieces, Q -> isSubset(Q, B));

-- the components of V(P + (gs)), P regular, that are not covered
uncovered = gs -> flatten apply(regular, P -> select(minimalPrimes(P + ideal gs), B -> not covered B));
avoids = (g, bad) -> g != 0 and all(bad, B -> g % B != 0);

exactElements = Q -> (
    gs := {};
    bad := uncovered gs;
    while #bad > 0 do (
        g := select(1, candidates Q, h -> avoids(h, bad));
        if #g == 0 then (
            for trial from 1 to 20 do (
                h := sum(polynomials Q, q -> random(-9, 9) * q);
                if avoids(h, bad) then (g = {h}; break)));
        if #g == 0 then return polynomials Q;          -- V(P + Q) ⊆ V(Q) is covered
        gs = append(gs, first g);
        bad = uncovered gs);
    -- no regular component to protect (Y lies in the singular locus): any element will do
    if #gs == 0 then gs = {first candidates Q};
    gs);

out = {};
scan(#pieces, i -> (
    Q := pieces#i;
    gs := exactElements Q;
    kind := if #gs == 1 then "cut" else "squares";
    factor := if #gs == 1 then first gs else sum(gs, g -> g^2);
    say("piece " | toString pieceNumbers#i | " (dim " | toString dim Q | "): " | kind |
        ", degree " | toString first degree factor | ", from " | toString gs);
    out = append(out, concatenate between(" | ",
        {"factor", toString pieceNumbers#i, kind, toString factor,
         concatenate between(" ; ", apply(gs, toString))}))));

if not isDirectory(smoothDirectory | "factors") then makeDirectory(smoothDirectory | "factors");
file = smoothDirectory | "factors/" | name | ".txt";
o = openOut file;
o << "# Factors of the routing numerator of smooth.jl for the diagram " << name << ", written by" << endl;
o << "# exact_factors.m2 from ../results/" << name << ".txt. On Y their real zeros lie in the singular locus." << endl;
o << "#   diagram | name" << endl;
o << "#   factor | piece number | cut or squares | polynomial | the elements of the piece's ideal it is made of" << endl;
o << "diagram | " << name << endl;
scan(out, l -> o << l << endl);
o << "done" << endl;
close o;
say("wrote " | file);
