"""
Evaluate the literature closures against every dataset that can feed them.

    include("run.jl")
    constants()    # the constants still to be decided; returns how many

Each closure is evaluated twice: once with the constants its paper states, once with its free
parameters fitted. Both are reported, together with how far the fitted values moved and how much the
skill moves when a constant moves, so a closure whose structure is right is not condemned by a
mistuned constant and one that only works at a contorted constant is not credited.

The machinery under `src/` — catalogue, evaluation, calibration, sensitivity, skill and the figures —
runs today and is exercised end to end on the synthetic rows in `test/`. 
"""

include("src/substitutions.jl")
using .Substitutions: Substitutions

const HERE = @__DIR__

"""
    constants(io = stdout) -> Int

Print the constants still to be decided and return how many there are.
"""
function constants(io::IO = stdout)
    n = Substitutions.report(io)
    n > 0 && println(io, "\nDecide these in config.toml under [substituted], or in the registry itself.")
    return n
end
