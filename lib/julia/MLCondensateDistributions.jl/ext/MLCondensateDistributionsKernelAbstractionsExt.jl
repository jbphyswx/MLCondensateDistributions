module MLCondensateDistributionsKernelAbstractionsExt

using KernelAbstractions: KernelAbstractions
using CUDA: CUDA

# Placeholder for KernelAbstractions-specialized MLCD methods (backend-agnostic GPU kernels). MLCD has
# no GPU/KA code yet, so this extension defines no methods — KA-backed reductions live in
# BlockwiseStatisticalReductions' own KernelAbstractions extension. This exists so loading a KA backend
# is the single switch once MLCD gains device kernels (Track 4).
#
# NOTE: the declared trigger for this extension is ["KernelAbstractions", "CUDA"], whereas BSR uses just
# ["KernelAbstractions"] for its KA extension (and ["KernelAbstractions", "CUDA"] for its CUDA one) — so
# MLCD's CUDA/KA trigger sets are swapped relative to BSR's convention. Worth reconciling before these
# gain real kernels.

end # module
