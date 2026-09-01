module MLCondensateDistributionsCUDAExt

using CUDA: CUDA

# Placeholder for CUDA-specialized MLCD methods (e.g. GPU-resident training / inference). MLCD has no
# GPU code yet, so this extension defines no methods — GPU *reductions* are provided by
# BlockwiseStatisticalReductions' own CUDA extension, which activates independently when CUDA is loaded.
# This exists so `using CUDA` is the single switch once MLCD gains GPU code paths (Track 4).
#
# NOTE: the declared trigger for this extension is ["CUDA"], whereas BSR uses ["KernelAbstractions",
# "CUDA"] for its CUDA extension. See MLCondensateDistributionsKernelAbstractionsExt.

end # module
