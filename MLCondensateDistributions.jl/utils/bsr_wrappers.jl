module BSRWrappers

using BlockwiseStatisticalReductions

"""bsr_blockwise_mean(arr, fx, fy, fz)

Wrapper that calls BSR's `blockwise_mean` with a 3-tuple factor. Returns an Array.
"""
function bsr_blockwise_mean(arr::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    return Array(BlockwiseStatisticalReductions.blockwise_mean(arr, (fx, fy, fz)))
end

"""bsr_product_mean(x, y, wx, wy, wz)

Wrapper for BSR's `product_mean` for small-window fused products. Returns Array.
"""
function bsr_product_mean(x::AbstractArray, y::AbstractArray, wx::Int, wy::Int, wz::Int)
    window = BlockwiseStatisticalReductions.WindowConfig((wx, wy, wz), (wx, wy, wz), :valid)
    return Array(BlockwiseStatisticalReductions.product_mean(x, y, window))
end

"""bsr_product_moments(x, y, wx, wy, wz; corrected=true)

Wrapper for BSR's `product_moments` which returns a NamedTuple of moments.
"""
function bsr_product_moments(x::AbstractArray, y::AbstractArray, wx::Int, wy::Int, wz::Int; corrected::Bool=true)
    window = BlockwiseStatisticalReductions.WindowConfig((wx, wy, wz), (wx, wy, wz), :valid)
    return BlockwiseStatisticalReductions.product_moments(x, y, window; corrected=corrected)
end

"""bsr_blockwise_mean_M2(arr, fx, fy, fz)

Return `(mean, M2)` where `M2` is the population sum of squared deviations
`Σ (x - mean)²` per block, matching `conv3d_block_mean_M2` semantics.
"""
function bsr_blockwise_mean_M2(arr::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    window = BlockwiseStatisticalReductions.WindowConfig((fx, fy, fz), (fx, fy, fz), :valid)
    moments = BlockwiseStatisticalReductions.product_moments(arr, arr, window; corrected=false)
    mean = Array(moments.mean_x)
    # moments.var_x is population variance (mean of squared deviations); convert to M2 sum
    M2 = Array(moments.var_x .* (fx * fy * fz))
    return mean, M2
end

"""bsr_blockwise_covariance_C(x, y, fx, fy, fz)

Return `(mean_x, mean_y, C)` where `C` is the population covariance numerator
`Σ (x−x̄)(y−ȳ)` per block, matching `conv3d_block_covariance_C` semantics.
"""
function bsr_blockwise_covariance_C(x::AbstractArray{T,3}, y::AbstractArray{T,3}, fx::Int, fy::Int, fz::Int) where {T}
    window = BlockwiseStatisticalReductions.WindowConfig((fx, fy, fz), (fx, fy, fz), :valid)
    moments = BlockwiseStatisticalReductions.product_moments(x, y, window; corrected=false)
    mx = Array(moments.mean_x)
    my = Array(moments.mean_y)
    C = Array(moments.cov_xy .* (fx * fy * fz))
    return mx, my, C
end

export bsr_blockwise_mean, bsr_product_mean, bsr_product_moments, bsr_blockwise_mean_M2, bsr_blockwise_covariance_C

end # module
