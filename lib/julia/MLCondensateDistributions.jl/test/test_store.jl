using MLCondensateDistributions: MLCondensateDistributions as MLCD
using BlockwiseStatisticalReductions: BlockwiseStatisticalReductions as BSR
using DataFrames: DataFrames
using Parquet2: Parquet2
using Test: Test

const St = MLCD.Store
const Q = MLCD.Quantities
const C = MLCD.Conditions
const R = MLCD.Reduce
const Gr = MLCD.Grids

row_has(df, name) = String(name) in String.(DataFrames.names(df))

# One real reduction, so the store is exercised on the table the engine actually produces.
function probe_table()
    g = Gr.Grid(Gr.Axis(:x, 8, BSR.Regular(50.0)), Gr.Axis(:z, 2, BSR.Regular(10.0)))
    n = 16
    fields = (
        w  = reshape(Float64[sin(2i) for i in 1:n], 8, 2),
        u  = reshape(Float64[cos(3i) for i in 1:n], 8, 2),
        v  = reshape(Float64[sin(5i) for i in 1:n], 8, 2),
        qt = reshape(Float64[0.01 + 1e-4 * i for i in 1:n], 8, 2),
        qc = reshape(Float64[iseven(i) ? 5e-10 : 0.0 for i in 1:n], 8, 2),
    )
    cloud = C.SampleSet(:cloud, C.Threshold(:qc, >=(1e-10)))
    req = R.ReductionRequest(
        quantities = [Q.Mean(:qt), Q.Mean(:w), Q.Variance(:w), Q.Variance(:u), Q.Variance(:v),
                      Q.Variance(:qt), Q.Moment(:w, :w, :w), Q.Covariance(:w, :qt)],
        sample_sets = [cloud], horizontal_extents = [200.0])
    df = R.reduce_fields(req, fields, g; source = "probe", case = "c0")
    meta = St.StoreMetadata(source = "probe", quantities = req.quantities,
                            sample_sets = req.sample_sets, request = "probe_table",
                            extra = Dict("case" => "c0"))
    return (df, meta, req)
end

Test.@testset "StoreMetadata takes the schema convention from Schema, not the caller" begin
    _, meta, _ = probe_table()
    Test.@test meta.schema_version == MLCD.Schema.SCHEMA_VERSION
    Test.@test meta.moment_convention == "population"
    Test.@test "m3_w_w_w" in meta.quantities
    Test.@test sort(meta.sample_sets) == ["all", "cloud"]
    Test.@test meta.extra["case"] == "c0"
    Test.@test !isempty(meta.created_utc)
end

Test.@testset "Partition round-trip" begin
    mktempdir() do root
        d = MLCD.Depot.DataDepot(root)
        df, meta, _ = probe_table()

        dir = St.write_partition(d, "probe", "blocks", "202601", df, meta)
        Test.@test isdir(dir)
        Test.@test isfile(joinpath(dir, "data.parquet"))
        Test.@test isfile(joinpath(dir, "manifest.toml"))
        # the write is atomic: no partial file is left behind
        Test.@test !isfile(joinpath(dir, "data.parquet.writing"))

        back, backmeta = St.read_partition(d, "probe", "blocks", "202601")
        Test.@test DataFrames.nrow(back) == DataFrames.nrow(df)
        Test.@test DataFrames.names(back) == DataFrames.names(df)
        Test.@test back.m3_w_w_w ≈ df.m3_w_w_w
        Test.@test back.m2_w_w__cloud ≈ df.m2_w_w__cloud
        Test.@test back.n == df.n

        Test.@test backmeta.schema_version == meta.schema_version
        Test.@test backmeta.moment_convention == meta.moment_convention
        Test.@test backmeta.source == "probe"
        Test.@test backmeta.quantities == meta.quantities
        Test.@test backmeta.sample_sets == meta.sample_sets
        Test.@test backmeta.request == "probe_table"
        Test.@test backmeta.extra["case"] == "c0"

        man = St.read_manifest(d, "probe", "blocks", "202601")
        Test.@test man["row_count"] == DataFrames.nrow(df)
        Test.@test man["partition"] == "202601"
        Test.@test man["product"] == "blocks"
        Test.@test Set(man["columns"]) == Set(String.(DataFrames.names(df)))

        Test.@test St.list_partitions(d, "probe", "blocks") == ["202601"]
        Test.@test isempty(St.list_partitions(d, "probe", "absent"))
    end
end

Test.@testset "A column survives being written and read back" begin
    g = Gr.Grid(Gr.Axis(:x, 4, BSR.Regular(50.0)), Gr.Axis(:y, 4, BSR.Regular(50.0)),
                Gr.Axis(:z, 6, BSR.Regular(10.0)))
    fields = (w = reshape(Float64[i for i in 1:(4 * 4 * 6)], 4, 4, 6),)
    req = R.ReductionRequest(quantities = [Q.Mean(:w)], horizontal_extents = [100.0],
                             vertical_extent = 20.0)
    df = R.reduce_fields(req, fields, g; source = "probe", case = "c1")
    meta = St.StoreMetadata(source = "probe", quantities = req.quantities,
                            sample_sets = req.sample_sets, request = "columns")
    key = collect(MLCD.Schema.COLUMN_KEY_COLUMNS)

    mktempdir() do root
        d = MLCD.Depot.DataDepot(root)
        St.write_partition(d, "probe", "blocks", "202601", df, meta)
        back, _ = St.read_partition(d, "probe", "blocks", "202601")

        Test.@test back.column_x == df.column_x
        Test.@test back.column_y == df.column_y
        Test.@test back.window_index == df.window_index
        Test.@test all(ismissing, back.column_track)

        # the reason the label exists: row order is what carries the column structure in memory,
        # and a write and read need not preserve it
        Test.@test length(DataFrames.groupby(back, key)) == 4
        Test.@test all(sub -> DataFrames.nrow(sub) == 3, DataFrames.groupby(back, key))
        Test.@test all(sub -> length(unique(sub.z)) == 3, DataFrames.groupby(back, key))
    end
end

Test.@testset "A file whose provenance is unknown is refused" begin
    mktempdir() do root
        d = MLCD.Depot.DataDepot(root)
        df, _, _ = probe_table()

        # written under a different schema version
        dir = St.partition_path(d, "probe", "blocks", "old")
        mkpath(dir)
        Parquet2.writefile(joinpath(dir, "data.parquet"), df;
                           metadata = Dict("mlcd.schema_version" => "mlcd-tabular-0"))
        err = try St.read_partition(d, "probe", "blocks", "old") catch e; e end
        Test.@test err isa ArgumentError
        Test.@test occursin("mlcd-tabular-0", err.msg)
        Test.@test occursin(MLCD.Schema.SCHEMA_VERSION, err.msg)

        # written with no stamp at all, as the previous layout did
        dir2 = St.partition_path(d, "probe", "blocks", "unstamped")
        mkpath(dir2)
        Parquet2.writefile(joinpath(dir2, "data.parquet"), df)
        err2 = try St.read_partition(d, "probe", "blocks", "unstamped") catch e; e end
        Test.@test err2 isa ArgumentError
        Test.@test occursin("schema_version", err2.msg)

        Test.@test_throws ArgumentError St.read_partition(d, "probe", "blocks", "nothing_here")
    end
end

Test.@testset "The stored table holds no derived column" begin
    df, _, _ = probe_table()
    cols = String.(DataFrames.names(df))
    for forbidden in ("var_w", "std_w", "skew_w", "corr_w_qt", "tke", "cloud_fraction", "frac_cloud")
        Test.@test !(forbidden in cols)
    end
    # what it does hold are the sufficient statistics those are computed from
    for required in ("n", "n__cloud", "m2_w_w", "m3_w_w_w", "m2_qt_w")
        Test.@test required in cols
    end
end

Test.@testset "materialize! widens a table from the statistics already in it" begin
    df, _, _ = probe_table()
    before = DataFrames.ncol(df)

    St.materialize!(df, [:tke, (:variance, :w), (:standard_deviation, :w),
                         (:skewness, :w), (:correlation, :w, :qt), (:fraction, :cloud)])
    Test.@test DataFrames.ncol(df) == before + 6

    row = first(DataFrames.eachrow(df))
    Test.@test row.tke ≈ (row.m2_u_u + row.m2_v_v + row.m2_w_w) / 2
    Test.@test row.var_w == row.m2_w_w
    Test.@test row.std_w ≈ sqrt(row.m2_w_w)
    Test.@test row.skew_w ≈ row.m3_w_w_w / row.m2_w_w^1.5
    Test.@test row.corr_w_qt ≈ row.m2_qt_w / sqrt(row.m2_w_w * row.m2_qt_qt)
    Test.@test row.frac_cloud ≈ row.n__cloud / row.n

    # a conditional set gets its own suffixed columns
    St.materialize!(df, [(:variance, :w)]; set = :cloud)
    Test.@test row_has(df, :var_w__cloud)
    Test.@test first(df.var_w__cloud) == first(df.m2_w_w__cloud)

    Test.@test_throws ArgumentError St.materialize!(df, [:nonsense])
    Test.@test_throws ArgumentError St.materialize!(df, [(:nonsense, :w)])

    # a derived quantity whose inputs were never requested names the missing column
    err = try St.materialize!(df, [(:correlation, :w, :ql)]) catch e; e end
    Test.@test err isa ArgumentError
    Test.@test occursin("m2_ql_w", err.msg)  # sorted factors: the covariance is the first miss
end

