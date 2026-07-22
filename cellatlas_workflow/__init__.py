"""Reusable workflow utilities for CellAtlas / CTransformer."""

from .manifest import (
    ChannelRecord,
    DatasetManifest,
    SampleRecord,
    TimepointRecord,
    filter_manifest,
    merge_manifests,
    scan_canonical_layout,
    validate_manifest,
)

from .benchmark import (
    SegmentationMetricRow,
    benchmark_manifest,
    binary_dice_iou,
    boundary_f1_score,
    hausdorff_distance,
    instance_matched_iou,
)

from .quantification import (
    CellMeasurement,
    compare_channels,
    measure_segcell,
    quantify_manifest,
    summarize_quantification,
    write_centroid_tracks,
)

from .statistics import (
    TestResult,
    bootstrap_ci,
    cohens_d,
    compare_all_pairs,
    multiple_comparison_correction,
    paired_ttest,
    summarize_metrics,
    wilcoxon_test,
)

from .benchmark_summary import (
    MethodBenchmark,
    aggregate_method_comparison,
    generate_latex_table,
    load_benchmarks_from_csv,
    plot_benchmark_comparison,
)

from .pipeline import (
    CommandResult,
    run_command,
    run_identity_mapping_step,
    run_morphology_step,
    run_segmentation_step,
)

from .adapters import (
    AdapterResult,
    adapt_ascidian_tar,
    adapt_generic_nifti,
    adapt_multichannel_zarr,
    adapt_ometiff,
    adapt_plantseg_h5,
    index_zebrahub_like_dataset,
)

__all__ = [
    # manifest
    "ChannelRecord",
    "DatasetManifest",
    "SampleRecord",
    "TimepointRecord",
    "filter_manifest",
    "merge_manifests",
    "scan_canonical_layout",
    "validate_manifest",
    # benchmark
    "SegmentationMetricRow",
    "benchmark_manifest",
    "binary_dice_iou",
    "boundary_f1_score",
    "hausdorff_distance",
    "instance_matched_iou",
    # quantification
    "CellMeasurement",
    "compare_channels",
    "measure_segcell",
    "quantify_manifest",
    "summarize_quantification",
    "write_centroid_tracks",
    # statistics
    "TestResult",
    "bootstrap_ci",
    "cohens_d",
    "compare_all_pairs",
    "multiple_comparison_correction",
    "paired_ttest",
    "summarize_metrics",
    "wilcoxon_test",
    # benchmark_summary
    "MethodBenchmark",
    "aggregate_method_comparison",
    "generate_latex_table",
    "load_benchmarks_from_csv",
    "plot_benchmark_comparison",
    # pipeline
    "CommandResult",
    "run_command",
    "run_identity_mapping_step",
    "run_morphology_step",
    "run_segmentation_step",
    # adapters
    "AdapterResult",
    "adapt_ascidian_tar",
    "adapt_generic_nifti",
    "adapt_multichannel_zarr",
    "adapt_ometiff",
    "adapt_plantseg_h5",
    "index_zebrahub_like_dataset",
]

