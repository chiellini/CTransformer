"""Command line entry point for reusable CellAtlas workflow utilities."""

from __future__ import annotations

import argparse
from pathlib import Path

from m2ngan.cli import add_subcommands as add_m2ngan_subcommands

from .adapters import (
    adapt_ascidian_tar,
    adapt_generic_nifti,
    adapt_multichannel_zarr,
    adapt_ometiff,
    adapt_plantseg_h5,
    index_zebrahub_like_dataset,
)
from .benchmark import benchmark_manifest
from .benchmark_summary import (
    aggregate_method_comparison,
    generate_latex_table,
    load_benchmarks_from_csv,
    plot_benchmark_comparison,
    write_comparison_json,
)
from .manifest import DatasetManifest, scan_canonical_layout
from .pipeline import run_identity_mapping_step, run_morphology_step, run_segmentation_step
from .quantification import compare_channels, quantify_manifest, summarize_quantification, write_centroid_tracks
from .statistics import compare_all_pairs, summarize_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cellatlas-workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    # ----------------------------------------------------------------
    # scan-manifest
    # ----------------------------------------------------------------
    scan = sub.add_parser("scan-manifest", help="Scan canonical layout and write manifest JSON.")
    scan.add_argument("--root", type=Path, required=True)
    scan.add_argument("--out", type=Path, required=True)
    scan.add_argument("--name", type=str, default=None)
    scan.add_argument("--organism", type=str, default="unknown")
    scan.add_argument("--dataset-name", type=str, default="")
    scan.add_argument(
        "--voxel-size",
        type=float,
        nargs=3,
        default=None,
        metavar=("Z", "Y", "X"),
        help="Optional voxel size recorded in manifest.",
    )

    # ----------------------------------------------------------------
    # adapt-generic-nifti
    # ----------------------------------------------------------------
    generic = sub.add_parser("adapt-generic-nifti", help="Adapt NIfTI files into canonical layout.")
    generic.add_argument("--input-root", type=Path, required=True)
    generic.add_argument("--output-root", type=Path, required=True)
    generic.add_argument("--sample-id", type=str, required=True)
    generic.add_argument("--organism", type=str, default="unknown")
    generic.add_argument("--raw-memb-glob", type=str, default="*rawMemb*.nii.gz")
    generic.add_argument("--raw-nuc-glob", type=str, default="*rawNuc*.nii.gz")
    generic.add_argument("--protein-glob", type=str, default=None)
    generic.add_argument("--protein-name", type=str, default="protein")
    generic.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    generic.add_argument("--overwrite", action="store_true")
    generic.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # adapt-plantseg-h5
    # ----------------------------------------------------------------
    plantseg = sub.add_parser("adapt-plantseg-h5", help="Adapt PlantSeg HDF5 raw/label files.")
    plantseg.add_argument("--input-root", type=Path, required=True)
    plantseg.add_argument("--output-root", type=Path, required=True)
    plantseg.add_argument("--sample-prefix", type=str, default="plantseg")
    plantseg.add_argument("--organism", type=str, default="Arabidopsis thaliana")
    plantseg.add_argument("--raw-key", type=str, default="raw")
    plantseg.add_argument("--label-key", type=str, default="label")
    plantseg.add_argument("--overwrite", action="store_true")
    plantseg.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # adapt-zebrahub-index
    # ----------------------------------------------------------------
    zebra = sub.add_parser("adapt-zebrahub-index", help="Index exported zebrafish NIfTI/TIFF channels.")
    zebra.add_argument("--input-root", type=Path, required=True)
    zebra.add_argument("--output-root", type=Path, required=True)
    zebra.add_argument("--sample-id", type=str, required=True)
    zebra.add_argument("--organism", type=str, default="Danio rerio")
    zebra.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    zebra.add_argument("--overwrite", action="store_true")
    zebra.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # adapt-ascidian-tar
    # ----------------------------------------------------------------
    ascidian = sub.add_parser("adapt-ascidian-tar", help="Adapt ascidian/Phallusia tar archives to canonical layout.")
    ascidian.add_argument("--tar-paths", type=Path, nargs="+", required=True)
    ascidian.add_argument("--output-root", type=Path, required=True)
    ascidian.add_argument("--sample-prefix", type=str, default="ascidian")
    ascidian.add_argument("--organism", type=str, default="Phallusia mammillata")
    ascidian.add_argument("--no-extract", action="store_true", help="Tar paths are already extracted directories.")
    ascidian.add_argument("--mode", choices=["symlink", "copy"], default="symlink")
    ascidian.add_argument("--overwrite", action="store_true")
    ascidian.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # adapt-ometiff
    # ----------------------------------------------------------------
    ometiff = sub.add_parser("adapt-ometiff", help="Adapt OME-TIFF files into canonical layout.")
    ometiff.add_argument("--input-root", type=Path, required=True)
    ometiff.add_argument("--output-root", type=Path, required=True)
    ometiff.add_argument("--sample-id", type=str, required=True)
    ometiff.add_argument("--organism", type=str, default="unknown")
    ometiff.add_argument("--mode", choices=["symlink", "copy"], default="copy")
    ometiff.add_argument("--overwrite", action="store_true")
    ometiff.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # adapt-zarr
    # ----------------------------------------------------------------
    zarr_cmd = sub.add_parser("adapt-zarr", help="Adapt OME-Zarr datasets into canonical NIfTI layout.")
    zarr_cmd.add_argument("--input-root", type=Path, required=True)
    zarr_cmd.add_argument("--output-root", type=Path, required=True)
    zarr_cmd.add_argument("--sample-id", type=str, required=True)
    zarr_cmd.add_argument("--organism", type=str, default="Danio rerio")
    zarr_cmd.add_argument("--overwrite", action="store_true")
    zarr_cmd.add_argument("--manifest-out", type=Path, default=None)

    # ----------------------------------------------------------------
    # run-m2ngan
    # ----------------------------------------------------------------
    m2ngan = sub.add_parser(
        "run-m2ngan",
        help="Generate pseudo RawNuc volumes with the integrated m2nGAN package.",
    )
    add_m2ngan_subcommands(m2ngan)

    # ----------------------------------------------------------------
    # run-* wrappers
    # ----------------------------------------------------------------
    run_seg = sub.add_parser("run-segmentation", help="Run existing 3_run_segmentation.py through wrapper.")
    run_seg.add_argument("--repo-root", type=Path, default=Path.cwd())
    run_seg.add_argument("--cfg", type=Path, required=True)
    run_seg.add_argument("--gpu", type=str, default="0")
    run_seg.add_argument("--python-bin", type=str, default="python")
    run_seg.add_argument("--dry-run", action="store_true")

    identity = sub.add_parser("run-identity-map", help="Run existing 6_build_cell_shape_map.py wrapper.")
    identity.add_argument("--repo-root", type=Path, default=Path.cwd())
    identity.add_argument("--embryo-names", type=str, required=True)
    identity.add_argument("--segmented-root-path", type=Path, required=True)
    identity.add_argument("--annotated-root-path", type=Path, required=True)
    identity.add_argument("--name-dictionary-path", type=Path, required=True)
    identity.add_argument("--cell-fate-dictionary", type=Path, required=True)
    identity.add_argument("--output-saving-path", type=Path, required=True)
    identity.add_argument("--python-bin", type=str, default="python")
    identity.add_argument("--dry-run", action="store_true")

    morph = sub.add_parser("run-morphology", help="Run existing 7_cell_morphological_analysis.py wrapper.")
    morph.add_argument("--repo-root", type=Path, default=Path.cwd())
    morph.add_argument("--embryo-names", type=str, required=True)
    morph.add_argument("--cell-identity-assigned-path", type=Path, required=True)
    morph.add_argument("--annotated-root-path", type=Path, required=True)
    morph.add_argument("--name-dictionary-path", type=Path, required=True)
    morph.add_argument("--stat-path", type=Path, default=None)
    morph.add_argument("--python-bin", type=str, default="python")
    morph.add_argument("--dry-run", action="store_true")

    # ----------------------------------------------------------------
    # quantify
    # ----------------------------------------------------------------
    quant = sub.add_parser("quantify", help="Generic cell volume and protein intensity quantification.")
    quant.add_argument("--manifest", type=Path, required=True)
    quant.add_argument("--out", type=Path, required=True)
    quant.add_argument("--compute-surface", action="store_true", help="Estimate cell surface area (slower).")

    # ----------------------------------------------------------------
    # summarize
    # ----------------------------------------------------------------
    summary = sub.add_parser("summarize", help="Generate per-sample or per-timepoint summary statistics.")
    summary.add_argument("--manifest", type=Path, required=True)
    summary.add_argument("--out-dir", type=Path, required=True)
    summary.add_argument("--group-by", choices=["sample_id", "timepoint"], default="sample_id")

    # ----------------------------------------------------------------
    # compare-channels
    # ----------------------------------------------------------------
    comp_ch = sub.add_parser("compare-channels", help="Compare two protein channels across shared cells.")
    comp_ch.add_argument("--manifest", type=Path, required=True)
    comp_ch.add_argument("--out", type=Path, required=True)
    comp_ch.add_argument("--channel-a", type=str, required=True)
    comp_ch.add_argument("--channel-b", type=str, required=True)

    # ----------------------------------------------------------------
    # centroid-tracks
    # ----------------------------------------------------------------
    tracks = sub.add_parser("centroid-tracks", help="Export generic cell centroid table.")
    tracks.add_argument("--manifest", type=Path, required=True)
    tracks.add_argument("--out", type=Path, required=True)

    # ----------------------------------------------------------------
    # benchmark-segmentation
    # ----------------------------------------------------------------
    bench = sub.add_parser("benchmark-segmentation", help="Compute binary Dice/IoU/HD95/BoundaryF1 from manifest pred/GT pairs.")
    bench.add_argument("--manifest", type=Path, required=True)
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--prediction-channel", type=str, default="seg_cell")
    bench.add_argument("--gt-key", type=str, default="seg_cell_gt")
    bench.add_argument(
        "--metrics",
        type=str,
        nargs="*",
        default=None,
        help="Metrics to compute: dice, iou, hd95, boundary_f1 (default: all)",
    )
    bench.add_argument("--voxel-size", type=float, nargs=3, default=None, metavar=("Z", "Y", "X"))

    # ----------------------------------------------------------------
    # compare-benchmarks
    # ----------------------------------------------------------------
    comp = sub.add_parser("compare-benchmarks", help="Multi-method benchmark comparison and statistical tests.")
    comp.add_argument("--method-csvs", type=Path, nargs="+", required=True,
                       help="CSV files from benchmark-segmentation, one per method.")
    comp.add_argument("--method-names", type=str, nargs="+", required=True,
                       help="Method names matching the CSV order.")
    comp.add_argument("--out-dir", type=Path, required=True)
    comp.add_argument("--metric", type=str, default="dice", help="Metric column to compare.")
    comp.add_argument("--reference", type=str, default=None, help="Reference method for pairwise tests.")
    comp.add_argument("--test", choices=["wilcoxon", "ttest"], default="wilcoxon")
    comp.add_argument("--alpha", type=float, default=0.05)

    # ----------------------------------------------------------------
    # stats-test
    # ----------------------------------------------------------------
    stest = sub.add_parser("stats-test", help="Run statistical test between two sets of values.")
    stest.add_argument("--values-a", type=float, nargs="+", required=True)
    stest.add_argument("--values-b", type=float, nargs="+", required=True)
    stest.add_argument("--test", choices=["wilcoxon", "ttest"], default="wilcoxon")
    stest.add_argument("--alpha", type=float, default=0.05)
    stest.add_argument("--name-a", type=str, default="A")
    stest.add_argument("--name-b", type=str, default="B")

    # ----------------------------------------------------------------
    # validate-manifest
    # ----------------------------------------------------------------
    valid = sub.add_parser("validate-manifest", help="Validate that manifest file paths exist.")
    valid.add_argument("--manifest", type=Path, required=True)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # --- scan-manifest ---
    if args.command == "scan-manifest":
        manifest = scan_canonical_layout(
            root=args.root,
            name=args.name,
            organism=args.organism,
            dataset_name=args.dataset_name,
            voxel_size=args.voxel_size,
        )
        manifest.save_json(args.out)
        print(f"Wrote manifest: {args.out}")
        print(f"Samples: {len(manifest.samples)}")
        print(f"Timepoints: {sum(len(sample.timepoints) for sample in manifest.samples)}")

    # --- adapt-generic-nifti ---
    elif args.command == "adapt-generic-nifti":
        result = adapt_generic_nifti(
            input_root=args.input_root,
            output_root=args.output_root,
            sample_id=args.sample_id,
            organism=args.organism,
            raw_memb_glob=args.raw_memb_glob,
            raw_nuc_glob=args.raw_nuc_glob,
            protein_glob=args.protein_glob,
            protein_name=args.protein_name,
            mode=args.mode,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Adapted generic NIfTI dataset: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- adapt-plantseg-h5 ---
    elif args.command == "adapt-plantseg-h5":
        result = adapt_plantseg_h5(
            input_root=args.input_root,
            output_root=args.output_root,
            sample_prefix=args.sample_prefix,
            organism=args.organism,
            raw_key=args.raw_key,
            label_key=args.label_key,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Adapted PlantSeg dataset: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- adapt-zebrahub-index ---
    elif args.command == "adapt-zebrahub-index":
        result = index_zebrahub_like_dataset(
            input_root=args.input_root,
            output_root=args.output_root,
            sample_id=args.sample_id,
            organism=args.organism,
            mode=args.mode,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Indexed zebrafish-like dataset: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- adapt-ascidian-tar ---
    elif args.command == "adapt-ascidian-tar":
        result = adapt_ascidian_tar(
            tar_paths=args.tar_paths,
            output_root=args.output_root,
            sample_prefix=args.sample_prefix,
            organism=args.organism,
            extract_raw=not args.no_extract,
            mode=args.mode,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Adapted ascidian data: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- adapt-ometiff ---
    elif args.command == "adapt-ometiff":
        result = adapt_ometiff(
            input_root=args.input_root,
            output_root=args.output_root,
            sample_id=args.sample_id,
            organism=args.organism,
            mode=args.mode,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Adapted OME-TIFF dataset: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- adapt-zarr ---
    elif args.command == "adapt-zarr":
        result = adapt_multichannel_zarr(
            input_root=args.input_root,
            output_root=args.output_root,
            sample_id=args.sample_id,
            organism=args.organism,
            overwrite=args.overwrite,
        )
        out = args.manifest_out or args.output_root / "dataset_manifest.json"
        result.manifest.save_json(out)
        print(f"Adapted Zarr dataset: copied={result.copied}, linked={result.linked}, skipped={result.skipped}")
        print(f"Wrote manifest: {out}")

    # --- run-m2ngan ---
    elif args.command == "run-m2ngan":
        from m2ngan.cli import run_from_args

        raise SystemExit(run_from_args(args))

    # --- run-segmentation ---
    elif args.command == "run-segmentation":
        result = run_segmentation_step(
            repo_root=args.repo_root,
            cfg=args.cfg,
            gpu=args.gpu,
            python_bin=args.python_bin,
            dry_run=args.dry_run,
        )
        print(result.command_string)
        raise SystemExit(result.returncode)

    # --- run-identity-map ---
    elif args.command == "run-identity-map":
        result = run_identity_mapping_step(
            repo_root=args.repo_root,
            embryo_names=args.embryo_names,
            segmented_root_path=args.segmented_root_path,
            annotated_root_path=args.annotated_root_path,
            name_dictionary_path=args.name_dictionary_path,
            cell_fate_dictionary=args.cell_fate_dictionary,
            output_saving_path=args.output_saving_path,
            python_bin=args.python_bin,
            dry_run=args.dry_run,
        )
        print(result.command_string)
        raise SystemExit(result.returncode)

    # --- run-morphology ---
    elif args.command == "run-morphology":
        result = run_morphology_step(
            repo_root=args.repo_root,
            embryo_names=args.embryo_names,
            cell_identity_assigned_path=args.cell_identity_assigned_path,
            annotated_root_path=args.annotated_root_path,
            name_dictionary_path=args.name_dictionary_path,
            stat_path=args.stat_path,
            python_bin=args.python_bin,
            dry_run=args.dry_run,
        )
        print(result.command_string)
        raise SystemExit(result.returncode)

    # --- quantify ---
    elif args.command == "quantify":
        manifest = DatasetManifest.load_json(args.manifest)
        count = quantify_manifest(manifest, args.out, compute_surface=args.compute_surface)
        print(f"Wrote measurements: {args.out}")
        print(f"Rows: {count}")

    # --- summarize ---
    elif args.command == "summarize":
        manifest = DatasetManifest.load_json(args.manifest)
        count = summarize_quantification(manifest, args.out_dir, group_by=args.group_by)
        print(f"Wrote summary to: {args.out_dir}")
        print(f"Groups: {count}")

    # --- compare-channels ---
    elif args.command == "compare-channels":
        manifest = DatasetManifest.load_json(args.manifest)
        count = compare_channels(
            manifest,
            args.out,
            channel_a=args.channel_a,
            channel_b=args.channel_b,
        )
        print(f"Wrote channel comparison: {args.out}")
        print(f"Matched cells: {count}")

    # --- centroid-tracks ---
    elif args.command == "centroid-tracks":
        manifest = DatasetManifest.load_json(args.manifest)
        count = write_centroid_tracks(manifest, args.out)
        print(f"Wrote centroid table: {args.out}")
        print(f"Rows: {count}")

    # --- benchmark-segmentation ---
    elif args.command == "benchmark-segmentation":
        manifest = DatasetManifest.load_json(args.manifest)
        voxel_size = tuple(args.voxel_size) if args.voxel_size else None
        count = benchmark_manifest(
            manifest,
            args.out,
            prediction_channel=args.prediction_channel,
            gt_key=args.gt_key,
            metrics=args.metrics,
            voxel_size=voxel_size,
        )
        print(f"Wrote benchmark metrics: {args.out}")
        print(f"Rows: {count}")

    # --- compare-benchmarks ---
    elif args.command == "compare-benchmarks":
        if len(args.method_csvs) != len(args.method_names):
            raise SystemExit("Number of --method-csvs must match number of --method-names")

        csv_map = {name: path for name, path in zip(args.method_names, args.method_csvs)}
        method_metrics = load_benchmarks_from_csv(csv_map, metric_column=args.metric)
        if not method_metrics:
            raise SystemExit("No valid benchmark data found in CSVs")

        reference = args.reference or max(method_metrics.keys(),
                                           key=lambda n: np.mean(method_metrics[n]))

        comparison = aggregate_method_comparison(
            method_metrics,
            reference_method=reference,
            test=args.test,
            alpha=args.alpha,
        )

        args.out_dir.mkdir(parents=True, exist_ok=True)

        # Write summary JSON
        write_comparison_json(comparison, args.out_dir / "comparison.json")

        # Print summary
        print(f"\nMethod Comparison ({args.metric}, {args.test} test, alpha={args.alpha})")
        print("-" * 60)
        for name, stats in comparison["summary"].items():
            marker = " *** BEST ***" if name == comparison["best_method"] else ""
            print(f"  {name}: mean={stats['mean']:.4f}, std={stats['std']:.4f}, "
                  f"n={stats['n']}{marker}")

        # Generate LaTeX table
        latex = generate_latex_table(
            method_metrics,
            reference_method=reference,
            metric_name=args.metric.capitalize(),
            caption=f"Comparison of {args.metric} across methods.",
            label=f"tab:{args.metric}_comparison",
        )
        (args.out_dir / "comparison_table.tex").write_text(latex, encoding="utf-8")
        print(f"\nWrote LaTeX table: {args.out_dir / 'comparison_table.tex'}")

        # Generate plot
        plot_benchmark_comparison(
            method_metrics,
            args.out_dir / "comparison_plot.png",
            metric_name=args.metric.capitalize(),
            title=f"Method Comparison: {args.metric.capitalize()}",
        )
        print(f"Wrote plot: {args.out_dir / 'comparison_plot.png'}")

    # --- stats-test ---
    elif args.command == "stats-test":
        if args.test == "wilcoxon":
            result = wilcoxon_test(args.values_a, args.values_b, alpha=args.alpha)
        else:
            result = paired_ttest(args.values_a, args.values_b, alpha=args.alpha)

        import numpy as np
        print(f"\n{result.test_name}: {args.name_a} vs {args.name_b}")
        print(f"  Statistic: {result.statistic:.6f}")
        print(f"  p-value:   {result.p_value:.6f}")
        print(f"  Significant (p < {args.alpha}): {result.significant}")
        print(f"  Effect size: {result.effect_size:.4f} ({result.effect_size_name})" if result.effect_size is not None else "")
        print(f"  n (pairs): {result.n_samples}")

    # --- validate-manifest ---
    elif args.command == "validate-manifest":
        manifest = DatasetManifest.load_json(args.manifest)
        errors = manifest.validate()
        if errors:
            print(f"Validation failed with {len(errors)} errors:")
            for err in errors:
                print(f"  - {err}")
            raise SystemExit(1)
        else:
            print(f"Manifest is valid: {args.manifest}")
            print(f"  Samples: {len(manifest.samples)}")
            print(f"  Timepoints: {manifest.total_timepoints()}")


if __name__ == "__main__":
    main()
