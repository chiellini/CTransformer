"""Command line interface for m2nGAN workflows inside CellAtlas."""

from __future__ import annotations

import argparse
from pathlib import Path

from .inference import M2NGANSettings, default_checkpoint


def _add_inference_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint())
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device such as auto, cpu, cuda:2. Auto prefers physical GPU 2 when visible.",
    )
    parser.add_argument("--patch-size", type=int, nargs=3, default=(128, 128, 64), metavar=("X", "Y", "Z"))
    parser.add_argument("--stride", type=int, nargs=3, default=(32, 32, 32), metavar=("X", "Y", "Z"))
    parser.add_argument("--patch-batch-size", type=int, default=1)
    parser.add_argument("--resample", action="store_true")
    parser.add_argument(
        "--resolution",
        type=float,
        nargs=3,
        default=(0.45, 0.45, 0.45),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--show-patch-progress", action="store_true")


def add_subcommands(parser: argparse.ArgumentParser) -> None:
    modes = parser.add_subparsers(dest="m2ngan_mode", required=True)

    raw = modes.add_parser("rawmemb", help="Generate canonical RawNuc volumes from RawMemb.")
    raw.add_argument("--input-root", type=Path, required=True)
    raw.add_argument("--output-root", type=Path, required=True)
    raw.add_argument("--embryo", action="append", help="Embryo name; may be repeated. Default: scan all.")
    raw.add_argument("--limit", type=int, default=None)
    raw.add_argument("--force", action="store_true")
    raw.add_argument("--rawmemb-mode", choices=("symlink", "copy", "none"), default="symlink")
    _add_inference_arguments(raw)

    segcell = modes.add_parser("segcell", help="Generate RawNuc volumes from CellAtlas SegCell volumes.")
    segcell.add_argument("--source-root", type=Path, required=True)
    segcell.add_argument("--embryo", action="append", help="Embryo name; may be repeated. Default: scan all.")
    segcell.add_argument("--limit", type=int, default=None)
    segcell.add_argument("--input-dir-name", default="_m2nGAN_inputs")
    segcell.add_argument("--output-dir-name", default="RawNuc_m2nGAN")
    segcell.add_argument("--postprocess-dir-name", default="RawNuc_m2nGAN_prediction")
    segcell.add_argument("--force-input", action="store_true")
    segcell.add_argument("--force-output", action="store_true")
    segcell.add_argument("--force-postprocess", action="store_true")
    segcell.add_argument("--skip-postprocess", action="store_true")
    segcell.add_argument("--postprocess-only", action="store_true")
    segcell.add_argument("--postprocess-sigma", type=float, default=0.0)
    _add_inference_arguments(segcell)


def _settings_from_args(args: argparse.Namespace) -> M2NGANSettings:
    return M2NGANSettings(
        checkpoint=args.checkpoint,
        device=args.device,
        patch_size=tuple(args.patch_size),
        stride=tuple(args.stride),
        batch_size=args.patch_batch_size,
        resample=args.resample,
        resolution=tuple(args.resolution),
    )


def run_from_args(args: argparse.Namespace) -> int:
    from .workflows import run_rawmemb_workflow, run_segcell_workflow

    settings = _settings_from_args(args)
    if args.m2ngan_mode == "rawmemb":
        summary = run_rawmemb_workflow(
            input_root=args.input_root,
            output_root=args.output_root,
            settings=settings,
            embryos=args.embryo,
            limit=args.limit,
            force=args.force,
            rawmemb_mode=args.rawmemb_mode,
            show_patch_progress=args.show_patch_progress,
        )
    elif args.m2ngan_mode == "segcell":
        summary = run_segcell_workflow(
            source_root=args.source_root,
            settings=settings,
            embryos=args.embryo,
            limit=args.limit,
            input_dir_name=args.input_dir_name,
            output_dir_name=args.output_dir_name,
            postprocess_dir_name=args.postprocess_dir_name,
            force_input=args.force_input,
            force_output=args.force_output,
            force_postprocess=args.force_postprocess,
            skip_postprocess=args.skip_postprocess,
            postprocess_only=args.postprocess_only,
            postprocess_sigma=args.postprocess_sigma,
            show_patch_progress=args.show_patch_progress,
        )
    else:
        raise ValueError(f"Unsupported m2nGAN mode: {args.m2ngan_mode}")

    print("m2nGAN workflow complete")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m m2ngan.cli")
    add_subcommands(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_from_args(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
