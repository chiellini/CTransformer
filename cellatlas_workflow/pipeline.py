"""Generic command wrappers for the existing CellAtlas scripts."""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CommandResult:
    command: list[str]
    returncode: int

    @property
    def command_string(self) -> str:
        return " ".join(shlex.quote(str(part)) for part in self.command)


def run_command(command: list[str], cwd: Path, dry_run: bool = False) -> CommandResult:
    if dry_run:
        print("[DRY-RUN]", " ".join(shlex.quote(str(part)) for part in command))
        return CommandResult(command=command, returncode=0)
    completed = subprocess.run(command, cwd=str(cwd), check=False)
    return CommandResult(command=command, returncode=completed.returncode)


def run_segmentation_step(
    repo_root: Path,
    cfg: Path,
    gpu: str = "0",
    python_bin: str = "python",
    dry_run: bool = False,
) -> CommandResult:
    command = [python_bin, str(repo_root / "3_run_segmentation.py"), "-cfg", str(cfg), "-gpu", gpu]
    return run_command(command, cwd=repo_root, dry_run=dry_run)


def run_identity_mapping_step(
    repo_root: Path,
    embryo_names: str,
    segmented_root_path: Path,
    annotated_root_path: Path,
    name_dictionary_path: Path,
    cell_fate_dictionary: Path,
    output_saving_path: Path,
    python_bin: str = "python",
    dry_run: bool = False,
) -> CommandResult:
    command = [
        python_bin,
        str(repo_root / "6_build_cell_shape_map.py"),
        "--embryo_names",
        embryo_names,
        "--segmented_root_path",
        str(segmented_root_path),
        "--annotated_root_path",
        str(annotated_root_path),
        "--name_dictionary_path",
        str(name_dictionary_path),
        "--cell_fate_dictionary",
        str(cell_fate_dictionary),
        "--output_saving_path",
        str(output_saving_path),
    ]
    return run_command(command, cwd=repo_root, dry_run=dry_run)


def run_morphology_step(
    repo_root: Path,
    embryo_names: str,
    cell_identity_assigned_path: Path,
    annotated_root_path: Path,
    name_dictionary_path: Path,
    stat_path: Optional[Path] = None,
    python_bin: str = "python",
    dry_run: bool = False,
) -> CommandResult:
    command = [
        python_bin,
        str(repo_root / "7_cell_morphological_analysis.py"),
        "--embryo_names",
        embryo_names,
        "--cell_identity_assigned_path",
        str(cell_identity_assigned_path),
        "--annotated_root_path",
        str(annotated_root_path),
        "--name_dictionary_path",
        str(name_dictionary_path),
    ]
    if stat_path is not None:
        command.extend(["--stat_path", str(stat_path)])
    return run_command(command, cwd=repo_root, dry_run=dry_run)

