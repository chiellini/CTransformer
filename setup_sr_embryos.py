#!/usr/bin/env python3
"""
Setup script for SREmbryos dataset.

This script creates the correct directory structure for running segmentation
on SREmbryos data.

- RawMemb: Copy SR super-resolution files (*_rawMemb_sr_x4.nii.gz) as *_rawMemb.nii.gz
- RawNuc: Create symlinks from RunningDataset (*_rawNuc.nii.gz)

Using actual copies for RawMemb to avoid zlib decompression issues with symlinks.
"""

import os
import shutil
from pathlib import Path

# Configuration
SR_EMBRYOS_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/SREmbryos")
RUNNING_DATASET_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/RunningDataset")

EMBRYO_NAMES = ["170704plc1p1", "170614plc1p1"]

def setup_embryo(embryo_name: str):
    """Setup directory structure for one embryo."""
    print(f"\n=== Setting up {embryo_name} ===")
    
    sr_embryo_dir = SR_EMBRYOS_ROOT / embryo_name
    
    # Create output directories
    raw_memb_dir = sr_embryo_dir / "RawMemb"
    raw_nuc_dir = sr_embryo_dir / "RawNuc"
    
    raw_memb_dir.mkdir(parents=True, exist_ok=True)
    raw_nuc_dir.mkdir(parents=True, exist_ok=True)
    
    # Process RawMemb files (COPY SR files to avoid symlink issues)
    # 170614plc1p1_001_rawMemb_sr_x4.nii.gz -> 170614plc1p1_001_rawMemb.nii.gz
    sr_memb_files = sorted(sr_embryo_dir.glob("*_rawMemb_sr_x4.nii.gz"))
    print(f"Found {len(sr_memb_files)} SR membrane files in {sr_embryo_dir}")
    
    memb_created = 0
    for sr_file in sr_memb_files:
        # Parse: 170614plc1p1_001_rawMemb_sr_x4.nii.gz -> 170614plc1p1_001_rawMemb.nii.gz
        parts = sr_file.name.split("_")
        embryo_name_from_file = parts[0]
        tp = parts[1]
        
        target_name = f"{embryo_name_from_file}_{tp}_rawMemb.nii.gz"
        target_path = raw_memb_dir / target_name
        
        # Copy file (not symlink) to avoid zlib issues with multiprocessing
        if target_path.exists() or target_path.is_symlink():
            target_path.unlink()
        
        shutil.copy2(sr_file, target_path)
        memb_created += 1
    
    print(f"✓ Copied {memb_created} RawMemb files to {raw_memb_dir}")
    
    # Process RawNuc files (create symlinks from RunningDataset)
    running_embryo_dir = RUNNING_DATASET_ROOT / embryo_name
    if running_embryo_dir.exists():
        running_raw_nuc_dir = running_embryo_dir / "RawNuc"
        if running_raw_nuc_dir.exists():
            nuc_files = sorted(running_raw_nuc_dir.glob("*_rawNuc.nii.gz"))
            print(f"Found {len(nuc_files)} RawNuc files in RunningDataset")
            
            nuc_created = 0
            for nuc_file in nuc_files:
                target_path = raw_nuc_dir / nuc_file.name
                if target_path.exists() or target_path.is_symlink():
                    target_path.unlink()
                os.symlink(nuc_file.resolve(), target_path)
                nuc_created += 1
            
            print(f"✓ Created {nuc_created} RawNuc symlinks in {raw_nuc_dir}")
        else:
            print(f"⚠ WARNING: No RawNuc directory in {running_embryo_dir}")
    else:
        print(f"⚠ WARNING: RunningDataset embryo directory not found: {running_embryo_dir}")
    
    # Summary
    memb_files = list(raw_memb_dir.glob("*_rawMemb.nii.gz"))
    nuc_files = list(raw_nuc_dir.glob("*_rawNuc.nii.gz"))
    print(f"\n📊 Summary for {embryo_name}:")
    print(f"  RawMemb files (SR, copied): {len(memb_files)}")
    print(f"  RawNuc files (symlinked): {len(nuc_files)}")
    
    # Calculate disk usage for RawMemb
    total_size = sum(f.stat().st_size for f in raw_memb_dir.glob("*.nii.gz"))
    print(f"  RawMemb total size: {total_size / 1024 / 1024 / 1024:.2f} GB")


def main():
    print("=" * 60)
    print("SREmbryos Setup Script")
    print("=" * 60)
    print(f"SREmbryos root: {SR_EMBRYOS_ROOT}")
    print(f"RunningDataset root: {RUNNING_DATASET_ROOT}")
    print(f"Embryos to setup: {EMBRYO_NAMES}")
    print("\n⚠ Note: RawMemb files will be COPIED (not symlinked) to avoid")
    print("  zlib decompression issues with multiprocessing DataLoader.")
    
    for embryo in EMBRYO_NAMES:
        setup_embryo(embryo)
    
    print("\n" + "=" * 60)
    print("✅ Setup complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
