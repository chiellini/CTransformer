#!/usr/bin/env python3
"""Test loading files to identify corrupted ones."""

import os
from pathlib import Path
import nibabel as nib

SR_EMBRYOS_ROOT = Path("/home/cimda/Documents/zelinli_code/CellAtlas/DataSource/SREmbryos")
EMBRYO_NAMES = ["170704plc1p1", "170614plc1p1"]

for embryo_name in EMBRYO_NAMES:
    embryo_dir = SR_EMBRYOS_ROOT / embryo_name / "RawMemb"
    print(f"\n=== Testing {embryo_name} ===")
    
    if not embryo_dir.exists():
        print(f"Directory not found: {embryo_dir}")
        continue
    
    memb_files = sorted(embryo_dir.glob("*_rawMemb.nii.gz"))
    print(f"Found {len(memb_files)} files")
    
    corrupted = []
    for i, f in enumerate(memb_files):
        try:
            nib.load(f)
            if (i + 1) % 50 == 0:
                print(f"  ✓ Tested {i+1}/{len(memb_files)} files...")
        except Exception as e:
            print(f"  ✗ CORRUPTED: {f.name}")
            print(f"    Error: {e}")
            corrupted.append(f)
    
    print(f"\nSummary for {embryo_name}:")
    print(f"  Total files: {len(memb_files)}")
    print(f"  Corrupted files: {len(corrupted)}")
    if corrupted:
        print(f"  Corrupted list:")
        for f in corrupted:
            print(f"    - {f.name}")
