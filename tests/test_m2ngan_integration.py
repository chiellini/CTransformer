from __future__ import annotations

import ast
import importlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import nibabel as nib
import numpy as np
import SimpleITK as sitk
import tifffile

from m2ngan.image import image_to_xyz, xyz_to_image
from m2ngan.inference import M2NGANSettings, axis_starts, patch_coordinates
from m2ngan.tools.export_acetree_tifs import export_one, source_index_for_page
from m2ngan.tools.rewrap_acetree_tifs import rewrap_one
from m2ngan.tools.tiff_compat import EXPECTED_TIFFFILE_VERSION, require_tifffile_version
from m2ngan.utils.niigz3d_to_tiff2d import seperate_3dniigz_to_2dtif
from m2ngan.workflows import (
    embryo_timepoint,
    expected_input_path,
    expected_output_path,
    run_rawmemb_workflow,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
M2NGAN_ROOT = REPOSITORY_ROOT / "m2ngan"


class MergedSourceTreeTests(unittest.TestCase):
    def test_single_source_tree_layout(self):
        self.assertFalse((REPOSITORY_ROOT / "m2nCGAN").exists())
        self.assertFalse((M2NGAN_ROOT / "legacy").exists())

        required = [
            "tools/export_acetree_tifs.py",
            "tools/rewrap_acetree_tifs.py",
            "tools/cd_to_segnuc.py",
            "tools/tiff_compat.py",
            "utils/data_io.py",
            "utils/niigz3d_to_tiff2d.py",
            "Utils/data_io.py",
            "Utils/niigz3d_to_tiff2d.py",
            "export_acetree_tifs.py",
            "rewrap_acetree_tifs.py",
            "cd_to_segnuc.py",
            "3dniigz_to_2dtif.py",
            "calculate_cellular_expression.py",
            "check_loader_patches.py",
            "generate_lineage_tree_files.py",
            "generate_plot_pseudo_nuc.py",
            "organize_folder_structure.py",
            "plot_lineage_tree_and_reproducibility.py",
            "plot_quantitative_fitures.py",
            "process_for_m2nGAN.py",
            "resize_m2nGAN_results.py",
            "Utils/data_structure.py",
            "Utils/dataset.py",
            "Utils/nuc_preprocess.py",
            "Utils/preprocess_lib.py",
        ]
        missing = [path for path in required if not (M2NGAN_ROOT / path).is_file()]
        self.assertEqual(missing, [])

    def test_top_level_tool_scripts_are_thin_wrappers(self):
        for relative, marker in (
            ("export_acetree_tifs.py", "m2ngan.tools.export_acetree_tifs"),
            ("rewrap_acetree_tifs.py", "m2ngan.tools.rewrap_acetree_tifs"),
            ("cd_to_segnuc.py", "m2ngan.tools.cd_to_segnuc"),
            ("Utils/niigz3d_to_tiff2d.py", "m2ngan.utils.niigz3d_to_tiff2d"),
            ("Utils/data_io.py", "m2ngan.utils.data_io"),
            ("Utils/utils.py", "m2ngan.utils.utils"),
        ):
            text = (M2NGAN_ROOT / relative).read_text(encoding="utf-8")
            self.assertIn(marker, text, msg=relative)
            # Guard against accidental reintroduction of full duplicate bodies.
            self.assertLess(len(text.splitlines()), 80, msg=relative)

    def test_canonical_export_module_is_tools_not_top_level_duplicate(self):
        tools_path = M2NGAN_ROOT / "tools" / "export_acetree_tifs.py"
        top_path = M2NGAN_ROOT / "export_acetree_tifs.py"
        tools_tree = ast.parse(tools_path.read_text(encoding="utf-8"))
        top_tree = ast.parse(top_path.read_text(encoding="utf-8"))
        tools_funcs = {node.name for node in tools_tree.body if isinstance(node, ast.FunctionDef)}
        top_funcs = {node.name for node in top_tree.body if isinstance(node, ast.FunctionDef)}
        self.assertIn("export_one", tools_funcs)
        self.assertIn("source_index_for_page", tools_funcs)
        self.assertNotIn("export_one", top_funcs)


class SlidingWindowTests(unittest.TestCase):
    def test_axis_starts_include_final_patch_without_duplicates(self):
        self.assertEqual(axis_starts(8, 8, 4), [0])
        self.assertEqual(axis_starts(17, 8, 4), [0, 4, 8, 9])

    def test_patch_coordinates_cover_entire_volume(self):
        shape = (17, 18, 9)
        coverage = np.zeros(shape, dtype=np.uint8)
        for coordinate in patch_coordinates(shape, (8, 8, 4), (5, 5, 3)):
            coverage[coordinate] += 1
        self.assertTrue(np.all(coverage > 0))


class ImageConversionTests(unittest.TestCase):
    def test_xyz_round_trip_preserves_shape_and_metadata(self):
        source = sitk.GetImageFromArray(np.arange(5 * 7 * 9, dtype=np.float32).reshape(5, 7, 9))
        source.SetSpacing((0.8, 0.9, 1.2))
        source.SetOrigin((1.0, 2.0, 3.0))
        converted = xyz_to_image(image_to_xyz(source), source)
        self.assertEqual(converted.GetSize(), source.GetSize())
        self.assertEqual(converted.GetSpacing(), source.GetSpacing())
        self.assertEqual(converted.GetOrigin(), source.GetOrigin())
        np.testing.assert_array_equal(sitk.GetArrayFromImage(converted), sitk.GetArrayFromImage(source))


class WorkflowPathTests(unittest.TestCase):
    def test_segcell_paths_follow_cellatlas_naming(self):
        source = Path("/tmp/output/embryoA/SegCell/embryoA_007_segCell.nii.gz")
        self.assertEqual(embryo_timepoint(source), ("embryoA", "007"))
        self.assertEqual(
            expected_input_path(source, "_m2nGAN_inputs"),
            Path("/tmp/output/embryoA/_m2nGAN_inputs/embryoA_007_pseudoRawNuc.nii"),
        )
        self.assertEqual(
            expected_output_path(source, "RawNuc_m2nGAN"),
            Path("/tmp/output/embryoA/RawNuc_m2nGAN/embryoA_007_rawNuc.nii.gz"),
        )

    def test_rawmemb_limit_applies_before_files_are_copied(self):
        class FakePredictor:
            def __init__(self, settings):
                self.settings = settings

            def predict_nifti(self, image_path, result_path, show_progress=False):
                Path(result_path).parent.mkdir(parents=True, exist_ok=True)
                Path(result_path).write_bytes(b"prediction")

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            input_root = root / "input"
            output_root = root / "output"
            rawmemb = input_root / "embryoA" / "RawMemb"
            rawmemb.mkdir(parents=True)
            (rawmemb / "embryoA_001_rawMemb.nii.gz").write_bytes(b"one")
            (rawmemb / "embryoA_002_rawMemb.nii.gz").write_bytes(b"two")

            with patch("m2ngan.workflows.M2NGANPredictor", FakePredictor):
                summary = run_rawmemb_workflow(
                    input_root,
                    output_root,
                    M2NGANSettings(checkpoint=root / "unused.pth"),
                    limit=1,
                    rawmemb_mode="copy",
                )

            self.assertEqual(summary["selected"], 1)
            self.assertEqual(len(list((output_root / "embryoA" / "RawMemb").glob("*"))), 1)
            self.assertEqual(len(list((output_root / "embryoA" / "RawNuc").glob("*"))), 1)


class AceTreeTiffTests(unittest.TestCase):
    def test_wrong_tifffile_version_is_rejected(self):
        with patch("m2ngan.tools.tiff_compat.version", return_value="2099.1.1"):
            with self.assertRaisesRegex(RuntimeError, "expected tifffile==2021.11.2"):
                require_tifffile_version()

    def test_legacy_z_slice_mapping_is_preserved(self):
        self.assertEqual(source_index_for_page(1, source_z=3, target_z=4), -1)
        self.assertEqual(source_index_for_page(4, source_z=3, target_z=4), 2)

    def test_pinned_writer_and_rewrap_format(self):
        self.assertEqual(require_tifffile_version(), EXPECTED_TIFFFILE_VERSION)
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "smokeEmb_1_rawNuc.nii.gz"
            nib.save(
                nib.Nifti1Image(np.arange(5 * 6 * 3, dtype=np.float32).reshape(5, 6, 3), np.eye(4)),
                str(source),
            )
            output_dir = root / "exported"
            status, slices = export_one((source, output_dir, "smokeEmb", 4, (8, 10, 4), 0.0, True))
            self.assertEqual((status, slices), ("written", 4))

            reference = output_dir / "smokeEmb_L1-t001-p04.tif"
            with tifffile.TiffFile(reference) as tif:
                page = tif.pages[0]
                self.assertEqual(tif.byteorder, ">")
                self.assertTrue(tif.is_imagej)
                self.assertEqual(int(page.compression), 1)
                self.assertEqual(page.bitspersample, 8)
                self.assertEqual(page.samplesperpixel, 1)
                self.assertEqual(page.shape, (8, 10))

            replacement_pixels = np.full((8, 10), 173, dtype=np.uint8)
            replacement = root / "replacement.tif"
            tifffile.imwrite(replacement, replacement_pixels)
            rewrapped = root / "rewrapped.tif"
            self.assertEqual(rewrap_one((replacement, reference, rewrapped, True)), "written")
            np.testing.assert_array_equal(tifffile.imread(rewrapped), replacement_pixels)
            with tifffile.TiffFile(rewrapped) as tif:
                self.assertEqual(tif.byteorder, ">")
                self.assertEqual(int(tif.pages[0].compression), 1)

    def test_legacy_export_module_skips_existing_slices(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "smokeEmb_001_rawNuc.nii.gz"
            nib.save(
                nib.Nifti1Image(np.arange(5 * 6 * 3, dtype=np.float32).reshape(5, 6, 3), np.eye(4)),
                str(source),
            )
            output_dir = root / "exported"
            first = seperate_3dniigz_to_2dtif((source, output_dir, (8, 10, 4)))
            self.assertEqual(first, {"source": source, "created": 4, "skipped": 0, "total": 4})

            existing = output_dir / "smokeEmb_L1-t001-p04.tif"
            existing_bytes = existing.read_bytes()
            (output_dir / "smokeEmb_L1-t001-p03.tif").unlink()
            second = seperate_3dniigz_to_2dtif((source, output_dir, (8, 10, 4)))
            self.assertEqual(second, {"source": source, "created": 1, "skipped": 3, "total": 4})
            self.assertEqual(existing.read_bytes(), existing_bytes)

    def test_utils_capital_shim_matches_lowercase_api(self):
        lowercase = importlib.import_module("m2ngan.utils.niigz3d_to_tiff2d")
        # Import path used by historical scripts that did `from Utils...`.
        # Load as a package-relative module through package path when available.
        import sys

        utils_parent = str(M2NGAN_ROOT)
        if utils_parent not in sys.path:
            sys.path.insert(0, utils_parent)
        capital = importlib.import_module("Utils.niigz3d_to_tiff2d")
        self.assertIs(capital.seperate_3dniigz_to_2dtif, lowercase.seperate_3dniigz_to_2dtif)


if __name__ == "__main__":
    unittest.main()
