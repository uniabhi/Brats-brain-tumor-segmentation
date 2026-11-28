import csv
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

HAS_ONNX = importlib.util.find_spec('onnxruntime') is not None
if HAS_ONNX:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
    from evaluate_cohort import EXPERIMENTS, REGIONS, index_members, select_cases


@unittest.skipUnless(HAS_ONNX, 'ONNX Runtime is required for cohort evaluation')
class CohortSelectionTests(unittest.TestCase):
    def test_membership_requires_all_models_and_excludes_prior_smoke_case(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            for model_id in EXPERIMENTS:
                with (directory / f'{model_id}_patient_results.csv').open('w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['patient_id', 'region', 'dice'])
                    for case in ('previous', 'shared-b', 'shared-a', 'incomplete'):
                        regions = REGIONS
                        if model_id == 'attunet_flair' and case == 'incomplete':
                            regions = ('WT',)
                        writer.writerows((case, region, 0.5) for region in regions)

            selected, protocol = select_cases(directory, 2, 42)
            self.assertEqual(set(selected), {'shared-a', 'shared-b'})
            self.assertEqual(select_cases(directory, 2, 42)[0], selected)
            self.assertEqual(protocol['shared_test_cases'], 3)
            self.assertTrue(protocol['prior_smoke_case_excluded'])
            with self.assertRaisesRegex(ValueError, '2 are eligible'):
                select_cases(directory, 3, 42)

    def test_archive_requires_exactly_one_scan_per_role(self):
        with ZipFile(io.BytesIO(), 'w') as archive:
            for role in ('flair', 't1ce', 'seg'):
                archive.writestr(f'study/one/one_{role}.nii.gz', b'fixture')
            archive.writestr('study/two/two_flair.nii', b'fixture')
            self.assertEqual(set(index_members(archive, ['one'])['one']), {'flair', 't1ce', 'seg'})
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                index_members(archive, ['two'])
            archive.writestr('duplicate/one_flair.nii', b'fixture')
            with self.assertRaisesRegex(ValueError, 'Multiple archive matches'):
                index_members(archive, ['one'])
