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
    from evaluate_cohort import (
        EXPERIMENTS, REGIONS, index_members, restore_progress, select_cases,
        start_or_resume, write_json,
    )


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

    def test_resume_keeps_completed_pairs_and_requires_same_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            plan = {'case_ids': ['case-a'], 'threads': 2, 'onnx_sha256': {'model-a': 'original'}}
            schedule = [('case-a', 'model-a'), ('case-a', 'model-b')]
            journal = start_or_resume(directory, plan, resume=False)
            record = {'case_id': 'case-a', 'model_id': 'model-a'}
            write_json(journal / '0001.json', record)
            (journal / '.pending-crashed-write').write_text('{', encoding='utf-8')
            self.assertEqual(start_or_resume(directory, plan, resume=True), journal)
            self.assertEqual(restore_progress(journal, schedule), [record])
            with self.assertRaisesRegex(ValueError, 'same cohort'):
                start_or_resume(directory, {**plan, 'threads': 1}, resume=True)
            write_json(journal / '0002.json', record)
            with self.assertRaisesRegex(ValueError, 'cohort order'):
                restore_progress(journal, schedule)

    def test_failed_record_write_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '0001.json'
            write_json(path, {'score': 0.5})
            original = path.read_bytes()
            with self.assertRaises(ValueError):
                write_json(path, {'score': float('nan')})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
