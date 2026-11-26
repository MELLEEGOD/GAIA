"""Public-data conversion and scoring contracts with local fixtures only."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import prepare_public_datasets as prep
from benchmarks import eval_formal_suite as evaluation


class PublicDatasetTest(unittest.TestCase):
    def test_seeded_selection_and_split_provenance(self):
        rows = [dict(question=f'{i}+1?', answer=f'work #### {i + 1}') for i in range(120)]
        selected, indices = prep.seeded_slice(rows, 24)
        self.assertEqual((selected, indices), prep.seeded_slice(rows, 24))
        self.assertEqual(len(set(indices)), 24)
        self.assertNotEqual(indices, prep.seeded_slice(rows, 24, 43)[1])
        case = prep.convert_case('gsm8k', selected[0], indices[0], 'train')
        self.assertEqual(case['source']['split'], 'train')
        self.assertTrue(evaluation.score_case('gsm8k', selected[0]['answer'], case)['passed'])
        with self.assertRaises(ValueError):
            prep.seeded_slice(rows, 121)

    def test_public_jsonl_formats_load_without_network(self):
        with tempfile.TemporaryDirectory() as directory, patch('urllib.request.urlopen', side_effect=AssertionError('network')):
            raw = dict(prompt='def double(x):\n', entry_point='double', test='def check(candidate):\n assert candidate(3) == 6', task_id='HumanEval/mock')
            human = prep.convert_case('humaneval', raw, 0, 'test')
            instruction = prep.convert_case('ifeval', dict(key=1, prompt='Use two words.',
                instruction_id_list=['length_constraints:number_words'], kwargs=[dict(num_words=2, relation='at least', unused=None)]), 0, 'train')
            self.assertNotIn('unused', instruction['kwargs'][0])
            for name, rows in [('humaneval', [human]), ('ifeval', [instruction]), ('tools', prep.tool_cases())]:
                (Path(directory) / (name + '.jsonl')).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            cases = evaluation.load_cases(['humaneval', 'ifeval', 'tools'], directory)
            self.assertEqual(cases['humaneval'][0]['code_prompt'], raw['prompt'])
            self.assertEqual(len(cases['tools']), 50)
            self.assertTrue(evaluation.score_case('humaneval', '    return x * 2', human)['passed'])

    def test_tool_modes_nested_enums_required_fields_and_abstention(self):
        for row in prep.tool_cases():
            expected = row['expected']
            response = json.dumps(expected) if expected is not None else row['expected_content']
            self.assertTrue(evaluation.score_case('tools', response, row)['passed'], row)
            self.assertFalse(evaluation.score_case('tools', '{}', row)['passed'])
            if expected is not None:
                invalid = json.loads(response)
                fields = invalid['arguments'] if 'tools' in row else invalid
                del fields[next(iter(fields))]
                self.assertFalse(evaluation.score_case('tools', json.dumps(invalid), row)['passed'])
                if 'record' in (expected.get('arguments', expected)):
                    invalid = json.loads(response)
                    invalid.get('arguments', invalid)['record']['priority'] = 'urgent'
                    self.assertFalse(evaluation.score_case('tools', json.dumps(invalid), row)['schema_valid'])
        self.assertEqual(len({row['source']['schema_family'] for row in prep.tool_cases()}), 4)
        row = prep.tool_cases()[3]
        wrong = dict(row['expected'], name='archive')
        self.assertFalse(evaluation.score_case('tools', json.dumps(wrong), row)['passed'])

    def test_real_ifeval_dispatch_and_instruction_weighting(self):
        row = dict(prompt='Example', instruction_id_list=['a', 'b'], kwargs=[{}, {}])
        with patch('benchmarks.public_ifeval.strict_checks', return_value=[True, False]) as verify:
            result = evaluation.score_case('ifeval', 'response', row)
            verify.assert_called_once_with('response', row)
        self.assertEqual(result, dict(passed=False, instruction_passes=1, instructions=2))
        rows = [evaluation.row_result('ifeval', dict(id='fixture', ring=0, prompt='x',
            constraints=[dict(type='words', exact=1)]), 'one')]
        summary = evaluation.summarize(rows)['suites']['ifeval']
        self.assertEqual(summary['strict_instruction_accuracy'], 1)
        second = dict(rows[0], scores=dict(passed=False, instruction_passes=1, instructions=2))
        summary = evaluation.summarize(rows + [second])['suites']['ifeval']
        self.assertEqual(summary['strict_prompt_accuracy'], .5)
        self.assertAlmostEqual(summary['strict_instruction_accuracy'], 2 / 3)

    def test_tool_abstention_and_requested_content_score_independently(self):
        case = prep.tool_cases()[4]
        result = evaluation.score_case('tools', 'Hi.', case)
        self.assertFalse(result['passed'])
        self.assertTrue(result['function_correct'])
        self.assertTrue(result['abstention_correct'])
        self.assertNotIn('schema_valid', result)
        for text in ('', '<tool_call>{}</tool_call>', '{"name":"store","arguments":{}}'):
            self.assertFalse(evaluation.score_case('tools', text, case)['abstention_correct'])

    def test_offline_missing_sources_fail_without_network(self):
        with tempfile.TemporaryDirectory() as directory, patch('benchmarks.prepare_public_datasets.urlopen', side_effect=AssertionError('network')):
            with self.assertRaises(FileNotFoundError):
                prep.prepare(Path(directory), offline=True)

    def test_dev_only_rejects_public_test_and_ifeval_train(self):
        # IFEval calls its evaluation split "train"; the name alone is insufficient.
        for dataset, split in [('openai/gsm8k', 'test'), ('google/IFEval', 'train'), ('openai/openai_humaneval', 'test')]:
            with tempfile.TemporaryDirectory() as directory:
                row = dict(prompt='1+1?', answer='2', source=dict(dataset=dataset, split=split))
                (Path(directory) / 'gsm8k.jsonl').write_text(json.dumps(row), encoding='utf-8')
                with self.assertRaises(SystemExit):
                    evaluation.main(['--mock', '--dev-only', '--suites', 'gsm8k', '--dataset-dir', directory])


if __name__ == '__main__':
    unittest.main()
