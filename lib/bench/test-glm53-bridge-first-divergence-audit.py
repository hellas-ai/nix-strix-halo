#!/usr/bin/env python3
"""Small CPU negative checks for the read-only bridge diagnostic."""
from copy import deepcopy
import hashlib
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location('bridge_first_divergence', Path(__file__).with_name('glm53-bridge-first-divergence-audit.py'))
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


class Checks(unittest.TestCase):
    def setUp(self):
        request_hash = hashlib.sha256(b'fixed-test-rid').hexdigest()
        vector = [math.log(x) for x in (.5, .3, .2)]
        params = {'temperature': 1, 'top_p': .95, 'custom_params': {'glm53_forced_decode_ids': [0, 1]}}
        self.case = {'label': 'fixed', 'body': {'input_ids': [2, 0, 2], 'rid': 'fixed-test-rid', 'sampling_params': params},
            'expected_output_ids': [0, 1], 'expected_request_sha256': request_hash}
        self.row = {'label': 'fixed', 'input_ids': [2, 0, 2], 'output_ids': [0, 1], 'sampling_params': {k: v for k, v in params.items() if k != 'custom_params'},
            'request_sha256': request_hash, 'forced_reference': True, 'cached_tokens': 2,
            'output_logprobs': [vector[0], vector[1]],
            'output_top_logprobs': [[(v, i) for i, v in enumerate(vector)] for _ in range(2)],
            'output_vocab_logprobs': [vector[:] for _ in range(2)]}
        self.records = [{'request_sha256': request_hash, 'position': j, 'seq_len': 3 + j,
            'token_id': token, 'forward_mode': 'EXTEND' if j == 0 else 'DECODE', 'rank': 0,
            'row': 0, 'raw_batch_size': 1, 'raw_logprobs_before_forcing': True, 'unknown_fields_count': 0}
            for j, token in enumerate((0, 1))]
        self.cases = {request_hash: self.case}

    def test_valid_complete_positions(self):
        audit.validate_row(self.row, self.case, True, 3)
        result = audit.journal_index(self.records, self.cases, 0)
        self.assertEqual(len(result), 2)

    def test_nonfinite_chosen_or_vector(self):
        for value in (float('nan'), float('inf'), float('-inf')):
            row = deepcopy(self.row); row['output_logprobs'][0] = value
            with self.assertRaises(AssertionError): audit.validate_row(row, self.case, True, 3)
            row = deepcopy(self.row); row['output_vocab_logprobs'][1][2] = value
            with self.assertRaises(AssertionError): audit.validate_row(row, self.case, True, 3)

    def test_prefix_or_prescribed_ids_mismatch(self):
        for key in ('input_ids', 'output_ids'):
            row = deepcopy(self.row); row[key][0] = 1
            with self.assertRaises(AssertionError): audit.validate_row(row, self.case, True, 3)

    def test_wrong_rid_or_custom_ids(self):
        case = deepcopy(self.case); case['body']['rid'] = 'different-rid'
        with self.assertRaises(AssertionError): audit.validate_row(self.row, case, True, 3)
        case = deepcopy(self.case); case['body']['sampling_params']['custom_params']['glm53_forced_decode_ids'] = [1, 0]
        with self.assertRaises(AssertionError): audit.validate_row(self.row, case, True, 3)

    def test_vector_chosen_alignment_and_normalization(self):
        row = deepcopy(self.row); row['output_vocab_logprobs'][0].reverse()
        with self.assertRaises(AssertionError): audit.validate_row(row, self.case, True, 3)
        row = deepcopy(self.row); row['output_vocab_logprobs'][0][2] -= 1
        with self.assertRaises(AssertionError): audit.validate_row(row, self.case, True, 3)

    def test_duplicate_or_missing_position(self):
        for records in (self.records + [self.records[0]], self.records[:1]):
            with self.assertRaises(AssertionError): audit.journal_index(records, self.cases, 0)

    def test_seq_token_rank_mode_mismatch(self):
        for key, value in (('seq_len', 8), ('token_id', 2), ('rank', 3), ('forward_mode', 'DECODE'), ('row', 1), ('unknown_fields_count', 1)):
            records = deepcopy(self.records); records[0][key] = value
            with self.assertRaises(AssertionError): audit.journal_index(records, self.cases, 0)

    def test_first_divergence_is_position0(self):
        other = deepcopy(self.row); other['output_logprobs'][0] -= .1
        result = audit.compare(self.row, other, .002, lambda *args: {})
        self.assertEqual(result['first_nonzero_chosen_id_position'], 0)
        self.assertIsNone(result['first_positive_position_exceeding_unchanged_max_limit'])
        self.assertEqual(result['first_prefix_sha256'], audit.digest_ids(self.row['input_ids']))

    def test_output_cannot_modify_inputs_or_reuse_names(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(**{name: root / name for name in ('run', 'checks', 'bundle', 'source')})
            args.out = root / 'fresh.json'; audit.fresh_output(args)
            args.out.write_text('reserved')
            with self.assertRaises(AssertionError): audit.fresh_output(args)
            for name in ('run', 'checks', 'bundle', 'source'):
                args.out = getattr(args, name) / 'new.json'
                with self.assertRaises(AssertionError): audit.fresh_output(args)


if __name__ == '__main__': unittest.main()
