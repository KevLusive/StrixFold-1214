"""Run from this repository: python3 -m unittest -v test_config."""
import subprocess
import unittest
from make_config import render


class Profiles(unittest.TestCase):
    def test_profile_pairs(self):
        for name, expected in [('baseline', '0000'), ('conservative', '0111'), ('combined', '1111'),
                               ('calibrated', '1111'), ('k9', '1111'), ('k10', '1111')]:
            with self.subTest(profile=name):
                result = subprocess.run(['python3', 'make_config.py', '--help'], capture_output=True, text=True, check=True)
                self.assertIn(name, result.stdout)
                template = '\n'.join(k + '=' for k in (
                    'MASTER_IP TP_STRIPE DEPLOY_DIR BUNDLE BUNDLE_SHA256 ENGRAM_DIR DS_KIT RUN_ROOT VERIFY_REPORT '
                    'SERVE_HOST SERVE_PORT BENCH CONTEXT POOL STREAMS PARALLEL PROMPT_CACHE_GIB DRAFTS '
                    'DRAFT_BYPASS_AT FILL_CUT_IN L2_PREFETCH COLL_STRIPE_MIB MODALITIES IMAGE_ROWS_CACHE_MIB '
                    'VISION_DIR VISION_BIAS_SHA256 MAX_IMAGE_TOKENS PEAK_GIB WRAP0 WRAP1 '
                    'ROUND_MS DRAFT_MS FROZEN_TIMING HC_INLINE CHUNK_ROWS COLL_SLOT_KIB').split())
                config = render(template, 'f'*40, 'a'*64, 'b'*64, '192.0.2.1', '198.51.100.1', profile=name)
                subprocess.run(['bash', '-n'], input=config, text=True, check=True)
                self.assertIn('SERVE_HOST=127.0.0.1', config)
                self.assertIn('VERIFY_REPORT=1', config)
                values = dict(line.split('=', 1) for line in config.splitlines())
                self.assertEqual(values['COLL_SLOT_KIB'], '40960' if name == 'k10' else '')
                if name in ('k9', 'k10'):
                    self.assertEqual(values['CHUNK_ROWS'], '4096')
                    self.assertIn('LOCAL_GUARD_TAIL=1 LOCAL_SF_TAIL=128 ', values['WRAP0'])
                    self.assertNotIn('LOCAL_SF_TAIL', values['WRAP1'])
                else:
                    self.assertIn('LOCAL_SF_TAIL=256 ', values['WRAP0'])
                if name in ('calibrated', 'k9', 'k10'):
                    self.assertEqual(values['FROZEN_TIMING'], '1')
                    self.assertEqual(values['DRAFT_MS'], '0')
                    self.assertEqual(values['HC_INLINE'], '0')
                    costs = list(map(float, values['ROUND_MS'].split(',')))
                    self.assertEqual(len(costs), 16)
                    self.assertEqual(costs[:6], [35.16, 42.23, 46.84, 51.77, 56.05, 59.03])
                else:
                    self.assertEqual(values['FROZEN_TIMING'], '')
                    self.assertEqual(values['ROUND_MS'], '')
                for line in config.splitlines():
                    if line.startswith('WRAP'):
                        for key, bit in zip(('EXL3_PF_K5', 'ROW_SPLIT', 'ENG_STRIPE', 'FP16_PEER'), expected):
                            self.assertIn('TF_DS_' + key + '=' + bit + ' ', line)


if __name__ == '__main__':
    unittest.main()
