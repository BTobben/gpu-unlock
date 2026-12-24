"""Publish measured verdicts and hashes without including model output."""
import hashlib
import json
from pathlib import Path
import sys


def load_runs(directories):
    for directory in directories:
        for path in sorted(directory.glob('*.json')):
            hold = json.loads(path.read_bytes())
            assert hold['mode_before']==hold['mode_after']
            samples = hold['samples']
            result = {
                'model': hold['key'], 'gguf': hold['name'],
                'cuda_fusion_disabled': hold['cuda_disable_fusion']=='1',
                'error': hold['error'],
                'peak_c': max(sample[2] for sample in samples),
                'minimum_free_mib': min(sample[3] for sample in samples),
                'thermal_us': hold['counters'][1],
                'probes': {},
            }
            rows = {r['kind']:r for r in hold['rows'] if r['kind'] not in ('prime','reset')}
            assert all(row['timings']['prompt_n']+row['timings']['cache_n']==row['depth']
                       for row in hold['rows'])
            for kind, row in rows.items():
                timing = row['timings']
                result['probes'][kind] = {
                    'input_tokens': row['depth'],
                    'prompt_sha256': row['prompt_hash'],
                    'output_tokens_sha256': hashlib.sha256(json.dumps(row['tokens']).encode()).hexdigest(),
                    'cached_tokens': timing['cache_n'],
                    'output_tokens': timing['predicted_n'],
                    'stop': row['stop'],
                    'verified': row.get('verified'),
                }
            if 'write-b' in rows:
                a,b = (result['probes'][kind] for kind in ('write-a','write-b'))
                assert a['prompt_sha256']==b['prompt_sha256'] and a['cached_tokens']==b['cached_tokens']
                if b['verified']:
                    assert a['output_tokens_sha256']==b['output_tokens_sha256']
            if not hold['error']:
                assert result['peak_c']<81 and result['minimum_free_mib']>=170
                if 'cache_regression' in hold:
                    assert rows.keys()=={'write-a','write-b','json-schema'}
                    assert hold['cache_regression']['repeat_matches'] is True
                    assert hold['cache_regression']['output_tokens_sha256']==result['probes']['write-b']['output_tokens_sha256']
                    result['cache_regression'] = hold['cache_regression']
                else:
                    assert len(rows)==(4 if hold['key'] in ('bolt','flint','q4') else 1)
            yield result


if __name__ == '__main__':
    runs = list(load_runs(map(Path,sys.argv[1:])))
    assert runs
    print(json.dumps(runs, indent=2, ensure_ascii=False))
