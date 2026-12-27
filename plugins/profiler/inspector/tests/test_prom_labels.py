#!/usr/bin/env python3
"""Check that Prometheus label values are escaped as the text format requires."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CUDA_INC = os.environ.get('CUDA_INC', os.environ.get('CUDA_HOME', '/usr/local/cuda') + '/include')
LABEL = r'[a-zA-Z_]\w*="(?:[^"\\\n]|\\[\\"n])*"'
SAMPLE = re.compile(r'[a-zA-Z_:][\w:]*\{' + LABEL + '(?:,' + LABEL + r')*\} \S+')
UNESCAPE = {'\\\\': '\\', '\\"': '"', '\\n': '\n'}


def main():
    with tempfile.TemporaryDirectory(prefix='nccl-prom-') as tmp:
        binary, output = Path(tmp) / 'prom_test', Path(tmp) / 'metrics.prom'
        cmd = shlex.split(os.environ.get('CXX', 'g++')) + [
            '-std=c++17', '-O2', '-ffunction-sections', '-fdata-sections',
            '-I' + str(ROOT), '-I' + str(ROOT / 'nccl'), '-I' + CUDA_INC, str(ROOT / 'tests/prom_test.cc'),
            '-Wl,--gc-sections', '-pthread', '-o', str(binary)]
        subprocess.run(cmd + shlex.split(os.environ.get('TEST_CXXFLAGS', '')), check=True)
        for name in ('default_pg', 'group "a"', 'C:\\ranks', 'two\nlines'):
            subprocess.run([str(binary), str(output), name], check=True, timeout=30)
            text = output.read_text()
            lines = [line for line in text.rstrip('\n').split('\n') if not line.startswith('#')]
            assert lines, 'no samples written'
            for line in lines:
                assert SAMPLE.fullmatch(line), f'comm name {name!r} gives an invalid sample: {line}'
                value = re.search(r'comm_name="((?:[^"\\]|\\.)*)"', line).group(1)
                assert re.sub(r'\\.', lambda m: UNESCAPE[m.group()], value) == name
    print('prometheus labels: ok')


if __name__ == '__main__':
    main()
