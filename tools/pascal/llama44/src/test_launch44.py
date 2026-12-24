"""Offline launcher checks. No model, network or GPU required."""
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch
from launch44 import key_file, launch
from runtime44 import inventory

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / 'serve.sh'


class LaunchChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.key = self.root / 'key'

    def test_bad_keys(self):
        for value in (b'', b' \n', b'# comment\n  # only\r\n', b'\x00', b'x y', b'\x7f', b'x' * 65537):
            with self.subTest(value=value[:8]):
                self.key.write_bytes(value)
                with self.assertRaises(ValueError):
                    key_file(self.key)
        with self.assertRaises(ValueError):
            key_file('relative')
        with self.assertRaises(OSError):
            key_file(self.root / 'missing')

    def test_private_snapshot(self):
        self.key.write_bytes(b'# comment\r\nfirst\r\n\nsecond\n')
        with patch.dict(os.environ, {'PASCAL_KEY_FILE':str(self.key), 'LLAMA_API_KEY':'ambient'}, clear=True):
            with patch('os.execve') as execute:
                launch('./output44.so', ['/server'])
                _, argv, env = execute.call_args.args
                self.assertEqual(env, {'LD_PRELOAD':'./output44.so'})
                self.assertEqual(argv[:-1], ['/server','--api-key-file'])
                fd = int(argv[-1].split('/')[-1])
                self.addCleanup(os.close, fd)
                self.assertTrue(os.get_inheritable(fd))
                self.key.write_bytes(b'')
                self.assertEqual(Path(argv[-1]).read_bytes(), b'first\nsecond\n')
                with self.assertRaises(OSError):
                    os.write(fd, b'new')

    def test_reject_before_start(self):
        bad = [(['q4','unknown'],{}), (['q9','p44'],{}), (['q4','p44','extra'],{}),
               ([],{'PASCAL_PORT':'80'}), ([],{'PASCAL_PORT':'65536'}),
               ([],{'PASCAL_KEY_FILE':''}), ([],{'PASCAL_KEY_FILE':'relative'}),
               ([],{'LLAMA_ARG_API_KEY_FILE':'other'}), ([],{'LLAMA_API_KEY':'ambient'})]
        for args,options in bad:
            with self.subTest(args=args, keys=list(options)):
                run = sp.run(['bash',SERVER,*args], env={'PATH':os.defpath,**options},
                             capture_output=True, timeout=5)
                self.assertEqual(run.returncode, 2)

    def test_runtime_changes(self):
        folder = self.root/'llama-b13525'
        folder.mkdir()
        (self.root/'cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64').mkdir()
        binary = folder/'llama-server'
        binary.write_bytes(b'original')
        expected = inventory(self.root)
        binary.write_bytes(b'changed')
        self.assertNotEqual(inventory(self.root), expected)
        binary.write_bytes(b'original')
        plugin = folder/'extra.so'
        plugin.write_bytes(b'new')
        self.assertNotEqual(inventory(self.root), expected)
        plugin.unlink()
        self.key.write_bytes(b'outside')
        plugin.symlink_to(self.key)
        with self.assertRaises(SystemExit):
            inventory(self.root)

    def test_incomplete_runtime(self):
        for folder in ('llama-b13525', 'cudart-llama-b13525-bin-ubuntu-cuda-12.8-x64'):
            (self.root/folder).mkdir()
        run = sp.run([sys.executable,'-I',HERE/'runtime44.py',self.root],capture_output=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn(b'b13525', run.stderr)


if __name__ == '__main__':
    unittest.main()
