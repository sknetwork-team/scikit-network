#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests for load.py"""

import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import warnings

import numpy as np
from scipy import sparse

from sknetwork.data.load import (
    clear_data_home,
    is_within_directory,
    load,
    load_netset,
    safe_extract,
    save,
)
from sknetwork.data.toy_graphs import house, star_wars
from sknetwork.data.timeout import TimeOut


class TestLoader(unittest.TestCase):

    def setUp(self):
        self.data_home = tempfile.gettempdir() + '/data'

    def test_netset(self):
        clear_data_home(self.data_home)
        try:
            graph = load_netset('stub', self.data_home)
        except:  # pragma: no cover
            warnings.warn('Could not reach the NetSet collection. Corresponding test has not been performed.',
                          RuntimeWarning)
            return
        n = 2
        self.assertEqual(graph.adjacency.shape, (n, n))
        self.assertEqual(len(graph.names), n)
        clear_data_home(self.data_home)

    def test_invalid_netset(self):
        try:
            with self.assertRaises(ValueError):
                load_netset('junk', self.data_home)
        except:  # pragma: no cover
            warnings.warn('Could not reach the NetSet collection. Corresponding test has not been performed.',
                          RuntimeWarning)
            return
        load_netset()

    def test_save_load(self):
        data = house()
        save(self.data_home + '/house', data)
        loaded_data = load(self.data_home + '/house')
        self.assertTrue(np.allclose(data.data, loaded_data.adjacency.data))

        data = star_wars()
        save(self.data_home + '/star_wars', data)
        loaded_data = load(self.data_home + '/star_wars')
        self.assertTrue(np.allclose(data.data, loaded_data.biadjacency.data))

        data = star_wars(metadata=True)
        save(self.data_home + '/star_wars', data)
        loaded_data = load(self.data_home + '/star_wars')
        self.assertTrue(np.allclose(data.biadjacency.data, loaded_data.biadjacency.data))
        self.assertEqual(data.names_col[0], loaded_data.names_col[0])

    def test_load_netset_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            victim = root / 'victim'
            victim.mkdir()
            marker = victim / 'keep.txt'
            marker.write_text('do not delete')
            data_home = root / 'data_home'

            bad_names = [
                '../victim',
                '../../' + victim.name,
                '..\\victim',
                str(victim),
                '.',
                '..',
                '',
                '   ',
                'sub/dir',
                'sub\\dir',
                'foo\x00bar',
                'foo?x=1',
                'foo#frag',
                'foo%2fbar',
                'foo ',
                ' foo',
                'foo.',
                'a..b',
                'foo\nbar',
                'foo\rbar',
                'foo\tbar',
                'foo bar',
                'foo&bar',
                'con',
                'NUL',
                'com1.txt',
                'C:victim',
                123,
            ]
            # Real NetSet names including hyphens, underscores, dots, and '+' stay accepted.
            for good_name in ('wikivitals', 'wikivitals+', 'fr-assembly', 'my_set.v1'):
                with self.subTest(valid_name=good_name):
                    from sknetwork.data.load import _validate_netset_name
                    self.assertEqual(_validate_netset_name(good_name), good_name)
            for bad_name in bad_names:
                with self.subTest(name=bad_name):
                    with self.assertRaises(ValueError):
                        load_netset(bad_name, data_home, verbose=False)
                    self.assertTrue(victim.exists())
                    self.assertTrue(marker.exists())
                    self.assertFalse(data_home.exists())

    def test_load_netset_preserves_netset_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            victim = root / 'victim'
            victim.mkdir()
            (victim / 'keep.txt').write_text('keep')

            data_home = root / 'data_home'
            cached_dir = data_home / 'netset' / 'stub'
            cached_dir.mkdir(parents=True)
            sparse.save_npz(
                cached_dir / 'adjacency.npz',
                sparse.csr_matrix([[0, 1], [1, 0]]),
            )
            np.save(cached_dir / 'names.npy', np.array(['a', 'b']))

            # name='netset' must not delete data_home / 'netset'
            http_404 = HTTPError(
                'https://example.invalid', 404, 'Not Found', {}, None
            )
            with patch(
                'sknetwork.data.load.urlretrieve', side_effect=http_404
            ):
                with self.assertRaises(ValueError):
                    load_netset('netset', data_home, verbose=False)
            self.assertTrue(cached_dir.exists())

            # Legacy regular file at data_home / name does not crash rmtree
            legacy_file = data_home / 'stub'
            legacy_file.write_text('not a dir')
            ds = load_netset('stub', data_home, verbose=False)
            self.assertEqual(ds.adjacency.shape, (2, 2))
            self.assertTrue(legacy_file.exists())
            legacy_file.unlink()

            # Legacy directory inside data_home is still removed cleanly
            legacy_dir = data_home / 'stub'
            legacy_dir.mkdir()
            (legacy_dir / 'old.txt').write_text('old')
            ds = load_netset('stub', data_home, verbose=False)
            self.assertEqual(ds.adjacency.shape, (2, 2))
            self.assertFalse(legacy_dir.exists())

    def test_load_netset_blocks_symlink_escapes(self):
        if not hasattr(os, 'symlink'):
            self.skipTest('Symlinks are not supported on this platform.')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            victim = root / 'victim'
            victim.mkdir()
            (victim / 'keep.txt').write_text('keep')

            data_home = root / 'data_home'
            cached_dir = data_home / 'netset' / 'stub'
            cached_dir.mkdir(parents=True)
            sparse.save_npz(
                cached_dir / 'adjacency.npz',
                sparse.csr_matrix([[0, 1], [1, 0]]),
            )
            np.save(cached_dir / 'names.npy', np.array(['a', 'b']))

            direct_link = data_home / 'stub'
            try:
                os.symlink(victim, direct_link)
            except OSError:
                self.skipTest('Symlink creation requires elevated privileges.')
            ds = load_netset('stub', data_home, verbose=False)
            self.assertEqual(ds.adjacency.shape, (2, 2))
            self.assertTrue(victim.exists())
            self.assertTrue((victim / 'keep.txt').exists())
            direct_link.unlink()

            data_link = data_home / 'netset' / 'evil'
            os.symlink(victim, data_link)
            with self.assertRaises(ValueError):
                load_netset('evil', data_home, verbose=False)
            self.assertTrue(victim.exists())
            data_link.unlink()

            victim_file = root / 'victim_file.tar.gz'
            victim_file.write_text('keep')
            archive_link = data_home / 'netset' / 'evil2_npz.tar.gz'
            os.symlink(victim_file, archive_link)
            with patch('sknetwork.data.load.urlretrieve') as mock_dl:
                with self.assertRaises(ValueError):
                    load_netset('evil2', data_home, verbose=False)
                mock_dl.assert_not_called()
            self.assertEqual(victim_file.read_text(), 'keep')
            archive_link.unlink()

    def test_is_within_directory_and_safe_extract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'data'
            base.mkdir()
            sibling = root / 'data_evil'
            sibling.mkdir()

            self.assertTrue(is_within_directory(base, base))
            self.assertTrue(is_within_directory(base, base / 'sub' / 'a.txt'))
            self.assertFalse(is_within_directory(base, sibling / 'pwn.txt'))
            self.assertFalse(is_within_directory(base, root / 'other'))
            self.assertFalse(is_within_directory(base, base / '..' / 'other'))

            if hasattr(os, 'symlink'):
                escape_link = base / 'link'
                try:
                    os.symlink(sibling, escape_link)
                except OSError:
                    pass
                else:
                    self.assertFalse(
                        is_within_directory(base, escape_link / 'pwn.txt')
                    )
                    escape_link.unlink()

            # safe_extract rejects sibling-prefix traversal member
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w:gz') as tf:
                payload = b'evil'
                info = tarfile.TarInfo(name='../data_evil/pwn.txt')
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            buf.seek(0)
            with tarfile.open(fileobj=buf, mode='r:gz') as tf:
                with self.assertRaisesRegex(Exception, 'path traversal'):
                    safe_extract(tf, base)
            self.assertFalse((sibling / 'pwn.txt').exists())


