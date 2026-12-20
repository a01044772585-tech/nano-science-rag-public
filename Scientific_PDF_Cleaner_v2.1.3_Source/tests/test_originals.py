import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from chiral_rag import originals


class Download(io.BytesIO):
    status = 200


@pytest.fixture
def paper(monkeypatch):
    payload = b'%PDF-1.7\nverified fixture'
    item = dict(name='test file.pdf', size=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(originals, 'manifest', lambda: {'doc': item})
    return payload


def test_only_download_once(tmp_path, paper):
    with patch('urllib.request.urlopen', return_value=Download(paper)) as url:
        with ThreadPoolExecutor(3) as pool:
            files = list(pool.map(lambda _: originals.obtain('doc', tmp_path), range(3)))
        assert all(p.read_bytes() == paper for p in files)
        assert url.call_count == 1
        assert originals.obtain('doc', tmp_path, verify=True) == files[0]


def test_conflict_and_invalid_id(tmp_path, paper):
    target = tmp_path / 'test file.pdf'
    target.write_bytes(b'local work')
    with patch('urllib.request.urlopen') as url:
        with pytest.raises(FileExistsError):
            originals.obtain('doc', tmp_path)
        with pytest.raises(KeyError):
            originals.obtain('../../private', tmp_path)
        assert not url.called
        assert target.read_bytes() == b'local work'


def test_partial_download_no_cache(tmp_path, paper):
    with patch('urllib.request.urlopen', side_effect=lambda *a, **k: Download(paper[:-1])), patch('time.sleep'):
        with pytest.raises(OSError):
            originals.obtain('doc', tmp_path)
    assert not list(tmp_path.iterdir())
