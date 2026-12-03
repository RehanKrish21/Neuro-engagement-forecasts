import tarfile

import numpy as np
import pandas as pd

from neuroengage.packing import content_scalars, pack, unpack


def test_pack_unpack_roundtrip_keeps_newer_files(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    for i in range(5):
        np.savez(a / f"V{i}.npz", x=np.arange(i + 1))
    (a / "notes.txt").write_text("ignored")
    assert pack(a, tmp_path / "preds.tar") == 5

    dest = tmp_path / "dest"
    dest.mkdir()
    np.savez(dest / "V0.npz", x=np.array([99]))                      # this run's own file wins
    nested = tmp_path / "input" / "nb" / "out"
    nested.mkdir(parents=True)
    (tmp_path / "preds.tar").replace(nested / "preds.tar")
    assert unpack(str(tmp_path / "input" / "**" / "preds.tar"), dest) == 4
    assert np.load(dest / "V0.npz")["x"].tolist() == [99]
    assert np.load(dest / "V3.npz")["x"].tolist() == [0, 1, 2, 3]


def test_unpack_ignores_paths_and_links(tmp_path):
    evil = tmp_path / "evil.tar"
    (tmp_path / "x.txt").write_text("x")
    with tarfile.open(evil, "w") as tar:
        tar.add(tmp_path / "x.txt", arcname="../escape.txt")
        info = tarfile.TarInfo("link.npz")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tar.addfile(info)
        tar.add(tmp_path / "x.txt", arcname="ok.npz")
    assert unpack(str(evil), tmp_path / "d") == 1
    assert sorted(p.name for p in (tmp_path / "d").iterdir()) == ["ok.npz"]
    assert not (tmp_path / "escape.txt").exists()


def test_content_scalars(tmp_path):
    (tmp_path / "rec").mkdir()
    (tmp_path / "aud").mkdir()
    np.savez(tmp_path / "rec" / "V1.npz", lab__meme_hook=0.7, emb__image_hook=np.ones(4))
    np.savez(tmp_path / "aud" / "V1.npz", desc__has_audio=1.0)
    (tmp_path / "rec" / "bad.npz").write_bytes(b"not a zip")
    m = pd.DataFrame({"video_id": ["V1", "V2"], "popularity": [3.0, 4.0], "path": ["a", "b"]})
    t = content_scalars(m, [tmp_path / "rec", tmp_path / "aud"], keep=["video_id", "popularity"])
    assert list(t.columns) == ["video_id", "popularity", "meme_hook", "has_audio"]
    assert t.loc[0, "meme_hook"] == 0.7 and np.isnan(t.loc[1, "meme_hook"])
