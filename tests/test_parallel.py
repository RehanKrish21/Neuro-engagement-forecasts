import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

from neuroengage.parallel import run_extract_on_gpus
from neuroengage.tribe_runner import load_table

FAKE = textwrap.dedent("""
    import argparse, os, sys, time
    import numpy as np, pandas as pd
    from neuroengage.tribe_runner import TribePrediction, save_table, to_long
    p = argparse.ArgumentParser()
    for a in ("--manifest", "--out", "--cache", "--precision", "--max-hours"):
        p.add_argument(a)
    p.add_argument("--shard-index", type=int); p.add_argument("--num-shards", type=int)
    p.add_argument("--subcortical", nargs="?", const="default-repo", default="")
    a = p.parse_args()
    if os.environ.get("FAIL_GPU") == os.environ["CUDA_VISIBLE_DEVICES"]:
        print("boom: simulated CUDA error"); sys.exit(3)
    m = pd.read_csv(a.manifest, dtype={"video_id": str}).iloc[a.shard_index::a.num_shards]
    masks = {"net": np.ones(4, bool)}
    frames = []
    for v in m.video_id:
        pred = TribePrediction(v, np.random.rand(5, 4).astype("float32"), np.arange(5.0), 5.0)
        pred.save(os.path.join(a.out, "preds", v + ".npz")); time.sleep(0.05)
        frames.append(to_long(pred, masks))
    name = "network_timeseries" if a.num_shards == 1 else f"network_timeseries_shard{a.shard_index:03d}"
    save_table(pd.concat(frames), os.path.join(a.out, name))
    print("gpu", os.environ["CUDA_VISIBLE_DEVICES"], "precision", a.precision, "cache", a.cache,
          "subcortical", a.subcortical or "off")
""")


REBUILD = textwrap.dedent("""
    import argparse, os
    import numpy as np, pandas as pd
    from neuroengage.tribe_runner import save_table, timeseries_from_preds
    p = argparse.ArgumentParser(); p.add_argument("--manifest"); p.add_argument("--out")
    a = p.parse_args()
    ids = set(pd.read_csv(a.manifest, dtype={"video_id": str})["video_id"])
    long = timeseries_from_preds(os.path.join(a.out, "preds"), ids, masks={"net": np.ones(4, bool)})
    save_table(long, os.path.join(a.out, "network_timeseries"))
""")


@pytest.fixture
def setup(tmp_path):
    script = tmp_path / "fake_extract.py"
    script.write_text(FAKE)
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame({"video_id": [f"{i:04d}" for i in range(10)], "path": "x"}).to_csv(manifest, index=False)
    return script, manifest, tmp_path / "work"


def test_two_gpus_split_and_merge(setup, tmp_path):
    script, manifest, out = setup
    path = run_extract_on_gpus(manifest, out, [0, 1], tmp_path / "cache", precision="fp16",
                               poll_seconds=0.1, command=[sys.executable, str(script)])
    ts = load_table(path)
    assert sorted(ts["video_id"].unique()) == [f"{i:04d}" for i in range(10)]  # IDs stay strings
    log0 = (out / "logs" / "shard0.log").read_text()
    assert "gpu 0 precision fp16" in log0 and "gpu0" in log0
    assert "gpu 1" in (out / "logs" / "shard1.log").read_text()


def test_failed_shard_reported_and_rest_merged(setup, tmp_path, monkeypatch, capsys):
    script, manifest, out = setup
    monkeypatch.setenv("FAIL_GPU", "1")
    path = run_extract_on_gpus(manifest, out, [0, 1], tmp_path / "cache",
                               poll_seconds=0.1, command=[sys.executable, str(script)])
    printed = capsys.readouterr().out
    assert "shard 1 exited with code 3" in printed and "simulated CUDA error" in printed
    assert load_table(path)["video_id"].nunique() == 5


def test_failed_shard_with_carried_over_preds_rebuilds_table(setup, tmp_path, monkeypatch):
    from neuroengage.tribe_runner import TribePrediction

    script, manifest, out = setup
    rebuild = tmp_path / "rebuild.py"
    rebuild.write_text(REBUILD)
    (out / "preds").mkdir(parents=True)
    for i in (1, 3):  # carried over from an earlier run, in the shard that will die
        TribePrediction(f"{i:04d}", np.random.rand(5, 4).astype("float32"), np.arange(5.0), 5.0).save(
            out / "preds" / f"{i:04d}.npz")
    monkeypatch.setenv("FAIL_GPU", "1")
    path = run_extract_on_gpus(manifest, out, [0, 1], tmp_path / "cache", poll_seconds=0.1,
                               command=[sys.executable, str(script)],
                               rebuild_command=[sys.executable, str(rebuild)])
    assert load_table(path)["video_id"].nunique() == 7  # 5 from shard 0 + 2 carried over


def test_single_gpu_returns_table(setup, tmp_path):
    script, manifest, out = setup
    path = run_extract_on_gpus(manifest, out, [0], tmp_path / "cache",
                               poll_seconds=0.1, command=[sys.executable, str(script)])
    assert path.name.startswith("network_timeseries.") and load_table(path)["video_id"].nunique() == 10


@pytest.mark.parametrize("value,expected", [(True, "default-repo"), ("my/repo", "my/repo"), ("", "off")])
def test_subcortical_flag_reaches_each_shard(setup, tmp_path, value, expected):
    script, manifest, work = setup
    run_extract_on_gpus(manifest, work, gpus=[0], cache_folder=tmp_path / "cache", poll_seconds=0.1,
                        command=[sys.executable, str(script)], subcortical=value)
    assert f"subcortical {expected}" in (work / "logs" / "shard0.log").read_text()
