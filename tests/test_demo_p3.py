# -*- coding: utf-8 -*-
"""答辩演示脚本回归：默认全链路跑通且现场无残留；冲突 / 非法 id 退出码 2。

用例不启常驻服务、不依赖端口；数据集 id 每次随机，索引在运行前后按字节比对。
"""
import json
import os
import subprocess
import sys
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
INDEX_PATH = os.path.join(DATASETS_DIR, "index.json")


def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _run(*args):
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "tools.demo_p3"] + list(args),
        cwd=ROOT, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=600)
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def test_demo_p3_default_cleanup():
    dataset = "pytest_demo_%s" % uuid.uuid4().hex[:8]
    before = _read_bytes(INDEX_PATH)
    assert not os.path.exists(os.path.join(DATASETS_DIR, dataset))

    code, out = _run("--dataset", dataset)

    assert code == 0, out
    for mark in ("[1/5] OK", "[2/5] OK", "[3/5] OK", "[4/5] OK", "[5/5] OK",
                 "[OK] 演示完成", "[CLEAN]"):
        assert mark in out
    assert dataset in out
    assert "corpus.json" in out and "qa.json" in out

    # 默认清理：数据集目录不残留，索引逐字节还原
    assert not os.path.exists(os.path.join(DATASETS_DIR, dataset))
    assert _read_bytes(INDEX_PATH) == before
    ids = []
    if before:
        ids = [d.get("id") for d in json.loads(before.decode("utf-8")).get("datasets") or []]
    assert dataset not in ids


def test_demo_p3_conflict_exit_2():
    before = _read_bytes(INDEX_PATH)
    assert before, "基线仓库应有 data/datasets/index.json"
    existing = json.loads(before.decode("utf-8"))["datasets"][0]["id"]

    code, out = _run("--dataset", existing)

    assert code == 2, out
    assert "冲突" in out
    assert _read_bytes(INDEX_PATH) == before, "冲突退出不应改动索引"


def test_demo_p3_bad_id_exit_2():
    before = _read_bytes(INDEX_PATH)

    code, out = _run("--dataset", "../demo_bad")

    assert code == 2, out
    assert "不合法" in out
    assert _read_bytes(INDEX_PATH) == before
