# -*- coding: utf-8 -*-
"""导入链路回归用例：上传 → 映射 → 试跑三步（/import），以及入库落盘（ingest.writer）。"""
import io
import json
import os
import re
import uuid

from app import app

SAMPLE_CSV = (
    "学号,绩点,挂科门数,挂科学分,缺勤率,均分趋势,专业\n"
    "2026001,2.4,0,0,0.12,下滑,计算机\n"
    "2026002,3.6,0,0,0.05,平稳,护理学\n"
    "2026003,2.0,2,8,0.25,下滑,法学\n"
)

#: 表单字段名与 web/imports.py 收映射时一致：`col_<字段>`（见 request.form["col_%s" % field]），
#: 改表单名或改 FIELD_ROWS 时这里要同步，否则试跑会把所有列当成「未映射」。
MAPPING = {
    "col_sid": "学号", "col_gpa": "绩点",
    "col_failed_courses": "挂科门数", "col_failed_credits": "挂科学分",
    "col_absence_rate": "缺勤率", "col_trend": "均分趋势", "col_major": "专业",
}


def test_upload_map_preview(tmp_path, monkeypatch):
    from web import batches, imports, store

    monkeypatch.setattr(imports, "UPLOAD_DIR", str(tmp_path / "uploads"))
    dataset = "pytest_ds_%s" % uuid.uuid4().hex[:8]
    client = app.test_client()

    resp = client.post("/import/upload", data={
        "dataset": dataset, "name": "pytest 小样", "source": "unit test",
        "file": (io.BytesIO(SAMPLE_CSV.encode("utf-8")), "sample.csv"),
    }, content_type="multipart/form-data")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    matched = re.search(r'name="token" value="([0-9a-f]+)"', html)
    assert matched, "上传后应进入映射步骤并带 token"

    form = {
        "token": matched.group(1), "filename": "sample.csv", "dataset": dataset,
        "name": "pytest 小样", "source": "unit test",
    }
    form.update(MAPPING)
    resp = client.post("/import/preview", data=form)
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    rows = re.search(r"(\d+)\s*行有效记录", html)
    assert rows and int(rows.group(1)) == 3, "试跑应解析出与样本一致的 3 行"
    assert "试跑判级" in html
    for sid in ("2026001", "2026002", "2026003"):
        assert sid in html

    # 试跑不落盘：数据集目录、索引、判级存档均不产生
    assert not os.path.exists(os.path.join(store.DATASETS_DIR, dataset))
    assert not os.path.exists(batches.dir_of(dataset))
    assert all(d.get("id") != dataset for d in store.datasets())


def test_write_dataset_index(tmp_path, monkeypatch):
    """入库落盘：索引追加一条、默认集不被顶掉、同名重导原地覆盖、重复学号后者生效。"""
    from ingest import writer

    monkeypatch.setattr(writer, "DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setattr(writer, "INDEX_PATH", str(tmp_path / "datasets" / "index.json"))

    writer.write_dataset("ds_a", [{"sid": "1", "gpa": 2.0}, {"sid": "2", "gpa": 3.0}],
                         name="A")
    idx = writer.load_index()
    assert [d["id"] for d in idx["datasets"]] == ["ds_a"]
    assert idx["default"] == "ds_a"

    entry, meta = writer.write_dataset("ds_b", [{"sid": "3"}], name="B")
    assert entry["rows"] == 1 and meta["dataset"] == "ds_b"
    idx = writer.load_index()
    assert [d["id"] for d in idx["datasets"]] == ["ds_a", "ds_b"]
    assert idx["default"] == "ds_a", "后来的数据集不应顶掉默认集"

    # 同名重导：索引里仍只有一条（替换后落在末尾）；同批次重复学号后者覆盖前者；空学号跳过
    writer.write_dataset("ds_a", [
        {"sid": "1", "gpa": 1.0}, {"sid": "1", "gpa": 4.0}, {"sid": " ", "gpa": 9.0},
    ], name="A2")
    idx = writer.load_index()
    ids = [d["id"] for d in idx["datasets"]]
    assert sorted(ids) == ["ds_a", "ds_b"] and len(ids) == 2, "同名重导不应追加新条目"
    assert idx["datasets"][-1]["id"] == "ds_a"
    assert idx["datasets"][-1]["name"] == "A2" and idx["datasets"][-1]["rows"] == 1
    payload = json.loads((tmp_path / "datasets" / "ds_a" / "students.json")
                         .read_text(encoding="utf-8"))
    assert payload["students"] == {"1": {"sid": "1", "gpa": 4.0}}
    assert payload["meta"]["rows"] == 1
