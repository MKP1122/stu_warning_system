# -*- coding: utf-8 -*-
"""review/matrix.py 并表结构的回归用例。"""
import os

from review import matrix
from taxonomy.load import load


def test_matrix_rows_match_taxonomy_and_live():
    doc = load()
    groups = set(doc["experiment_groups"])
    live = {g for g in groups
            if os.path.exists(os.path.join(matrix.RAG_RUNS_DIR, g + "_live.json"))}
    lineage = set(doc["lineage_groups"])
    rows = matrix.build_matrix()
    labels = [r["group"] for r in rows]

    assert len(labels) == len(groups) + len(live) + len(lineage)
    assert set(labels) == groups | {g + "_live" for g in live} | lineage


def test_unmeasured_columns_are_na():
    rows = {r["group"]: r for r in matrix.build_matrix()}
    for col in ("L1c", "hallucination_rate", "cfr"):
        assert rows["S"][col] == "n/a", "S.%s 应写 n/a" % col
    live_rows = [r for r in rows.values() if r["source"] == "live"]
    assert live_rows, "应至少存在一条 live 行"
    for row in live_rows:
        for col in ("L1", "L1_cov"):
            assert row[col] == "n/a", "%s.%s 应写 n/a" % (row["group"], col)
