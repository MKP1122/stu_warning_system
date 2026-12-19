# -*- coding: utf-8 -*-
"""taxonomy.json 与仓库一致性校验的回归用例。"""
import copy

from taxonomy.load import load, validate


def test_current_taxonomy_valid():
    data = load()
    errors = validate(data)
    assert errors == [], "现有 taxonomy.json 应该通过校验：%s" % errors


def test_unknown_experiment_group_rejected():
    data = copy.deepcopy(load())
    for paradigm in data["paradigms"]:
        if paradigm.get("experiment_groups"):
            paradigm["experiment_groups"].append("X_unknown")
            break
    errors = validate(data)
    assert len(errors) == 1
    assert "未知实验组 X_unknown" in errors[0]
