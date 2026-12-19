# -*- coding: utf-8 -*-
"""自检总入口：失败项必须把退出码拉成 1；rules.engine --check 必须真的能拦坏规则集。"""
import copy
import io
import sys

import selfcheck
from rules import engine


def test_selfcheck_reports_failure():
    steps = [
        ("ok", [sys.executable, "-c", "print('fine')"]),
        ("bad", [sys.executable, "-c", "import sys; print('boom'); sys.exit(1)"]),
    ]
    buf = io.StringIO()
    code = selfcheck.run(steps=steps, out=buf)
    text = buf.getvalue()
    assert code == 1
    assert "FAIL" in text and "exit=1" in text and "| boom" in text
    assert "失败 1 项：bad" in text


def test_selfcheck_all_green():
    buf = io.StringIO()
    code = selfcheck.run(steps=[("ok", [sys.executable, "-c", "print('fine')"])], out=buf)
    assert code == 0 and "1/1 全部通过" in buf.getvalue()


def test_rules_check_catches_bad_ruleset():
    rs = engine.ruleset()
    assert engine.check(rs) == []
    bad = copy.deepcopy(rs)
    bad["advice"].pop("NORMAL", None)
    bad["rules"].append(dict(bad["rules"][0]))
    errors = engine.check(bad)
    assert any("NORMAL" in e for e in errors)
    assert any("重复" in e for e in errors)
