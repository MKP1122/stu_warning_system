# -*- coding: utf-8 -*-
"""推理上下文（懒建）与页面公共上下文。"""
import threading

import pipeline

from web import store

#: ctx 首次提问才建；live 由启动参数决定；error 保留失败原因，不静默退化
STATE = {"ctx": None, "live": False, "error": None}
LOCK = threading.Lock()


def get_context():
    """第一次提问时才建索引（约 2~3 秒），导入 app 不触发任何重活。"""
    with LOCK:
        if STATE["ctx"] is not None:
            return STATE["ctx"]
        if STATE["error"]:
            raise RuntimeError(STATE["error"])
        try:
            STATE["ctx"] = pipeline.Context(seed=7, live=STATE["live"])
        except Exception as exc:
            STATE["error"] = "%s: %s" % (exc.__class__.__name__, exc)
            raise
        return STATE["ctx"]


def base(page, **extra):
    """每个页面都要的公共变量：导航高亮、数据来源、顶部计数。"""
    meta = store.meta()
    ctx = {
        "page": page,
        "source": "live" if STATE["live"] else "mock",
        "doc_count": meta["doc_count"],
        "item_count": meta["item_count"],
    }
    ctx.update(extra)
    return ctx
