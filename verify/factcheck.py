# -*- coding: utf-8 -*-
"""
双层事实校验（verify/factcheck.py，第 5 步）

三值判定
--------
    SUPPORT     正向可证 / 在权威事实里找到
    CONTRADICT  与完备字段（GPA / 挂科门数 / 缺勤率 / 等级）冲突
    UNVERIFIED  参考里找不到依据

判定顺序
--------
1. **符号层**：完备字段直接与画像卡比较；等级 claim 用
   `expert.rules.predict_levels`（内部调用 `resolution_engine.classify_profile`
   的归结规则谓词）复算，claim 取反能推出矛盾即 CONTRADICT。只对完备字段
   启用，避免拿封闭世界假设去判开放文本。
2. **阈值层**：等级阈值来自全部现行等级条款，允许跨出处引用。
3. **语义层**：其余数值与文本走参考片段 + 题面前提的字符 bigram 余弦兜底，
   `s_max >= 0.55` 记 SUPPORT。

修正
----
`halluc_score = (1.0·N_c + 0.5·N_u + 0.2·N_p) / N_claim`，`τ_h = 0.34` 触发修正：
可定位的数值冲突替换为正确值，其余冲突 / 无依据句整句删除；删空即拒答。
"""

import math
import re
import unicodedata
from collections import Counter

from config.params import TAU_HALLUC
from data.corpus import LEVEL_CN
from expert.rules import predict_levels
from llm.generator import _parse_stated_profile, _vary_pair
from retrieve.entity_key import sid_of

SUPPORT, CONTRADICT, UNVERIFIED = "SUPPORT", "CONTRADICT", "UNVERIFIED"
#: 触发修正的阈值本体见 config/params.py 的 TAU_HALLUC（当前 0.34）
SEMANTIC_CUTOFF = 0.55
ABSTAIN = "检索到的片段未覆盖该问题，无法作答。"

_CN_COLOR_CODE = {"红": "RED", "橙": "ORANGE", "黄": "YELLOW", "蓝": "BLUE"}
#: 等级词三种写法都要认：「橙色预警」「橙色（ORANGE）」「ORANGE」。旧口径只认
#: 全称，真实模型常写「预警等级为橙色（ORANGE）」，claim 抽不出来就等于不校验。
#: 英文代码前后不能是标识符字符，否则 doc_id（rule_lvl_red_3）里的 red 会误中。
_LEVEL_RE = re.compile(
    r"(红|橙|黄|蓝)色(?:预警)?"
    r"|正常"
    r"|(?<![A-Za-z0-9_])(RED|ORANGE|YELLOW|BLUE|NORMAL)(?![A-Za-z0-9_])",
    re.IGNORECASE)
#: 零宽字符（模型偶尔插在「橙」与「色」之间），先剥掉再做任何匹配。
_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_SID_RE = re.compile(r"P-[0-9a-f]{10}")
_CITE_RE = re.compile(r"[A-Za-z]+_[A-Za-z0-9_\-]+")
_LABEL_RE = re.compile(r"[A-Z]{2,}\d+(?:\.\d+)?")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_SENT_RE = re.compile(r"(?<=[。；;！？!?])")
_KEYS = (("failed_credits", ("挂科学分", "挂科学分")),
         ("failed_courses", ("挂科门数", "挂科")),
         ("absence_rate", ("缺勤率", "缺勤")),
         ("gpa", ("绩点", "gpa", "GPA")))


def _norm(text):
    return _ZW_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _clean(text):
    """去掉学号、引用编号与文档 id，避免其中的数字被当成事实断言。"""
    text = _SID_RE.sub(" ", _norm(text))
    text = _CITE_RE.sub(" ", text)
    return _LABEL_RE.sub(" ", text)


def _num_values(text):
    return {round(float(x), 6) for x in _NUM_RE.findall(_clean(text))}


def _sentences(text):
    parts = _SENT_RE.split(_norm(text))
    return [p for p in parts if p.strip()]


def _bigrams(text):
    text = re.sub(r"\s+", "", _clean(text).lower())
    return Counter(text[i:i + 2] for i in range(len(text) - 1))


def _cosine(a, b):
    ca, cb = _bigrams(a), _bigrams(b)
    if not ca or not cb:
        return 0.0
    common = sum((ca & cb).values())
    if not common:
        return 0.0
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return common / (na * nb)


def _unit_after(text, pos):
    tail = text[pos:pos + 5]
    if "工作日" in tail:
        return "工作日"
    if "%" in tail[:3]:
        return "%"
    if "学分" in tail:
        return "学分"
    if "门" in tail:
        return "门"
    if "分" in tail:
        return "分"
    return None


def _key_before(text, pos):
    window = text[max(0, pos - 14):pos]
    for key, words in _KEYS:
        if any(word in window for word in words):
            return key
    return None


def _question_key(question):
    """答案只回一个裸数值时（如「2.35」），字段从问题推。"""
    q = _norm(question).lower()
    if "挂科学分" in q:
        return "failed_credits"
    if "挂科" in q:
        return "failed_courses"
    if "缺勤" in q:
        return "absence_rate"
    if "绩点" in q or "gpa" in q:
        return "gpa"
    return None


def _is_threshold(text, pos):
    """紧邻比较符（< > ≤ ≥）的数字是阈值，不是画像取值。"""
    return re.search(r"[<>≤≥]\s*$", text[max(0, pos - 3):pos]) is not None


def _level_code(match):
    """把匹配到的等级词归一成代码；认不出的返回 None。"""
    color, code = match.group(1), match.group(2)
    if code:
        return code.upper()
    if color:
        return _CN_COLOR_CODE[color]
    return "NORMAL"     # 只剩「正常」这一支


def _levels_in(text):
    return {c for c in (_level_code(m) for m in _LEVEL_RE.finditer(_clean(text))) if c}


def split_claims(answer):
    """把答案拆成可核验 claim；带句子下标，供 revise 定位。"""
    claims = []
    for idx, sentence in enumerate(_sentences(answer)):
        clean = _clean(sentence)
        for match in _LEVEL_RE.finditer(clean):
            code = _level_code(match)
            if code is None:
                continue
            claims.append({"kind": "level", "raw": match.group(0),
                           "value": code, "sentence_idx": idx,
                           "text": sentence})
        for match in _NUM_RE.finditer(clean):
            raw = match.group(0)
            pos = match.start()
            claims.append({
                "kind": "num", "raw": raw, "value": round(float(raw), 6),
                "unit": _unit_after(clean, match.end()),
                "key": _key_before(clean, pos),
                "threshold": _is_threshold(clean, pos),
                "sentence_idx": idx, "text": sentence,
            })
    # 同一句里重复的阈值数字只留一条
    seen, out = set(), []
    for claim in claims:
        key = (claim["sentence_idx"], claim["kind"], claim["value"],
               claim.get("unit"), claim.get("key"), claim.get("threshold"))
        if key in seen:
            continue
        seen.add(key)
        out.append(claim)
    return out


def _profile_of(question, doc_by_id):
    stated = _parse_stated_profile(question)
    if stated is not None:
        return stated
    sid = sid_of(question)
    if sid:
        doc = (doc_by_id or {}).get("profile_%s" % sid)
        if doc:
            return dict(doc.get("fields") or {})
    return None


def _threshold_values(docs):
    values = set()
    for doc in docs or []:
        fields = doc.get("fields") or {}
        if doc.get("type") == "rule" and fields.get("role") == "level_definition" \
                and doc.get("version") in (None, "current"):
            values |= _num_values(fields.get("threshold"))
            values |= _num_values(doc.get("text"))
    return values


def _ref_values(refs):
    current, stale = set(), set()
    for doc in refs or []:
        bucket = current if (not doc.get("noise")
                             and doc.get("version") in (None, "current")) else stale
        bucket |= _num_values(doc.get("text"))
        for value in (doc.get("fields") or {}).values():
            if isinstance(value, (int, float)):
                bucket.add(round(float(value), 6))
    return current, stale


def _verify_num(claim, profile, thresholds, qvals, cur_vals, stale_vals, vary):
    value, unit, key = claim["value"], claim.get("unit"), claim.get("key")
    if vary:
        _field, _word, _fmt, a, b = vary
        if abs(value - float(a)) <= 1e-6 or abs(value - float(b)) <= 1e-6:
            return SUPPORT, None

    if claim.get("threshold"):
        if value in thresholds or value in qvals or value in cur_vals:
            return SUPPORT, None
        return UNVERIFIED, None

    if key == "gpa" and profile and profile.get("gpa") is not None:
        correct = round(float(profile["gpa"]), 2)
        if abs(value - correct) <= 0.005:
            return SUPPORT, None
        return CONTRADICT, "%.2f" % correct

    if key == "failed_courses" and profile and profile.get("failed_courses") is not None:
        correct = int(profile["failed_courses"])
        if abs(value - correct) <= 1e-6:
            return SUPPORT, None
        return CONTRADICT, "%d" % correct

    if key == "failed_credits" and profile and profile.get("failed_credits") is not None:
        correct = float(profile["failed_credits"])
        if abs(value - correct) <= 1e-6:
            return SUPPORT, None
        return CONTRADICT, "%g" % correct

    if key == "absence_rate" and profile and profile.get("absence_rate") is not None:
        rate = float(profile["absence_rate"])
        target = rate * 100.0 if unit == "%" else rate
        if abs(value - target) <= 0.5:
            return SUPPORT, None
        return CONTRADICT, ("%.0f%%" % (rate * 100.0)) if unit == "%" else ("%g" % rate)

    if value in thresholds or value in qvals or value in cur_vals:
        return SUPPORT, None
    if value in stale_vals:
        return CONTRADICT, None
    return UNVERIFIED, None


def _verify_level(claim, expected, refs_text, question):
    code = claim["value"]                      # split_claims 已归一成代码
    if expected:
        return SUPPORT if code in expected else CONTRADICT
    if code in _levels_in(refs_text) or code in _levels_in(question):
        return SUPPORT
    return UNVERIFIED


def check(question, answer, refs, docs=None, doc_by_id=None):
    """对一条答案做双层校验，返回逐 claim 状态与 halluc_score。"""
    doc_by_id = doc_by_id or {d["doc_id"]: d for d in (docs or [])}
    profile = _profile_of(question, doc_by_id)
    expected = predict_levels(question, doc_by_id)
    thresholds = _threshold_values(docs)
    qvals = _num_values(question)
    cur_vals, stale_vals = _ref_values(refs)
    refs_text = " ".join(_norm(d.get("text")) for d in (refs or []))
    vary = _vary_pair(question)

    claims = split_claims(answer)
    qkey = _question_key(question)
    num_claims = [c for c in claims if c["kind"] == "num"]
    for claim in claims:
        if claim["kind"] == "num" and claim.get("key") is None \
                and qkey and len(num_claims) == 1 and not claim.get("threshold"):
            claim["key"] = qkey
    for claim in claims:
        if claim["kind"] == "level":
            claim["status"] = _verify_level(claim, expected, refs_text, question)
            claim["correct_text"] = None
        else:
            status, correct = _verify_num(claim, profile, thresholds, qvals,
                                          cur_vals, stale_vals, vary)
            claim["status"] = status
            claim["correct_text"] = correct
            if status == SUPPORT and claim.get("key") == "gpa" and profile \
                    and profile.get("gpa") is not None:
                claim["correct_text"] = "%.2f" % float(profile["gpa"])

    n_c = sum(1 for c in claims if c["status"] == CONTRADICT)
    n_u = sum(1 for c in claims if c["status"] == UNVERIFIED)
    n_p = sum(1 for c in claims if c["status"] == SUPPORT)
    n = len(claims)
    score = (1.0 * n_c + 0.5 * n_u + 0.2 * n_p) / float(n) if n else 0.0
    return {
        "claims": claims,
        "n_claim": n, "n_c": n_c, "n_u": n_u, "n_p": n_p,
        "halluc_score": round(score, 4),
        "detected": bool(n_c or n_u),
        "profile": profile,
        "expected_levels": expected,
    }


def revise(answer, result):
    """按校验结果修正：数值冲突替换正确值，其余冲突 / 无依据整句删除。"""
    sentences = _sentences(answer)
    by_sentence = {}
    for claim in result.get("claims") or []:
        by_sentence.setdefault(claim["sentence_idx"], []).append(claim)

    changed = False
    out = []
    for idx, sentence in enumerate(sentences):
        drop = False
        for claim in by_sentence.get(idx, []):
            if claim["status"] == CONTRADICT:
                if claim["kind"] == "num" and claim.get("correct_text"):
                    new = sentence.replace(claim["raw"], claim["correct_text"], 1)
                    if new != sentence:
                        sentence = new
                        changed = True
                else:
                    drop = True
            elif claim["status"] == UNVERIFIED:
                drop = True
        if drop:
            changed = True
            continue
        out.append(sentence)

    text = "".join(out).strip()
    if not text:
        text = ABSTAIN
    return text, changed


def evaluate_detector(rows):
    """幻觉检出 P/R/F1；rows 需带 detected 与 is_halluc。"""
    from eval import metrics as M
    return M.detect_prf(rows)
