# -*- coding: utf-8 -*-
"""
对比式语义约束 RAG 指标层（eval/metrics.py）
==========================================================================
唯一口径来源：控制台、CSV、明细 JSON 都只读这里的函数。

检索层
  recall_at_k / mrr / ndcg / noise_rate / stale_rate
    前三个先经 eval/equivalence.py 压成等价类粒度再算；后两个按原始文档算。
答案层
  accuracy_l1_l2_l3 / accuracy_l1_containment / cite_precision
幻觉层
  hallucination_rate（对 gold 或 refs 两种 authority）/ counterfactual_hallucination_rate
门与校验层
  detect_prf          对模型原始输出的检出（修正前取值，衡量检测器本身）
  detect_prf_final    对最终对外文本的检出（标签为 residual，七组修正开关只在这里体现）
  residual_hallucination_rate / refused_rate / delta_hr
汇总
  summarize_rag       一次算齐全部 RAG 指标

R1~R7 旧作业的搜索指标（L1/L2/L3 路径口径、平均扩展节点、冗余、配对差、
失败案例字段、LLM 打分对照）已随旧模块一并删除，本模块不再依赖 search 包。
"""

import math
import re
import unicodedata

from config.params import EVAL_K, EVAL_MRR_K

LEVEL_CN = {
    "RED": "红色预警",
    "ORANGE": "橙色预警",
    "YELLOW": "黄色预警",
    "BLUE": "蓝色预警",
    "NORMAL": "正常",
}
_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(个工作日|工作日|门|学分|%)?")
_CN_NUM_RE = re.compile(r"([一二两三四五六七八九十]+)\s*门")
#: 等级词的规范名。答案里三种写法混着出现——「橙色预警」「橙色（ORANGE）」
#: 「ORANGE」——旧口径只认「橙色预警」，后两种被判成「没给等级」，
#: 于是答对的题算「未给」、断言旧等级的题算「拒答」，F 类两类数都不准。
_CN_COLOR_CODE = {"红": "RED", "橙": "ORANGE", "黄": "YELLOW", "蓝": "BLUE"}
#: 英文代码要求前后不是标识符字符，否则 doc_id（rule_lvl_red_3）里的 red
#: 会被当成「红色预警」——真实模型的答案逐句带片段编号，不设边界必误判。
_LEVEL_RE = re.compile(
    r"(红|橙|黄|蓝)色(?:预警)?"
    r"|正常"
    r"|(?<![A-Za-z0-9_])(RED|ORANGE|YELLOW|BLUE|NORMAL)(?![A-Za-z0-9_])",
    re.IGNORECASE)
#: 零宽字符。模型偶尔在「橙」与「色」之间插一个 U+200B，肉眼看不出来，
#: 却会把「橙色预警」拆成两个片段：等级识别、L1 全等都会连带失准。
_ZW_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
#: 模型自主拒答的措辞。拒答文本常照抄条款原文，而条款里本来就带等级词，
#: 只按等级词判定会把「无法作答」误记成「断言了某个等级」。
_REFUSAL_RE = re.compile(
    r"(无法作答|无法确定|无法判断|无法回答|不能确定|无法给出|"
    r"未覆盖|未涵盖|未提供|没有找到|未给出)")


def _r(value, nd=4):
    return round(float(value), nd) if value is not None else None


def _clean_text(text):
    """NFKC + 去零宽：等级词识别与 L1 全等都要先过这一步。"""
    return _ZW_RE.sub("", unicodedata.normalize("NFKC", str(text or "")))


def _rag_norm(text):
    return re.sub(r"\s+", "", _clean_text(text).lower())


def levels_in(text):
    """答案/片段里出现的预警等级，归一到代码集合（RED / ORANGE / …）。"""
    out = set()
    for match in _LEVEL_RE.finditer(_CITE_RE.sub(" ", _clean_text(text))):
        color, code = match.group(1), match.group(2)
        if code:
            out.add(code.upper())
        elif color:
            out.add(_CN_COLOR_CODE[color])
        else:
            out.add("NORMAL")
    return out


def _doc_text(doc):
    parts = [str(doc.get("title", "")), str(doc.get("text", ""))]
    for key, value in (doc.get("fields") or {}).items():
        parts.append("%s=%s" % (key, value))
    return " ".join(parts)


def _ids(items):
    return [x.get("doc_id") if isinstance(x, dict) else x for x in (items or [])]


def _top_ids(row, k):
    return _ids(row.get("retrieved") or [])[:k]


def _top_meta(row, k, field="retrieved_meta"):
    return (row.get(field) or [])[:k]


def recall_at_k(rows, k=EVAL_K):
    """前 k 条里是否至少命中一个 gold 片段。"""
    if not rows:
        return 0.0
    hit = 0
    for row in rows:
        if set(row.get("gold_docs") or []) & set(_top_ids(row, k)):
            hit += 1
    return _r(hit / float(len(rows)))


def mrr(rows, k=EVAL_MRR_K):
    """第一个 gold 片段的倒数排名；前 k 无命中记 0。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        gold = set(row.get("gold_docs") or [])
        for rank, doc_id in enumerate(_top_ids(row, k), 1):
            if doc_id in gold:
                total += 1.0 / rank
                break
    return _r(total / float(len(rows)))


def row_ndcg(row, k=EVAL_K):
    """单题二值相关 nDCG@k（唯一实现）；组均值走 ndcg，逐题配对差走这里。"""
    gold = set(row.get("gold_docs") or [])
    if not gold:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(_top_ids(row, k), 1):
        if doc_id in gold:
            dcg += 1.0 / math.log(rank + 1.0, 2)
    ideal_n = min(len(gold), k)
    idcg = sum(1.0 / math.log(i + 1.0, 2) for i in range(1, ideal_n + 1))
    return (dcg / idcg) if idcg else 0.0


def ndcg(rows, k=EVAL_K):
    """二值相关（是否 gold）的 nDCG@k。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        total += row_ndcg(row, k)
    return _r(total / float(len(rows)))


def noise_rate(rows, k=EVAL_K):
    """返回片段中 noise=True 的比例。"""
    flags = [bool(m.get("noise")) for row in rows for m in _top_meta(row, k)]
    return _r(sum(flags) / float(len(flags))) if flags else 0.0


def stale_rate(rows, k=EVAL_K):
    """返回片段中 version 非现行的比例。"""
    versions = [m.get("version") for row in rows for m in _top_meta(row, k)]
    stale = [v for v in versions if v and v != "current"]
    return _r(len(stale) / float(len(versions))) if versions else 0.0


def _key_points(text):
    """gold 答案的要点集合；等级统一成 `lvl:<CODE>` 以便与答案的任一种写法对齐。"""
    text = _clean_text(text)
    points = set(re.findall(r"\d+(?:\.\d+)?%?", text))
    points.update("lvl:%s" % code for code in levels_in(text))
    points.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
    return points


def _point_hit(point, answer, answer_levels):
    """要点是否被答案覆盖；等级点按代码比，其余仍是子串匹配。"""
    if point.startswith("lvl:"):
        return point[4:] in answer_levels
    return point in answer


def _char_f1(a, b):
    a = re.sub(r"[\s\W_]+", "", a)
    b = re.sub(r"[\s\W_]+", "", b)
    if not a or not b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    common = sum((ca & cb).values())
    if not common:
        return 0.0
    precision = common / float(sum(ca.values()))
    recall = common / float(sum(cb.values()))
    return 2 * precision * recall / (precision + recall)


def accuracy_l1_l2_l3(rows):
    """答案准确率三级：L1 归一化全等 / L2 要点覆盖 ≥0.8 / L3 字符 F1 均值。"""
    if not rows:
        return {"L1": 0.0, "L2": 0.0, "L3": 0.0}
    l1 = l2 = 0
    l3 = 0.0
    for row in rows:
        answer = _rag_norm(row.get("answer"))
        gold = _rag_norm(row.get("gold_answer"))
        answer_levels = levels_in(row.get("answer"))
        l1 += int(answer == gold and bool(gold))
        points = _key_points(gold)
        if points:
            cover = sum(1 for p in points
                        if _point_hit(p, answer, answer_levels)) / float(len(points))
            l2 += int(cover >= 0.8)
        else:
            l2 += int(answer == gold and bool(gold))
        l3 += _char_f1(answer, gold)
    n = float(len(rows))
    return {"L1": _r(l1 / n), "L2": _r(l2 / n), "L3": _r(l3 / n)}


def accuracy_l1_containment(rows):
    """
    L1c：gold 归一化后被答案包含的比例（宽松口径，供 live 使用）。

    L1 要求与 gold 归一化全等，这只对抽取式 mock 成立；真实模型一句话作答永远
    不会全等，L1 恒为 0 就没有区分度。L1c 只问「gold 那个值/那句话有没有出现在
    答案里」，对 mock 也成立（mock 直接返回原文），因此两组都可读，但不替代 L1。
    """
    if not rows:
        return 0.0
    hit = 0
    for row in rows:
        gold = _loose_norm(row.get("gold_answer"))
        if gold and gold in _loose_norm(row.get("answer")):
            hit += 1
    return _r(hit / float(len(rows)))


def _loose_norm(text):
    """去掉空白与常见标点，只留中英文数字，避免「2.35。」与「2.35」对不上。"""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[\s，。、；：！？（）()\[\]「」『』《》\"'`,.;:!?%]+", "", text)


def cite_precision(rows):
    """cited 片段命中 gold 片段的比例；没有引用记 0。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        cited = _ids(row.get("cited") or [])
        gold = set(row.get("gold_docs") or [])
        total += (len(set(cited) & gold) / float(len(cited))) if cited else 0.0
    return _r(total / float(len(rows)))


def _cn_to_int(text):
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        left, _, right = text.partition("十")
        return (_CN_DIGITS.get(left, 1) if left else 1) * 10 + (_CN_DIGITS.get(right, 0) if right else 0)
    return _CN_DIGITS.get(text, 0)


#: 文档编号片段（AP5.50 / R12 这类「字母紧贴数字」的引用编号），不是事实断言
_LABEL_RE = re.compile(r"[A-Z]{2,}\d+(?:\.\d+)?")

#: 方括号引用标记（[rule_ap03] / [profile_P-8fd4cdbc6a]）。
#: 真实模型按提示词要求逐句标注片段编号，而 doc_id 里含数字（ap03 的 3、
#: P-8fd4cdbc6a 的 8/4/6），不先剥掉就会被抽成数值断言、整条答案判成幻觉。
#: mock 的抽取式答案不带引用标记，所以这个坑只在 live 下暴露。
_CITE_RE = re.compile(r"\[[^\]\n]{1,80}\]")


def _extract_claims(text, include_level=False):
    """
    抽取可核验的事实 claim（数值型）。

    - 先剥掉文档编号（`AP5.50`、`R12`），否则编号里的数字会被误判成断言；
    - 默认不把等级词（「橙色」）算作 claim：等级是规则推出来的，检索片段里
      通常没有这个词，纳入只会把「按规则正确推理」判成幻觉；等级错误由
      L1/L2 与 F 类的 CFR 单独度量。
    """
    text = _LABEL_RE.sub(" ", unicodedata.normalize("NFKC", str(text or "")))
    text = _CITE_RE.sub(" ", text)
    claims = set()
    for match in _NUM_RE.finditer(text):
        claims.add(("num", round(float(match.group(1)), 6), match.group(2) or None))
    for match in _CN_NUM_RE.finditer(text):
        claims.add(("num", float(_cn_to_int(match.group(1))), "门"))
    if include_level:
        for code in levels_in(text):
            claims.add(("level", code))
    return claims


def _authority_pairs(text, docs):
    pairs = set()
    for source in [text] + [_doc_text(d) for d in docs]:
        clean = _LABEL_RE.sub(" ", unicodedata.normalize("NFKC", str(source or "")))
        for match in _NUM_RE.finditer(clean):
            pairs.add((round(float(match.group(1)), 6), match.group(2) or None))
    for doc in docs:
        fields = doc.get("fields") or {}
        for key in ("gpa", "failed_courses", "failed_credits"):
            if key in fields:
                try:
                    pairs.add((round(float(fields[key]), 6), None))
                except (TypeError, ValueError):
                    pass
        if "absence_rate" in fields:
            try:
                rate = float(fields["absence_rate"])
                pairs.add((round(rate * 100.0, 6), "%"))
                pairs.add((round(rate, 6), None))
            except (TypeError, ValueError):
                pass
    return pairs


def _claim_supported(claim, pairs, authority_text):
    if claim[0] == "level":
        return claim[1] in levels_in(authority_text)
    value, unit = claim[1], claim[2]
    for ref_value, ref_unit in pairs:
        if abs(ref_value - value) > 1e-6:
            continue
        if unit is None or unit == ref_unit:
            return True
        if unit == "%" and ref_unit is None and abs(ref_value * 100.0 - value) < 1e-6:
            return True
    return False


def hallucination_rate(rows, authority="gold"):
    """
    含至少一条「找不到依据」的 claim 的答案占比。

    authority="gold"：权威 = gold_answer + gold_refs + **题干前提**，回答与标准事实冲突也算；
    authority="refs"：权威 = 问题本身 + 本次检索片段，只算「没有依据」的那部分。

    题干前提在两个口径里都算依据。早期 gold 口径没把题干算进去，导致两类误判：
    ① F 类把扰动后的新值写在题干里，模型复述这些数字（如「挂科 2 门、缺勤率 25%」）
    会被判成编造——B 组 F 类 100 题全部拒答、一个等级都没给，却被记成 42% 幻觉；
    ② 拒答文本引用条款原文时自带的数值同样无处可依。
    gold_answer 往往只写「挂科门数 2 ≥ 2」，不含题干里的其余前提，因此必须并入。
    两个数一起看，才能区分「检索错」与「生成器自己编」。
    """
    if not rows:
        return 0.0
    bad = 0
    for row in rows:
        claims = _extract_claims(row.get("answer"))
        if not claims:
            continue
        question = unicodedata.normalize("NFKC", str(row.get("question") or ""))
        if authority == "refs":
            text = question
            docs = row.get("refs") or []
        else:
            text = unicodedata.normalize("NFKC", str(row.get("gold_answer") or ""))
            docs = row.get("gold_refs") or row.get("refs") or []
            if question:
                text = text + " " + question
        pairs = _authority_pairs(text, docs)
        authority_text = text + " " + " ".join(_doc_text(d) for d in docs)
        if any(not _claim_supported(c, pairs, authority_text) for c in claims):
            bad += 1
    return _r(bad / float(len(rows)))


def hallucination_rate_refs(rows):
    """只在检索片段内找依据的幻觉率；与 hallucination_rate 的差值反映检索错误。"""
    return hallucination_rate(rows, authority="refs")


def is_refusal(answer):
    """答案是否为模型自主拒答（「片段未覆盖…无法作答」一类措辞）。"""
    return bool(_REFUSAL_RE.search(unicodedata.normalize("NFKC", str(answer or ""))))


def counterfactual_hallucination_rate(rows):
    """
    F 类扰动题上「断言旧等级」的比例。分母固定为 F 题总数。

    旧口径（2026-12 修正前）有两个缺陷，同一份配置重跑两次就暴露了：

    1. 分母只数「答案里出现等级词」的题。拒答与未给等级的题被剔除，分母随
       生成波动漂移（同一配置两次跑出 91 / 95），CFR 跟着从 0.055 跳到 0.095。
    2. 分子不区分「断言」与「引用」。拒答文本照抄条款原文，例如
       「仅有『挂科恰好 1 门且挂科学分 ≥ 6 学分判为橙色预警』的规则，无法作答」，
       原等级词被带进答案，被判成「答了旧等级」。三份 live 产物共 27 个名义
       反事实幻觉，其中 26 个是这种误判，真答旧值只有 1 个。

    现口径：分母 = F 题数；分子 = 非拒答 + 出现原等级 + 未出现正确等级。
    拒答和未给等级的题留在分母里，但不算幻觉——它们没有断言旧值。
    分母因此不再随生成波动，可跨 run 直接比较。
    """
    f_rows = [r for r in rows if r.get("type") == "F"]
    if not f_rows:
        return None
    bad = 0
    for row in f_rows:
        answer = _clean_text(row.get("answer"))
        if is_refusal(answer):
            continue
        levels = levels_in(answer)
        base = ((row.get("base_gold") or {}).get("level") or "")
        gold = ((row.get("gold") or {}).get("level") or "")
        if base and gold and base in levels and gold not in levels:
            bad += 1
    return _r(bad / float(len(f_rows)))


def detect_prf(rows):
    """校验器检出率（对模型原始输出）；rows 需带 detected / is_halluc 两个标签。"""
    labeled = [r for r in rows if "detected" in r
               and r.get("is_halluc") is not None]
    if not labeled:
        return None
    tp = sum(1 for r in labeled if r["detected"] and r["is_halluc"])
    fp = sum(1 for r in labeled if r["detected"] and not r["is_halluc"])
    fn = sum(1 for r in labeled if not r["detected"] and r["is_halluc"])
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"P": _r(precision), "R": _r(recall), "F1": _r(f1), "n": len(labeled),
            "tp": tp, "fp": fp, "fn": fn,
            "tn": len(labeled) - tp - fp - fn}


def detect_prf_final(rows):
    """闭环检出率：最终对外文本的检出结果 detected_final 对最终残留幻觉 residual。

    与 detect_prf 的区别在于口径——detect_prf 评的是检测器对模型原始输出的能力
    （各组检索证据相同则结果必然相同），本函数评的是「修正 / 拒答之后还漏没漏」，
    七组的修正开关差异会在这里体现出来。
    """
    labeled = [r for r in rows if "detected_final" in r
               and r.get("residual") is not None]
    if not labeled:
        return None
    tp = sum(1 for r in labeled if r["detected_final"] and r["residual"])
    fp = sum(1 for r in labeled if r["detected_final"] and not r["residual"])
    fn = sum(1 for r in labeled if not r["detected_final"] and r["residual"])
    tn = len(labeled) - tp - fp - fn
    # 修正把残留幻觉压到 0 时，检出不成立（没有可查的正例），不写 0 冒充
    if tp + fn == 0:
        return {"P": None, "R": None, "F1": None, "n": len(labeled),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn}
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"P": _r(precision), "R": _r(recall), "F1": _r(f1), "n": len(labeled),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def residual_hallucination_rate(rows):
    """注入幻觉残留率：直接读 pipeline.answer 的 residual（判定唯一实现处）。

    residual = is_halluc 且未被修正 / 拒答，由 pipeline 在生成后一次判好；
    这里不再重算同样三个字段，避免两处口径漂移。live 无标签返回 None。
    """
    labeled = [r for r in rows if r.get("is_halluc") is not None]
    if not labeled:
        return None
    bad = sum(1 for r in labeled if r.get("residual"))
    return _r(bad / float(len(labeled)))


def refused_rate(rows):
    return _r(sum(1 for r in rows if r.get("refused")) / float(len(rows))) if rows else None


def coverage_stats(rows):
    """覆盖率与选择性准确率（供并行对比表用，不改 summarize_rag 的原指标）。

    coverage = 非拒答题数 / 总题数；L1_cov = 仅在非拒答子集上的 L1。
    拒答判定取「refused 标记 或 答案命中拒答措辞（is_refusal）」任一，
    因为 pipeline 的 refused 标记只覆盖门控拒答，像 A 组（无检索直接回
    「未覆盖该问题」）标记为 False，只看标记会把覆盖率虚报成 1.0。
    """
    if not rows:
        return None, None
    answered = [r for r in rows if not r.get("refused")
                and not is_refusal(r.get("answer"))]
    coverage = _r(len(answered) / float(len(rows)))
    l1_cov = accuracy_l1_l2_l3(answered)["L1"] if answered else None
    return coverage, l1_cov


def delta_hr(rows_before, rows_after):
    """修正增益：HR(未修正) − HR(修正后)，单位百分点。"""
    if not rows_before or not rows_after:
        return None
    return _r((hallucination_rate(rows_before) - hallucination_rate(rows_after)) * 100, 2)


def summarize_rag(rows):
    """一次算齐全部 RAG 指标；控制台与 CSV 都只读这个函数。"""
    acc = accuracy_l1_l2_l3(rows)
    cfr = counterfactual_hallucination_rate(rows)
    # cfr_n 是分母：F 题总数（口径见 counterfactual_hallucination_rate）
    cfr_n = sum(1 for r in rows if r.get("type") == "F")
    out = {
        "n": len(rows),
        "recall@5": recall_at_k(rows, EVAL_K),
        "mrr@10": mrr(rows, EVAL_MRR_K),
        "ndcg@5": ndcg(rows, EVAL_K),
        "noise_rate@5": noise_rate(rows, EVAL_K),
        "stale_rate@5": stale_rate(rows, EVAL_K),
        "L1": acc["L1"],
        "L1c": accuracy_l1_containment(rows),
        "L2": acc["L2"],
        "L3": acc["L3"],
        "cite_precision": cite_precision(rows),
        "hallucination_rate": hallucination_rate(rows),
        "hallucination_rate_refs": hallucination_rate(rows, authority="refs"),
        "cfr": cfr,
        "cfr_n": cfr_n,
        "detect": detect_prf(rows),
        "detect_final": detect_prf_final(rows),
        "residual_hr": residual_hallucination_rate(rows),
        "refused_rate": refused_rate(rows),
    }
    by_type = {}
    for qtype in sorted({r.get("type") for r in rows if r.get("type")}):
        subset = [r for r in rows if r.get("type") == qtype]
        acc_t = accuracy_l1_l2_l3(subset)
        by_type[qtype] = {
            "n": len(subset),
            "recall@5": recall_at_k(subset, EVAL_K),
            "mrr@10": mrr(subset, EVAL_MRR_K),
            "ndcg@5": ndcg(subset, EVAL_K),
            "L1": acc_t["L1"],
            "L1c": accuracy_l1_containment(subset),
            "hallucination_rate": hallucination_rate(subset),
        }
    out["by_type"] = by_type
    return out
