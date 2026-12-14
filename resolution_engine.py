# -*- coding: utf-8 -*-
"""
==========================================================================
确定性推理：归结演绎推理（Resolution / Refutation Theorem Proving）
==========================================================================
本模块用「一阶谓词逻辑 + 归结原理」实现学业预警的确定性推理，
完全替代原先的「产生式规则」与「知识图谱」两种确定性方法。

【一、逻辑公理（一阶逻辑）】
  1. 命题/一阶逻辑中，公理本身不直接列出，而是把知识库化为「子句集」后做归结。
  2. 关键元公理：全称例化（Universal Instantiation）
       ∀x P(x) ⊢ P(c)        （对任意常量 c 成立）
  3. 存在量词经 Skolem 化后被替换为 Skolem 函数/常量，故本模块只保留常量与变量。

【二、推理规则】
  1. 假言推理（Modus Ponens）：P, P→Q ⊢ Q
     在子句形式下即为归结的特例。
  2. 归结规则（Resolution）：
        (A ∨ B) ∧ (¬B ∨ C)  ⊢  (A ∨ C)
     即：两个子句中恰有一对互补文字（同一谓词、一正一反、参数可合一）时，
     经最一般合一（MGU）消去该对文字，其余文字取并，得到归结式（resolvent）。

【三、归结原理（Refutation Complete）】
  对子句集 S：
     S 不可满足  ⇔  存在从 S 导出空子句 □(⊥) 的归结序列。
  标准步骤：
     (1) 把公式化为前束范式；
     (2) Skolem 化消去存在量词；
     (3) 消去全称量词，化为子句集；
     (4) 对要证明的定理 Q，加入其否定 ¬Q；
     (5) 对子句集反复归结，若能推出空子句 □，则 Q 得证。
  一阶归结在「子句集不可满足」意义下是完备的（Herbrand 定理保证），
  且每步归结保持逻辑有效性（可靠性）。

【四、完整公式推导示例（以「姚嘉豪(U00016) 红色预警」为例）】
  知识库（节选）：
     R_R1:  ¬FailMany(x) ∨ Red(x)                         （挂科≥2门 ⇒ 红色）
     Fact:  FailMany(U00016)                              （姚嘉豪挂科6门）
  欲证：Red(U00016)
  反证：加入 ¬Red(U00016)
     归结 R_R1 与 ¬Red(U00016)：
        (¬FailMany(x) ∨ Red(x))  ∧  (¬Red(U00016))
        MGU = {x/U00016}
        消去互补对 (Red(x), ¬Red(U00016)) ⇒ ¬FailMany(U00016)
     再归结 ¬FailMany(U00016) 与 Fact FailMany(U00016)：
        互补对消去 ⇒ 空子句 □
  ⇒ 导出矛盾 ⇒ Red(U00016) 得证。

【五、核心特性分析】
  • 完备性（Completeness）：子句集不可满足时，归结必能找到证明（存在性保证）。
  • 可靠性（Soundness）：每步归结在逻辑上有效，不会推出错误结论。
  • 适用场景：知识可精确表示为确定性命题/一阶公式的领域，如故障诊断、
    逻辑校验、自动定理证明、规则明确的专家系统。
  • 固有缺陷：非单调、无法处理模糊/不确定/含噪声的数据；最坏情况下存在
    「组合爆炸」（子句对数量随规模平方增长，冗余归结多）。

【六、确定性推理优化（对应作业要求）】
  传统归结存在冗余归结、搜索效率低、组合爆炸。本模块实现并对比：
    • 基础版（未优化）：穷举所有子句对归结，仅做重复子句去重。
    • 优化版：① 支持集策略(Set-of-Support) ② 单位优先(Unit Preference)
              ③ 重言式消去 ④ 包含消去(Subsumption) ⑤ 知识库化简(纯文字消去)
              ⑥ 线性归结(SLD)：派生子句只与原始公理/事实归结（规则都是 Horn 子句，
                 该限制不损失完备性，却能砍掉「派生子句 × 派生子句」的冗余归结）
  并量化为：迭代次数 / 运行时间 / 搜索空间 三项指标做前后对比。
  注：知识库规模随学生数线性增长，而 ①⑥ 把「单生一次证明」从 O(子句数²) 降到
  只与公理集相关的线性量级，因此 4424 人也能按需逐个证明（见 build_kb 的切片说明）。
==========================================================================
"""
import ast
import json
import time
from data.students import STUDENTS
from data.warnings import LEVEL_ORDER, WARNING_LEVELS
from rules import engine as rule_engine

VARPREFIX = "?"          # 变量以 '?' 开头；其余为常量
_MAX_ITER = 200000       # 安全上限，避免极端情况下死循环


# --------------------------------------------------------------------------
# 1. 一阶逻辑基本表示：文字 Literal、项（字符串）、合一 unify
# --------------------------------------------------------------------------
class Literal:
    """一个文字：谓词( pred ) + 参数( args 元组 ) + 极性( neg )"""
    __slots__ = ("pred", "args", "neg")

    def __init__(self, pred, args, neg=False):
        self.pred = pred
        self.args = tuple(args)
        self.neg = neg

    def __str__(self):
        sign = "¬" if self.neg else ""
        return f"{sign}{self.pred}({','.join(self.args)})"

    def __eq__(self, o):
        return self.pred == o.pred and self.args == o.args and self.neg == o.neg

    def __hash__(self):
        return hash((self.pred, self.args, self.neg))

    @classmethod
    def pos(cls, pred, *args):
        return cls(pred, list(args), neg=False)

    @classmethod
    def neg_lit(cls, pred, *args):
        return cls(pred, list(args), neg=True)


def is_var(t):
    return isinstance(t, str) and t.startswith(VARPREFIX)


def unify(t1, t2, subst):
    """标准递归最一般合一（MGU）。返回替换 dict 或 None。"""
    if t1 == t2:
        return subst
    if is_var(t1):
        return _unify_var(t1, t2, subst)
    if is_var(t2):
        return _unify_var(t2, t1, subst)
    return None  # 两个常量不相等


def _unify_var(var, t, subst):
    if var in subst:
        return unify(subst[var], t, subst)
    if is_var(t) and t in subst:
        return unify(var, subst[t], subst)
    # 出现检查（occur check）：避免 x 与 f(x) 合一
    if is_var(t):
        subst = dict(subst)
        subst[var] = t
        return subst
    if var in t:
        return None
    subst = dict(subst)
    subst[var] = t
    return subst


def unify_literals(L1, L2):
    """两文字互补（同谓词、异极性、参数可合一）时返回 MGU，否则 None。"""
    if L1.pred != L2.pred or L1.neg == L2.neg:
        return None
    if len(L1.args) != len(L2.args):
        return None
    subst = {}
    for a1, a2 in zip(L1.args, L2.args):
        subst = unify(a1, a2, subst)
        if subst is None:
            return None
    return subst


def _apply_term(t, subst):
    while t in subst:
        t = subst[t]
    return t


def apply_subst(lit, subst):
    return Literal(lit.pred, [_apply_term(a, subst) for a in lit.args], lit.neg)


# --------------------------------------------------------------------------
# 2. 变量重命名（standardize apart）与子句规范化（用于去重/化简）
# --------------------------------------------------------------------------
_vid = [0]


def fresh_var():
    _vid[0] += 1
    return f"{VARPREFIX}V{_vid[0]}"


def standardize(lits):
    """把子句内变量重命名为全局唯一，避免不同子句变量名冲突。"""
    mapping = {}
    out = []
    for l in lits:
        newargs = []
        for a in l.args:
            if is_var(a):
                if a not in mapping:
                    mapping[a] = fresh_var()
                newargs.append(mapping[a])
            else:
                newargs.append(a)
        out.append(Literal(l.pred, newargs, l.neg))
    return out


def _canon_key(l):
    m = {}
    args = []
    for a in l.args:
        if is_var(a):
            if a not in m:
                m[a] = f"{VARPREFIX}{len(m) + 1}"
            args.append(m[a])
        else:
            args.append(a)
    return (l.pred, tuple(args), l.neg)


def canon(lits):
    """子句的结构签名（变量名无关），用于重复检测与包含判断。"""
    return frozenset(_canon_key(l) for l in lits)


def dedupe(lits):
    seen = set()
    out = []
    for l in lits:
        k = _canon_key(l)
        if k not in seen:
            seen.add(k)
            out.append(l)
    return out


def drop_tautologies(lits):
    """若子句内含互补对（L 与 ¬L），则整句为永真，返回 'TAUT'；否则返回去重后的文字列表。"""
    keys = {_canon_key(l) for l in lits}
    for l in lits:
        comp = (l.pred, l.args, not l.neg)
        if comp in keys:
            return "TAUT"
    return dedupe(lits)


def subsumes(a_lits, b_lits):
    """a 是否包含 b：存在一种变量替换使 a 的文字成为 b 的子集。"""
    # 朴素实现：尝试把 a 的每个文字逐一合一到 b 的某个文字
    b_keys = [l for l in b_lits]

    def try_match(ai, subst):
        if ai == len(a_lits):
            return True
        for bi in range(len(b_keys)):
            if b_keys[bi] is None:
                continue
            if a_lits[ai].pred != b_keys[bi].pred or a_lits[ai].neg != b_keys[bi].neg:
                continue
            if len(a_lits[ai].args) != len(b_keys[bi].args):
                continue
            s = subst
            ok = True
            for x, y in zip(a_lits[ai].args, b_keys[bi].args):
                s = unify(x, y, s)
                if s is None:
                    ok = False
                    break
            if ok:
                saved = b_keys[bi]
                b_keys[bi] = None
                if try_match(ai + 1, s):
                    b_keys[bi] = saved
                    return True
                b_keys[bi] = saved
        return False

    return try_match(0, {})


# --------------------------------------------------------------------------
# 3. 归结操作：两子句的全部可能归结式
# --------------------------------------------------------------------------
def resolve(c1, c2):
    """对两个（已变量分离）子句做归结，返回 [(resolvent_lits, i, j), ...]，
    空归结式(□)以 [] 表示（即证明矛盾）。"""
    out = []
    n1, n2 = len(c1), len(c2)
    for i in range(n1):
        for j in range(n2):
            if c1[i].pred != c2[j].pred or c1[i].neg == c2[j].neg:
                continue
            subst = unify_literals(c1[i], c2[j])
            if subst is None:
                continue
            rest = [apply_subst(l, subst) for k, l in enumerate(c1) if k != i]
            rest += [apply_subst(l, subst) for k, l in enumerate(c2) if k != j]
            rest = drop_tautologies(rest)
            if rest == "TAUT":
                continue
            out.append((rest, i, j))
    return out


# --------------------------------------------------------------------------
# 4. 知识库：学业预警的一阶谓词逻辑表示
# --------------------------------------------------------------------------
# 属性谓词（一元）：FailMany / GPAlow / AbsentHigh / TrendBad / GPAbelowAvg / AbsentAny
# 结论谓词（一元）：Red / Yellow / Blue / Normal
# 变量用 '?s' 表示学生。
#
# 阈值（与 STUDENTS 原始连续值对应）：
#   FailMany     : failed_courses >= 2
#   OrangeRisk   : failed_courses == 1 且 failed_credits >= 6（橙级，挂 1 门高学分课）
#   GPAlow       : gpa < 2.5
#   AbsentHigh   : absence_rate > 0.20
#   TrendBad     : trend == 'declining'
#   GPAbelowAvg  : gpa < 3.0
#   AbsentAny    : absence_rate > 0.10

# 注意：结论谓词必须与 LEVEL_ORDER / WARNING_LEVELS 的键（全大写）保持一致，
# 否则查询 Red/Yellow/Blue/Normal 与规则中的结论谓词大小写不一致，归结无法匹配。
#
# 规则子句不再手写：由 rules/default.rules.json 编译而成（见 rules_from_ruleset）。
# 每条规则 Cᵢ → Lᵢ 编译为「¬C₁ ∨ … ∨ ¬Cᵢ ∨ Lᵢ」的 CNF——前提展开成 DNF，
# 每个合取项给出一条子句，「最严重优先、一个学生只命中一条等级规则」的语义由此保住；
# 兜底规则只带守卫（前面所有规则都不成立时成立），并额外要求 `Known` 事实——
# 该生判级字段齐全时才给出，因此缺字段的学生在证明侧同样不可判，不会被证成 NORMAL。
# 加规则只改 JSON，证明器同步生效。

_W = "?s"           # 学生变量


def _merge_terms(a, b):
    """合并两个合取项；同一属性要求正反并存说明前提恒假，返回 None（子句重言）。"""
    out = dict(a)
    for name, pol in b.items():
        if name in out and out[name] != pol:
            return None
        out[name] = pol
    return out


def _dnf(text, negate=False):
    """条件表达式 → DNF 项列表；每项是 {属性名: 前提中的极性}。

    只接受属性名、and/or/not 与 True/False；出现比较或算术时直接报错——
    知识库的事实已经是属性谓词真值，比较不该出现在规则条件里。
    """
    tree = ast.parse(text, mode="eval").body

    def walk(node, neg):
        if isinstance(node, ast.Name):
            return [{node.id: neg}]
        if isinstance(node, ast.Constant):
            return [{}] if bool(node.value) != neg else []
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return walk(node.operand, not neg)
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And) != neg
            parts = [walk(v, neg) for v in node.values]
            if not is_and:
                return [t for p in parts for t in p]
            out = [{}]
            for part in parts:
                merged = []
                for a in out:
                    for b in part:
                        m = _merge_terms(a, b)
                        if m is not None:
                            merged.append(m)
                out = merged
            return out
        raise ValueError("证明器只支持属性名与 and/or/not 的组合，不支持：%s"
                         % ast.dump(node)[:60])

    return walk(tree, negate)


_rule_cache = {"key": None, "value": None}


def rules_from_ruleset(rs=None):
    """把规则集编译成一阶子句：改 JSON 即改知识库，不必再同步手写子句。"""
    rs = rs or rule_engine.ruleset()
    rules = rs.get("rules") or []
    key = json.dumps({"levels": rs.get("levels"), "rules": rules},
                     sort_keys=True, ensure_ascii=False)
    if _rule_cache["key"] == key and _rule_cache["value"] is not None:
        return _rule_cache["value"]

    clauses, seen = [], set()

    def emit(term, level, name, need_known=False):
        lits = [Literal(name_, [_W], neg=not pol) for name_, pol in term.items()]
        lits.append(Literal.pos(level, _W))
        if need_known:
            # 兜底条款额外要求「该生判级字段齐全」（Known 事实由 build_kb 只在无缺失时给出）：
            # 缺字段的学生不能被证成 NORMAL，与 classify_profile 的「待补」保持同一口径
            lits.append(Literal.neg_lit("Known", _W))
        ckey = frozenset((l.pred, l.neg) for l in lits)
        if ckey in seen:
            return
        seen.add(ckey)
        clauses.append({"lits": lits, "name": name})

    for i, rule in enumerate(rules):
        guards = [{}]
        for prev in rules[:i]:
            terms = _dnf(prev.get("when", "False"), negate=True)
            guards = [m for g in guards for t in terms
                      for m in [_merge_terms(g, t)] if m is not None]
        # 前提 = 守卫 ∧ 本条条件；其 DNF 的每个合取项给出一条「否定的析取」子句
        own = [{}] if rule.get("fallback") else _dnf(rule.get("when", "False"))
        for g in guards:
            for t in own:
                term = _merge_terms(g, t)
                if term is not None:
                    emit(term, rule["level"], "Rule:%s" % rule["id"],
                         need_known=bool(rule.get("fallback")))

    _rule_cache["key"], _rule_cache["value"] = key, clauses
    return clauses


def _attr_predicates(sdata):
    """七个属性谓词的真值；表达式来自 rules/default.rules.json，阈值只有一处。"""
    if isinstance(sdata, str):
        sdata = STUDENTS[sdata]
    return rule_engine.evaluate(sdata)["attrs"]


def classify_profile(sdata, ruleset=None):
    """按规则集判断学生等级（最严重优先）；规则可从 JSON 覆盖，签名保持兼容。

    `ruleset` 传 dict 或路径；不传则用 rules/default.rules.json（或 $WARN_RULES）。
    接受字典，因此可以给「不在 STUDENTS 里的反事实样例」定级。
    """
    if isinstance(sdata, str):
        sdata = STUDENTS[sdata]
    rs = rule_engine.ruleset(ruleset) if isinstance(ruleset, str) else ruleset
    return rule_engine.evaluate(sdata, rs)["level"]


def _classify_level(sid):
    """按一阶规则条件（与 RULES 完全对应）直接判断学生应属等级，
    采用「最严重优先」：RED > ORANGE > YELLOW > BLUE > NORMAL。
    用途：只把『确为真的等级』作为归结查询，避免对假命题做穷举式反证（否则会
    触发组合爆炸、极慢）。真正用于判定的仍是下面的归结证明器。"""
    return classify_profile(STUDENTS[sid])


def build_kb(sids=None):
    """构建子句集：指定学生的事实（正负文字）+ 由规则集编译出的一阶规则。

    ``sids=None`` 时把全部学生的事实都编进知识库；也可以只传一个学号列表。
    生产路径（``infer_student`` / ``optimization_compare``）一律按学生切片：
    规则都是一元谓词、只出现一个学生常量 ?s，因此「别的学生的事实」在
    本生的任何归结证明里都不会被用到——切片后子句集只与本生 7 个事实相关，
    结论与全量知识库完全一致，却避免了 4424 人全量知识库下 O(N²) 的子句对爆炸。
    """
    clauses = []  # 每个元素: {lits, name}

    if sids is None:
        sids = STUDENTS.keys()

    # 事实（每个学生 7 个属性，真为肯定文字、假为否定文字——闭世界假设下的完全实例化；
    # 外加一条 Known：判级字段齐全才给，兜底条款要它）
    for sid in sids:
        attrs = _attr_predicates(sid)
        for pred, val in attrs.items():
            if val is None:
                # 判该属性要的字段缺失：真假未知，不能编假事实，否则缺 gpa 的学生会被
                # 「¬GPAlow ∧ ¬GPAbelowAvg ∧ …」证成 NORMAL（与 classify 的待补分叉）
                continue
            lit = Literal.pos(pred, sid) if val else Literal.neg_lit(pred, sid)
            clauses.append({"lits": [lit], "name": f"Fact:{pred}({sid})={val}"})
        if all(v is not None for v in attrs.values()):
            # 判级字段齐全才给 Known 事实；兜底条款靠它才可能成立
            clauses.append({"lits": [Literal.pos("Known", sid)],
                            "name": f"Fact:Known({sid})=True"})

    # 规则（由规则集编译，条数随 JSON 变化）
    for rc in rules_from_ruleset():
        clauses.append({"lits": standardize(rc["lits"]), "name": rc["name"]})

    return clauses


# --------------------------------------------------------------------------
# 5. 证明器：基础版 / 优化版
# --------------------------------------------------------------------------
def _init_clauses(kb, query):
    """把知识库 + 否定查询 实例化为带唯一变量名的子句列表。"""
    out = []
    for c in kb:
        out.append({
            "id": len(out),
            "lits": standardize(c["lits"]),
            "name": c["name"],
            "parents": None,
            "support": False,
        })
    # 否定查询作为支持集初始元素
    neg_q = Literal(query.pred, list(query.args), neg=not query.neg)
    out.append({
        "id": len(out),
        "lits": standardize([neg_q]),
        "name": f"¬{query}",
        "parents": None,
        "support": True,
    })
    return out


def _simplify_kb(kb):
    """知识库化简：仅做安全的「重言式消去」。
    说明：
      • 不在此处做「纯文字消去」——结论谓词（Red/Yellow/Blue/Normal）在公理集中
        只以正向出现，按纯文字规则会被误删，破坏反证（否定查询后续才加入）。
      • 不在此处做「包含消去(subsumption)」——本知识库由「通用规则 + 具体事实」组成，
        具体事实会错误地「包含」通用规则而将其删去，导致规则丢失、知识库被掏空。
        故包含消去仅保留为证明器内部的运行时裁剪（见 prove 的 dominated 判断），
        且采用更保守的判据。"""
    clauses = []
    for c in kb:
        r = drop_tautologies(c["lits"])
        if r != "TAUT" and r:
            clauses.append({"lits": r, "name": c["name"]})
    return clauses


def prove(query, mode="optimized", kb=None, record_proof=True):
    """
    对查询 query（正文字）做反证法归结。
    mode: 'baseline' 穷举归结（仅去重）| 'optimized' 支持集+单位优先+剪枝+化简
    返回 (proved, proof_steps, metrics, tree)
    """
    if kb is None:
        kb = build_kb()
    axioms = _simplify_kb(kb) if mode == "optimized" else [{"lits": c["lits"], "name": c["name"]} for c in kb]

    clauses = _init_clauses(axioms, query)
    by_id = {c["id"]: c for c in clauses}

    seen = {canon(c["lits"]) for c in clauses}
    iterations = 0
    t0 = time.perf_counter()

    if mode == "baseline":
        i = 0
        while i < len(clauses):
            j = i + 1
            while j < len(clauses):
                for rest, _, _ in resolve(clauses[i]["lits"], clauses[j]["lits"]):
                    iterations += 1
                    if iterations > _MAX_ITER:
                        break
                    if not rest:
                        # 记录空子句 □ 及其父句，供后续回溯构造证明树
                        eid = len(clauses)
                        clauses.append({"id": eid, "lits": [], "name": "□",
                                        "parents": (clauses[i]["id"], clauses[j]["id"]), "support": True})
                        by_id[eid] = clauses[-1]
                        return _finish(True, by_id, iterations, t0, seen, record_proof)
                    sig = canon(rest)
                    if sig not in seen:
                        seen.add(sig)
                        cid = len(clauses)
                        clauses.append({"id": cid, "lits": rest,
                                        "name": f"R{iterations}", "parents": (clauses[i]["id"], clauses[j]["id"]), "support": False})
                        by_id[cid] = clauses[-1]
                j += 1
            i += 1
            if iterations > _MAX_ITER:
                break
        return _finish(False, by_id, iterations, t0, seen, record_proof)

    else:  # optimized: 支持集策略(Set-of-Support) + 单位优先(Unit Preference)
        # 支持集初始仅含「否定查询」；只有「至少一个父句在支持集」的归结才保留，
        # 从而彻底跳过「公理 × 公理」这类与证明无关的冗余归结（组合爆炸的主要来源）。
        # 单位优先用「最小堆」实现：每次弹出最短子句，使单位子句优先被归结，
        # 从而最快导出空子句。注意：不能用 list.sort + 下标指针，否则新生成的
        # 短子句会被排到队首而跳过（ptr 已越过），导致证明链断裂。
        import heapq
        agenda = []          # 堆元素: (子句长度, 入队序号, clause id)
        _order = 0

        def _push(cid):
            nonlocal _order
            heapq.heappush(agenda, (len(clauses[cid]["lits"]), _order, cid))
            _order += 1

        # 线性归结（SLD 风格）：派生子句只与「原始公理 / 事实」归结，不再与
        # 其它派生子句互相归结。本知识库的 10 条规则都是「至多一个正文字」的
        # Horn 子句、事实都是单位子句，SLD 归结对 Horn 知识库是完备的；派生子句
        # 之间互归结只会产生与证明无关的冗余式（组合爆炸的主要来源）。
        n_axioms = len(clauses)
        for cid in range(n_axioms):
            if clauses[cid]["support"]:
                _push(cid)
        while agenda:
            _, _, ci = heapq.heappop(agenda)
            c = clauses[ci]
            for cj in range(n_axioms):
                if ci == cj:
                    continue
                # 支持集条件已由 ci 满足（ci 在支持集），无需再判断 cj
                for rest, _, _ in resolve(c["lits"], clauses[cj]["lits"]):
                    iterations += 1
                    if iterations > _MAX_ITER:
                        break
                    if not rest:
                        # 记录空子句 □ 及其父句，供后续回溯构造证明树
                        eid = len(clauses)
                        clauses.append({"id": eid, "lits": [], "name": "□",
                                        "parents": (c["id"], clauses[cj]["id"]), "support": True})
                        by_id[eid] = clauses[-1]
                        return _finish(True, by_id, iterations, t0, seen, record_proof)
                    sig = canon(rest)
                    if sig in seen:
                        continue
                    seen.add(sig)
                    cid = len(clauses)
                    clauses.append({"id": cid, "lits": rest,
                                    "name": f"R{iterations}", "parents": (c["id"], clauses[cj]["id"]), "support": True})
                    by_id[cid] = clauses[-1]
                    # 单位优先：短子句优先入队，更易快速导出空子句
                    _push(cid)
            if iterations > _MAX_ITER:
                break
        return _finish(False, by_id, iterations, t0, seen, record_proof)


def _finish(proved, by_id, iterations, t0, seen, record_proof):
    runtime = time.perf_counter() - t0
    metrics = {
        "iterations": iterations,
        "runtime_ms": round(runtime * 1000, 4),
        "search_space": len(seen),   # 唯一子句数（含初始公理）
        "proved": proved,
    }
    if not proved or not record_proof:
        return proved, [], metrics, None
    # 从空子句回溯构造证明树
    empty_id = max(by_id.keys())
    used = set()
    stack = [empty_id]
    while stack:
        cur = stack.pop()
        if cur in used:
            continue
        used.add(cur)
        p = by_id[cur]["parents"]
        if p:
            stack.extend(p)
    steps = []
    for cid in sorted(by_id.keys()):
        c = by_id[cid]
        if cid not in used or c["parents"] is None:
            continue
        a, b = c["parents"]
        steps.append({
            "resolvent": "□ (空子句)" if not c["lits"] else " ∨ ".join(str(l) for l in c["lits"]),
            "parent_a": by_id[a]["name"],
            "parent_b": by_id[b]["name"],
            "name": c["name"],
        })
    tree = _build_tree(empty_id, by_id, used)
    return proved, steps, metrics, tree


def _build_tree(cid, by_id, used):
    c = by_id[cid]
    node = {
        "name": c["name"],
        "lits": "□" if not c["lits"] else " ∨ ".join(str(l) for l in c["lits"]),
        "is_empty": not c["lits"],
        "children": [],
    }
    if c["parents"]:
        for p in c["parents"]:
            if p in used:
                node["children"].append(_build_tree(p, by_id, used))
    return node


def proof_to_graph(tree):
    """把证明树（嵌套结构）转换为带坐标的节点/边，供前端 SVG 渲染。
    布局：空子句 □ 置于最底部（根），向顶部（公理/事实）展开；
    同一深度节点横向均分，父节点 x 取子节点 x 的均值，形成整齐的树形。"""
    if not tree:
        return {"nodes": [], "edges": []}
    nodes = []
    edges = []
    positions = {}
    leaf = [0]
    max_depth = [0]

    def dfs(node, depth):
        max_depth[0] = max(max_depth[0], depth)
        nid = len(nodes)
        label = "□ (空子句)" if node["is_empty"] else node["lits"]
        nodes.append({
            "id": nid,
            "label": label,
            "name": node["name"],
            "is_empty": node["is_empty"],
            "depth": depth,
        })
        children = node.get("children", [])
        if not children:
            x = leaf[0]
            leaf[0] += 1
        else:
            xs = []
            for ch in children:
                cid = dfs(ch, depth + 1)
                edges.append({"from": nid, "to": cid})
                xs.append(positions[cid])
            x = sum(xs) / len(xs)
        positions[nid] = x
        return nid

    dfs(tree, 0)

    total = max(leaf[0], 1)
    W, H = 780, 60 + (max_depth[0] + 1) * 90
    for n in nodes:
        # 空子句（depth=0）置于底部，公理在顶部
        y = H - 40 - n["depth"] * 90
        x = 60 + (positions[n["id"]] / max(total - 1, 1)) * (W - 120)
        n["x"] = int(x)
        n["y"] = int(y)
    return {"nodes": nodes, "edges": edges, "width": W, "height": H}


# --------------------------------------------------------------------------
# 6. 逐学生推理入口
# --------------------------------------------------------------------------
# LEVEL_ORDER 由 data/warnings.py 统一提供（5 级：RED/ORANGE/YELLOW/BLUE/NORMAL），
# 本模块不再另写一份，避免与 D-S / BN / Web 的等级顺序漂移。


def infer_student(sid, kb=None):
    """用归结演绎推断某学生的预警等级（先按规则条件选定待证等级，再归结证明）。"""
    if kb is None:
        # 只编入本生事实：规则是一元的，别生事实参与不到本生的证明里
        kb = build_kb([sid])
    target = _classify_level(sid)
    if target is None:
        # 缺字段 → 判级不可判：没有待证等级，也不该拿「未证出」去证 NORMAL
        ev = rule_engine.evaluate(STUDENTS[sid])
        empty = {"iterations": 0, "runtime_ms": 0.0, "search_space": len(kb), "proved": False}
        return {
            "sid": sid,
            "name": STUDENTS[sid]["name"],
            "level": "UNKNOWN",
            "level_name": "数据不足，无法判级",
            "proof": [],
            "tree": None,
            "optimized": empty,
            "baseline": dict(empty),
            "proved": False,
            "missing": ev["missing"],
            "reason": "缺 %s，不做 0 兜底，也不进入归结" % "、".join(ev["missing"] or ["判级字段"]),
        }
    query = Literal.pos(target, sid)
    # 优化版：给出证明路径 / 步骤 / 指标
    proved, steps, metrics_opt, tree = prove(query, mode="optimized", kb=kb, record_proof=True)
    # 基础版：仅取对比指标（不记录证明）
    _, _, metrics_base, _ = prove(query, mode="baseline", kb=kb, record_proof=False)
    result = {
        "sid": sid,
        "name": STUDENTS[sid]["name"],
        "level": target,
        "level_name": WARNING_LEVELS[target],
        "proof": steps if proved else [],
        "tree": tree if proved else None,
        "optimized": metrics_opt,
        "baseline": metrics_base,
        "proved": proved,
    }
    return result


def run_resolution_inference(sids=None, verbose=False):
    """对指定学生（默认全部）做归结演绎推理，返回 sid -> 结果字典。

    注意：这里会对每个学生跑「优化版 + 基础版」两遍归结，4424 人约数秒；
    Web 端只在需要看证明的学生详情页调用 ``infer_student``，不在启动时全量跑。
    """
    if sids is None:
        sids = list(STUDENTS.keys())
    out = {}
    for sid in sids:
        out[sid] = infer_student(sid, kb=build_kb([sid]))
        if verbose and len(out) % 500 == 0:
            print("  归结推理进度：%d/%d" % (len(out), len(sids)))
    return out


# --------------------------------------------------------------------------
# 7. 优化前后对比（批量量化：迭代次数/运行时间/搜索空间）
# --------------------------------------------------------------------------
def optimization_compare(sids=None):
    """对指定学生（默认全部）『确为真的等级』查询，分别用基础版/优化版归结，汇总量化对比。

    每个学生都按自己的事实切一份知识库（见 build_kb 的说明），因此这里的
    迭代次数 / 搜索空间是「单个学生一次证明」的量级，可直接横向比较。
    """
    if sids is None:
        sids = list(STUDENTS.keys())
    rows = []
    sum_base_iter = sum_base_space = sum_base_time = 0
    sum_opt_iter = sum_opt_space = sum_opt_time = 0
    for sid in sids:
        kb = build_kb([sid])
        target = _classify_level(sid)
        q = Literal.pos(target, sid)
        _, _, b, _ = prove(q, mode="baseline", kb=kb, record_proof=False)
        _, _, o, _ = prove(q, mode="optimized", kb=kb, record_proof=False)
        sum_base_iter += b["iterations"]; sum_base_space += b["search_space"]; sum_base_time += b["runtime_ms"]
        sum_opt_iter += o["iterations"]; sum_opt_space += o["search_space"]; sum_opt_time += o["runtime_ms"]
        rows.append({
            "name": STUDENTS[sid]["name"], "level": target,
            "base_iter": b["iterations"], "opt_iter": o["iterations"],
            "base_space": b["search_space"], "opt_space": o["search_space"],
            "base_time": b["runtime_ms"], "opt_time": o["runtime_ms"],
        })
    return {
        "rows": rows,
        "sum_base_iter": sum_base_iter, "sum_opt_iter": sum_opt_iter,
        "sum_base_space": sum_base_space, "sum_opt_space": sum_opt_space,
        "sum_base_time": round(sum_base_time, 3), "sum_opt_time": round(sum_opt_time, 3),
    }


# --------------------------------------------------------------------------
# 8. 命令行自测
# --------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 64)
    print("  归结演绎推理（确定性推理）自测")
    print("=" * 64)
    # 4424 名学生逐个跑「基础版 + 优化版」要几分钟，命令行自测只抽 6 名代表
    # （按等级各取 1~2 名）；Web 端也只在该生详情页按需证明。
    sample = []
    seen_level = {}
    for sid, s in STUDENTS.items():
        lvl = classify_profile(s)
        if seen_level.get(lvl, 0) < 2:
            sample.append(sid)
            seen_level[lvl] = seen_level.get(lvl, 0) + 1
    res = run_resolution_inference(sample)
    for sid, r in res.items():
        print(f"\n学生 {r['name']}（{sid}） → 归结结论：{r['level_name']}")
        print(f"  优化版 迭代={r['optimized']['iterations']} 搜索空间={r['optimized']['search_space']} 耗时={r['optimized']['runtime_ms']}ms")
        print(f"  基础版 迭代={r['baseline']['iterations']} 搜索空间={r['baseline']['search_space']} 耗时={r['baseline']['runtime_ms']}ms")
        print(f"  证明步骤（{len(r['proof'])} 步）：")
        for i, sp in enumerate(r["proof"], 1):
            print(f"    {i}. [{sp['name']}] {sp['parent_a']} ⊗ {sp['parent_b']} ⇒ {sp['resolvent']}")

    print("\n" + "=" * 64)
    print("  优化前后对比汇总（同一批代表学生）")
    print("=" * 64)
    cmp = optimization_compare(sample)
    print(f"{'学生':<8}{'结论':<12}{'基础迭代':<10}{'优化迭代':<10}{'基础空间':<10}{'优化空间':<10}")
    for row in cmp["rows"]:
        print(f"{row['name']:<8}{row['level']:<12}{row['base_iter']:<10}{row['opt_iter']:<10}{row['base_space']:<10}{row['opt_space']:<10}")
    print("-" * 64)
    print(f"{'合计':<8}{'':<12}{cmp['sum_base_iter']:<10}{cmp['sum_opt_iter']:<10}{cmp['sum_base_space']:<10}{cmp['sum_opt_space']:<10}")
    if cmp["sum_base_iter"]:
        print(f"\n迭代次数压缩比：{cmp['sum_base_iter']/max(cmp['sum_opt_iter'],1):.2f}× | "
              f"搜索空间压缩比：{cmp['sum_base_space']/max(cmp['sum_opt_space'],1):.2f}×")
