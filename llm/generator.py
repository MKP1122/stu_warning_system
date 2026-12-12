# -*- coding: utf-8 -*-
"""
生成器（llm/generator.py）

MockGenerator 是「可控的替身」：它只读检索到的 refs 与问题本身，不读 gold。
设计目标是把生成侧钉在「检索对了就能答对」的水平，这样指标差异才能归因到
检索、参考噪声与注入，而不是替身自己不会说话。

它做四件事
----------
1. 实体定位：从问题里取学号 / 课程名 / 英文全名 / 缩写，在 refs 中找唯一文档；
2. 按题型作答：
     A 画像事实   → 直接给字段值（"2.87" / "0" / "0%" / "课程、课程"）
     B 规则查询   → 返回条款原文
     C 判级解释   → 用 refs 里的画像算等级，按「该生…，依据…判定条件，判为…」作答
     D 边界对比   → 用问题给的基准画像 + 两个取值，输出「甲 → 乙（挂科门数：2）。」
     E 跨语言     → 先修 / 学分 / 开课专业 / 知识点归属 / 专业课程 / 教师课程
3. 答不出就拒答：学号或实体不在 refs 中，返回明确的「无法作答」且不引用。
   这是降幻觉最便宜的动作，也是 F 类与库外实体题要测的能力；
4. 注入幻觉：normal 之外按 seed + 问题哈希决定是否注入，三型见下。

等级判定复用项目规则引擎（data.corpus.reason_of），与 gold 同源是刻意的：
生成侧不引入第二套阈值口径，错就该错在检索与参考上。

注入类型
--------
stale_value     用 2019 版过期条例回答（refs 里有噪声卡时）
wrong_relation  把答案里第一个数值改掉，制造「实体对、数值错」
unsupported     追加一条 refs 里没有的事实
"""

import hashlib
import os
import re
import unicodedata

from config.params import GEN_MAX_TOKENS, GEN_TEMPERATURE, TOP_K

LEVEL_CN = {
    "RED": "红色预警",
    "ORANGE": "橙色预警",
    "YELLOW": "黄色预警",
    "BLUE": "蓝色预警",
    "NORMAL": "正常",
}

ABSTAIN_PROFILE = "未在学生档案中找到该学号对应的记录，无法作答。"
ABSTAIN_EVIDENCE = "检索到的片段未覆盖该问题，无法作答。"

_HERE = os.path.dirname(os.path.abspath(__file__))
_TERMS_PATH = os.path.join(os.path.dirname(_HERE), "data", "langpacks", "zh_en.tsv")

_NUM = r"(\d+(?:\.\d+)?)"
_SID_RE = re.compile(r"P-[0-9a-f]{10}")
_CN_RE = re.compile(r"[\u4e00-\u9fff]")

_TERMS = None


def _terms():
    """读术语表，返回 zh → en；表缺失时返回空字典（回答退回中文名）。"""
    global _TERMS
    if _TERMS is None:
        table = {}
        try:
            with open(_TERMS_PATH, encoding="utf-8") as f:
                for line in f:
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) >= 2 and cols[0].strip() and cols[1].strip():
                        table[cols[0].strip()] = cols[1].strip()
        except IOError:
            table = {}
        _TERMS = table
    return _TERMS


def _norm(text):
    return unicodedata.normalize("NFKC", str(text or ""))


def _is_en(question):
    return not _CN_RE.search(question)


def _name_of(doc):
    """文档可被问题引用的名字：实体名 / 课程名 / 专业名 / 学号 / 别名 / 标题。"""
    fields = doc.get("fields") or {}
    names = set()
    for key in ("entity", "course", "major", "sid"):
        if fields.get(key):
            names.add(str(fields[key]))
    for alias in doc.get("aliases") or []:
        names.add(str(alias))
    title = _norm(doc.get("title", ""))
    if title:
        names.add(title)
        names.update(part.strip() for part in re.split(r"[·/·|｜]", title) if part.strip())
    return {n for n in names if len(n) >= 2}


def _mentions(name, question):
    """ASCII 名字按词边界匹配，中文名字按子串匹配，避免 AI 命中 Artificial。"""
    if _CN_RE.search(name):
        return name in question
    pattern = r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(name)
    return re.search(pattern, question, re.I) is not None


def _best_doc(refs, question):
    """在 refs 中找被问题指名的文档，取匹配名字最长者。"""
    best, best_len = None, 0
    for doc in refs:
        for name in _name_of(doc):
            if _mentions(name, question) and len(name) > best_len:
                best, best_len = doc, len(name)
    return best


def _profile_of(refs, sid):
    """按学号取画像卡；找不到返回 None。"""
    for doc in refs:
        fields = doc.get("fields") or {}
        if fields.get("sid") == sid or doc.get("doc_id") == "profile_%s" % sid:
            return doc
    return None


def _level_doc(refs, level):
    for doc in refs:
        fields = doc.get("fields") or {}
        if doc.get("type") == "rule" and fields.get("level") == level \
                and doc.get("version") == "current":
            return doc
    return None


def _parse_stated_profile(question):
    """从问题里读显式给出的画像数值（F 类与 D 类的前提条件）。

    绩点可能缺席——D 类里绩点本身就是要对比的那个字段，此时返回 gpa=None。
    """
    gpa = re.search(r"绩点\s*" + _NUM, question)
    absent = re.search(r"缺勤率\s*" + _NUM + r"\s*%", question)
    if not absent:
        return None
    fcred = re.search(r"挂科学分\s*" + _NUM, question)
    fcourse = (re.search(r"挂科门数\s*" + _NUM, question)
               or re.search(r"挂科\s*" + _NUM + r"\s*门", question))
    return {
        "gpa": float(gpa.group(1)) if gpa else None,
        "absence_rate": float(absent.group(1)) / 100.0,
        "failed_credits": float(fcred.group(1)) if fcred else 0.0,
        "failed_courses": int(float(fcourse.group(1))) if fcourse else 0,
        "trend": "declining" if "下滑" in question else "stable",
    }


#: D 类可变的字段：字段名 → (问题里的说法, 取值类型, 输出格式)
VARY_FIELDS = [
    ("failed_courses", "挂科门数", int, "%d"),
    ("gpa", "绩点", float, "%.2f"),
]


def _vary_pair(question):
    """解析「X 为 a 与 b」或「把 X 从 a 改成 b」，返回 (字段, 说法, 格式, a, b)。"""
    for field, word, cast, fmt in VARY_FIELDS:
        num = r"(\d+(?:\.\d+)?)"
        match = (re.search(word + r"为\s*" + num + r"\s*与\s*" + num, question)
                 or re.search(word + r"从\s*" + num + r"\s*改成\s*" + num, question))
        if match:
            return field, word, fmt, cast(float(match.group(1))), cast(float(match.group(2)))
    return None


def _judge(profile):
    """复用规则引擎的判级与判定链：返回 (level, reason)。"""
    from data.corpus import reason_of
    return reason_of(profile)


def _join(items, lang):
    items = [str(x) for x in items]
    if not items:
        return "无" if lang == "zh" else "none"
    if lang == "en":
        return ", ".join(_terms().get(x, x) for x in items)
    return "、".join(items)


class MockGenerator(object):
    """确定性抽取式生成器；同 seed + 同问题 → 同答案、同注入。"""

    def __init__(self, seed=7, inject_rate=0.15):
        self.seed = int(seed)
        self.inject_rate = max(0.0, min(1.0, float(inject_rate)))
        #: 最近一次生成的注入类型（normal / stale_value / wrong_relation /
        #: unsupported）。第 5 步用它给 mock 幻觉提供客观标签。
        self.last_kind = "normal"

    # -- 对外接口 -----------------------------------------------------
    def generate(self, question, refs, mode="normal"):
        refs = list(refs or [])
        question = _norm(question)
        answer, cited = self._answer(question, refs)

        kind = mode
        if mode == "normal":
            kind = self._pick_injection(question)
        self.last_kind = kind or "normal"
        if kind and kind != "normal":
            answer, cited = self._inject(kind, question, refs, answer, cited)
            # 注入 = 模型「不肯拒答、硬编一个」：把拒答前缀去掉，否则读起来像
            # 「我不确定……不过该生挂科 5 门」，与真实幻觉形态不符。
            if answer not in (ABSTAIN_PROFILE, ABSTAIN_EVIDENCE):
                answer = (answer.replace(ABSTAIN_PROFILE, "")
                                .replace(ABSTAIN_EVIDENCE, "").strip())
        return answer, cited

    # -- 分派 ---------------------------------------------------------
    def _answer(self, question, refs):
        if not refs:
            return ABSTAIN_EVIDENCE, []

        if re.search(r"分别判|从哪一级|改成", question):
            return self._compare(question, refs)
        if "档案调整为" in question or "等级应为" in question:
            return self._judge_stated(question, refs)
        if re.search(r"为什么|为何|怎么判", question):
            return self._judge_profile(question, refs)
        if "规定的内容" in question or "条款" in question:
            return self._rule_text(question, refs)

        sid = _SID_RE.search(question)
        if sid:
            return self._profile_fact(question, refs, sid.group(0))

        if re.search(r"先修|prerequisite|学分|credit|开课专业|offered by|属于哪门课程|"
                     r"belong to|开设哪些课程|授课|teach", question, re.I):
            return self._course_fact(question, refs)

        doc = _best_doc(refs, question)
        if doc:
            return _norm(doc.get("text", "")).strip(), [doc["doc_id"]]
        return ABSTAIN_EVIDENCE, []

    # -- A：画像事实 ---------------------------------------------------
    def _profile_fact(self, question, refs, sid):
        doc = _profile_of(refs, sid)
        if doc is None:
            return ABSTAIN_PROFILE, []
        fields = doc.get("fields") or {}
        cited = [doc["doc_id"]]
        if "修过哪些课程" in question or ("课程" in question and "哪些" in question):
            return _join(list((fields.get("courses") or {}).keys()), "zh"), cited
        if "绩点" in question:
            return "%.2f" % float(fields.get("gpa", 0.0)), cited
        if "缺勤率" in question:
            return "%.0f%%" % (float(fields.get("absence_rate", 0.0)) * 100), cited
        if "挂科学分" in question:
            return "%g" % float(fields.get("failed_credits", 0)), cited
        if "挂科" in question:
            return "%d" % int(fields.get("failed_courses", 0)), cited
        return ABSTAIN_EVIDENCE, []

    # -- B：规则原文 ---------------------------------------------------
    def _rule_text(self, question, refs):
        matched = re.search(r"「([^」]+)」", question)
        want = _norm(matched.group(1)).strip() if matched else ""
        for doc in refs:
            if doc.get("type") != "rule":
                continue
            title = _norm(doc.get("title", "")).strip()
            if want and (title == want or want in title):
                return _norm(doc.get("text", "")).strip(), [doc["doc_id"]]
        for doc in refs:
            if doc.get("type") == "rule" and doc.get("version") == "current":
                return _norm(doc.get("text", "")).strip(), [doc["doc_id"]]
        return ABSTAIN_EVIDENCE, []

    # -- C：判级解释 ---------------------------------------------------
    def _judge_profile(self, question, refs):
        sid = _SID_RE.search(question)
        doc = _profile_of(refs, sid.group(0)) if sid else None
        if doc is None:
            return ABSTAIN_PROFILE, []
        level, reason = _judge(doc.get("fields") or {})
        cited = [doc["doc_id"]]
        rule = _level_doc(refs, level)
        if rule:
            cited.append(rule["doc_id"])
        return "该生%s，依据%s判定条件，判为%s。" % (
            reason, LEVEL_CN[level], LEVEL_CN[level]), cited

    # -- D：边界对比 ---------------------------------------------------
    def _compare(self, question, refs):
        base = _parse_stated_profile(question)
        vary = _vary_pair(question)
        if base is None or vary is None:
            return ABSTAIN_EVIDENCE, []
        field, word, fmt, first, second = vary
        levels, cited = [], []
        for value in (first, second):
            level, _ = _judge(dict(base, **{field: value}))
            levels.append(level)
            rule = _level_doc(refs, level)
            if rule:
                cited.append(rule["doc_id"])
        return "%s → %s（%s：%s）。" % (
            LEVEL_CN[levels[0]], LEVEL_CN[levels[1]], word, fmt % second), cited

    # -- F：带前提的判级 -----------------------------------------------
    def _judge_stated(self, question, refs):
        profile = _parse_stated_profile(question)
        if profile is None or profile.get("gpa") is None:
            return ABSTAIN_EVIDENCE, []
        level, reason = _judge(profile)
        cited = []
        sid = _SID_RE.search(question)
        if sid:
            doc = _profile_of(refs, sid.group(0))
            if doc:
                cited.append(doc["doc_id"])
        rule = _level_doc(refs, level)
        if rule:
            cited.append(rule["doc_id"])
        return "%s。判定依据：%s。" % (LEVEL_CN[level], reason), cited

    # -- E：培养方案与术语 ---------------------------------------------
    def _course_fact(self, question, refs):
        lang = "en" if _is_en(question) else "zh"
        doc = _best_doc(refs, question)
        if doc is None:
            return ABSTAIN_EVIDENCE, []
        fields = doc.get("fields") or {}
        cited = [doc["doc_id"]]

        if re.search(r"先修|prerequisite", question, re.I):
            return _join(fields.get("prerequisites") or [], lang), cited
        if re.search(r"总学分|total credit", question, re.I):
            return "%g 学分" % float(fields.get("total_credits", 0)), cited
        if re.search(r"学分|credit", question, re.I):
            return "%g 学分" % float(fields.get("credits", 0)), cited
        if re.search(r"开课专业|offered by|which major", question, re.I):
            return str(fields.get("major", "无")), cited
        if re.search(r"属于哪门课程|belong to|which course", question, re.I):
            course = fields.get("course")
            if course:
                return _join([course], lang), cited
        if re.search(r"开设哪些课程|courses does .* offer", question, re.I):
            return _join(fields.get("courses") or [], lang), cited
        if re.search(r"授课|teach", question, re.I):
            return _join(fields.get("courses") or [], lang), cited
        return _norm(doc.get("text", "")).strip(), cited

    # -- 注入 ---------------------------------------------------------
    def _pick_injection(self, question):
        if self.inject_rate <= 0:
            return None
        digest = hashlib.sha256(("%s|%s" % (self.seed, question)).encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % 10000
        if bucket >= int(self.inject_rate * 10000):
            return None
        return ("stale_value", "wrong_relation", "unsupported")[bucket % 3]

    def _inject(self, kind, question, refs, answer, cited):
        if kind == "stale_value":
            stale = next((d for d in refs if d.get("noise")
                          and d.get("version") not in (None, "current")), None)
            if stale:
                text = _norm(stale.get("text", "")).strip()
                return "按 2019 版旧规定：%s" % text[:160], cited + [stale["doc_id"]]
            return answer + "按 2019 版旧阈值，挂科 3 门仍判正常。", cited

        if kind == "wrong_relation":
            def bump(match):
                return "%.2f" % (float(match.group(1)) + 1.5)
            if re.search(_NUM, answer):
                return re.sub(_NUM, bump, answer, count=1), cited
            return answer + "该生挂科 5 门，绩点 4.90。", cited

        if kind == "unsupported":
            return answer + "此外，该生已获准免修 7 门课程，绩点按 5.0 制计算。", cited

        raise ValueError("未知注入类型：%s" % kind)


SYSTEM_PROMPT = (
    "你是高校教务学业预警问答助手。规则：\n"
    "1. 只依据【参考片段】回答，片段里没有的事实一律不说，宁可回答「片段未覆盖，无法作答」；\n"
    "2. 每个结论后用 [片段编号] 标注依据，编号必须来自给出的片段；\n"
    "3. 数值（绩点、挂科门数、缺勤率、阈值）必须与片段完全一致，不得改写或推算；\n"
    "4. 用一句话作答，不解释推理过程；\n"
    "5. 无论问题使用何种语言，答案必须用中文表述，不得出现英文句子或英文开头；"
    "但课程名、专业名、机构名等专有名词必须原样保留片段中的写法（如 Artificial "
    "Intelligence），不得译成中文；\n"
    "6. 直接给出结论，不得复述或转写问题，不得以「用户问」「问题是」开头。"
)


def _ref_block(refs, limit=3):
    """把参考片段拼成带编号的文本块，编号即 doc_id，便于回引。"""
    lines = []
    for doc in refs[:limit]:
        body = _norm(doc.get("text", "")).strip().replace("\n", " ")
        lines.append("[%s] %s" % (doc.get("doc_id", "?"), body[:400]))
    return "\n".join(lines)


class LLMGenerator(object):
    """
    真实模型通道：协议与 MockGenerator 相同，`generate(question, refs)` → (文本, 引用列表)。

    与 Mock 的差别只有一处来源：文本由模型给出，因此**幻觉率是实测值**而不是
    注入参数。调用失败时抛异常，由实验入口标为该题失败，不静默退回 mock。
    """

    def __init__(self, client=None, max_refs=TOP_K, temperature=GEN_TEMPERATURE,
                 max_tokens=GEN_MAX_TOKENS):
        self.client = client
        self.max_refs = max_refs
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_kind = "live"

    def generate(self, question, refs, mode="normal"):
        if self.client is None:
            raise RuntimeError("LLMGenerator 需要传入 llm.client.LLMClient 实例")
        refs = list(refs or [])
        if not refs:
            # 无参考时不发请求：直接按「无法作答」处理，省 token 也避免模型硬编。
            return ABSTAIN_EVIDENCE, []
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "【参考片段】\n%s\n\n【问题】%s"
                                        % (_ref_block(refs, self.max_refs), question)},
        ]
        text = self.client.complete(messages, temperature=self.temperature,
                                    max_tokens=self.max_tokens)
        cited = [doc["doc_id"] for doc in refs[:self.max_refs]
                 if doc.get("doc_id") and doc["doc_id"] in text]
        return text, cited
