# -*- coding: utf-8 -*-
"""
==========================================================================
R4 LLM 辅助评估：作业要求 3 的三项职责
==========================================================================
硬约束：**模型不能直接输出答案，只能给搜索树节点的评估值**。
provider 的三个方法都只回「维度名 → (评分, 置信度)」的数值二元组，
任何含实体 / 答案 / 自由文本语义的字段都会被 _sanitize_scores() 拒绝；
输入只有已走三元组（动作评估额外给一个候选动作），不单独传 goal，
也不要求模型判断答案对错。

  ① 动作合法性校验   evaluate_action(state, action, graph) -> dict
     provider.score_action() 给「语义合法性 / 类型匹配 / 目标推进」三维评估值，
     经 D-S 融合成 legality；再与**不依赖 LLM 的符号硬校验**（关系类型签名
     + 三元组 ∈ 图谱）取交集才放行。软评估 + 硬约束双层：幻觉 provider 把
     编造边打成高分也过不了硬校验。LLMActionPolicy 把该判定注入 MCTS；
     validate_action()/allow() 仍返回原来的布尔硬判定（数值口径不变）。

  ② 路径 reward 打分  score_path(path) / score_node(state) -> dict
     provider.score_path() 给「逻辑自洽 / 简洁无冗余 / 语义相关」三维评估值，
     D-S 融合成综合可信度，作为搜索树节点评估值；经 __call__ 注入 A* 的
     value_net（f 相等时 tie-break），经 reward() 注入 MCTS 的 reward_fn。

  ③ 推理自然语言解释  explain(path, score) -> str / explain_detail() -> dict
     provider.score_explanation() 给「链清晰度 / 事实依据 / 充分性」三维评估值，
     由本地模板把这些**数值**连同已有三元组渲染成自然语言。模型不生成自由
     文本（防夹带答案），解释里的实体全部来自 path，逐跳可追溯；
     explain_detail() 同时返回评估值与 no_answer_leak（无答案泄漏）判定。

D-S 证据融合：把 LLM 幻觉表达成「未知」
------------------------------------------
识别框架 Ω={GOOD, BAD}：{GOOD} 支持这条路径、{BAD} 反对、Ω 表示弃权。
每个维度的 (score s, confidence c) 转成
  m({GOOD}) = s·c,  m({BAD}) = (1−s)·c,  m(Ω) = 1−c
模型没把握时质量落到 Ω，而不是被硬归一成支持或反对。

  • dempster：标准 Dempster 归一化（复用 uncertainty_reasoning.combine_two），
    高冲突下会放大极端证据（Zadeh 悖论），一个幻觉维度就能把结论带偏。
  • yager（默认）：在同一 Dempster 交集规则基础上把冲突质量归入 Ω，
    维度互相矛盾时结论退向「未知」而不是被最吵的证据绑架。
  • 源折扣（与 yager 联用，默认开）：离群证据源按 Shafer 折扣转入 Ω。
    标准 Dempster 模式不启用折扣，便于对照高冲突下的失真。

与搜索层的解耦
--------------
本模块不 import search 包。LLMAssistant 以鸭子类型适配三个注入点：
  __call__(state, graph)      → A* 的 value_net
  allow(state, action, graph) → MCTS 的 policy（符号硬判定）
  reward(path, won)           → MCTS 的 reward_fn
CompositePolicy 可把 LLM 语义校验与专家剪枝叠加。

LLM 来源
--------
默认 MockProvider：纯确定性、零依赖、可复现，保证离线也能跑完整实验。
真实 LLM 通过 OpenAICompatibleProvider 接入（OpenAI 兼容 /chat/completions），
配置全部走环境变量：LLM_ENDPOINT / LLM_MODEL / LLM_API_KEY / LLM_TIMEOUT /
LLM_ENABLE_THINKING / LLM_REASONING_EFFORT / LLM_INSECURE；密钥不写进源码、
不打印明文。python experiments.py --live 才真正发请求；不带 --live 全程离线。
provider 记录 last_ok / last_error / calls，明确区分「真的调通了」与
「静默退化成弃权」，不让网络失败假扮成评估结论。
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict

# 允许 `python llm/assist.py` 单独运行：把项目根补进 sys.path，
# 使 uncertainty_reasoning / data 等顶层模块在两种运行方式下都能 import。
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from uncertainty_reasoning import THETA_SET, belief, combine_two, plausibility

# ---------------- 路径评价的识别框架 ----------------
GOOD, BAD = "GOOD", "BAD"
F_GOOD = frozenset((GOOD,))
F_BAD = frozenset((BAD,))
OMEGA = frozenset((GOOD, BAD))

# 三项职责各自的评估维度。provider 对每个维度只回 (评分, 置信度) 两个数值。
DIMENSIONS = ("logic", "concise", "relevance")                    # ② 路径 reward
ACTION_DIMS = ("legality", "type_fit", "progress")                # ① 动作合法性
EXPLAIN_DIMS = ("clarity", "grounding", "sufficiency")            # ③ 自然语言解释
DIM_CN = {"logic": "逻辑自洽", "concise": "简洁无冗余", "relevance": "语义相关",
          "legality": "语义合法性", "type_fit": "类型匹配", "progress": "目标推进",
          "clarity": "链清晰度", "grounding": "事实依据", "sufficiency": "充分性"}
ALL_DIMS = DIMENSIONS + ACTION_DIMS + EXPLAIN_DIMS

# provider 输出中不允许出现的语义：模型不得给答案、实体、路径补全或自由文本。
# 三项职责共用这一份黑名单，保证「只给搜索树节点评估值」是接口层的硬约束。
FORBIDDEN_HINTS = ("answer", "entity", "entities", "goal", "candidate",
                   "next", "final", "result", "text", "explanation",
                   "narrative", "reasoning", "content", "sentence",
                   "conclusion", "response", "label")

# 本项目当前使用的真实 LLM：阿里云百炼 MaaS 专属部署。
# 端点与模型 code 不是密钥，可内置为默认值；API key 一律由环境变量提供。
DEFAULT_LLM_ENDPOINT = (
    "https://llm-6lf2g6hiwn653y3o.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
DEFAULT_LLM_MODEL = "deepseek-v4.1-flash"     # 百炼 DeepSeek-V4.1-Flash


def _clip(x):
    return min(max(float(x), 0.0), 1.0)


def _label(fs):
    if fs == OMEGA:
        return "Ω(未知)"
    if fs == F_GOOD:
        return "可信"
    if fs == F_BAD:
        return "不可信"
    return "∨".join(sorted(fs))


# ================= provider 抽象 =================

class MockProvider:
    """
    默认评估器：用路径自身的结构特征模拟 LLM 的三组多视角打分。

    三个方法一一对应作业要求 3 的三项职责，都只回「维度名 → (评分, 置信度)」：
      score_path(triples)            → ② 路径 reward（DIMENSIONS）
      score_action(triples, action)  → ① 动作合法性（ACTION_DIMS）
      score_explanation(triples)     → ③ 解释充分性（EXPLAIN_DIMS）

    完全确定性、不联网、不随机，因此同一输入永远得到同一组分数，
    R2/R3 的可复现性断言不会被 LLM 环节破坏。
    注意：输入只有三元组序列（动作评估额外给一个候选三元组），
    **没有 goal**，模型无从知道答案。
    """

    CORE_RELATIONS = ("选修", "先修", "包含知识点", "属于课程",
                      "授课", "授课教师", "开设", "所属专业")

    def score_path(self, triples):
        t = [tuple(x) for x in triples]
        if not t:
            # 空路径无可评估内容 → 三个维度全部弃权（c=0 ⇒ 质量全给 Ω）
            return {d: (0.5, 0.0) for d in DIMENSIONS}

        # 逻辑自洽：链条是否首尾相接、是否走了回头路（简单路径）
        continuity = (sum(1 for i in range(len(t) - 1)
                          if t[i][2] == t[i + 1][0]) / max(len(t) - 1, 1))
        # 不能用 heads/tails 集合的交集算「重复」：中间实体天然既是上一跳
        # 的尾、又是下一跳的头，那样会把完全正常的链误判成有冗余。
        entity_seq = [t[0][0]] + [x[2] for x in t]
        uniq = len(set(entity_seq)) / float(len(entity_seq))
        logic = 0.5 * continuity + 0.5 * uniq
        # 简洁性：跳数越多越可能有冗余，重复实体直接扣分
        concise = max(0.0, 1.0 - 0.12 * max(len(t) - 2, 0)) * uniq
        # 语义相关：关系是否属于图谱里的核心推理关系
        core = sum(1 for x in t if x[1] in self.CORE_RELATIONS) / float(len(t))
        relevance = 0.55 + 0.45 * core

        return {
            "logic": (logic, 0.85 if continuity > 0.99 else 0.55),
            "concise": (concise, 0.80),
            "relevance": (relevance, 0.75 if core > 0.99 else 0.50),
        }

    def score_action(self, triples, action):
        """① 只评价「把候选动作接在链尾」是否合理；action=(头, 关系, 尾)。"""
        t = [tuple(x) for x in triples]
        h, rel, tail = tuple(action)
        # 首尾相接：候选头必须等于链尾（空链时等于起始实体）
        connected = 1.0 if (t[-1][2] if t else h) == h else 0.0
        # 简单路径：新尾实体不应回到已访问实体
        visited = ({t[0][0]} | {x[2] for x in t}) if t else set()
        fresh = 0.0 if (tail in visited or tail == h) else 1.0
        core = 1.0 if rel in self.CORE_RELATIONS else 0.4
        return {
            "legality": (0.5 * connected + 0.3 * core + 0.2 * fresh,
                         0.85 if connected > 0.99 else 0.50),
            "type_fit": (0.6 * connected + 0.4 * core, 0.80),
            "progress": (0.6 * fresh + 0.4 * connected, 0.75),
        }

    def score_explanation(self, triples):
        """③ 只评价「这条链能否被解释清楚」，绝不生成解释文字。"""
        t = [tuple(x) for x in triples]
        if not t:
            return {d: (0.5, 0.0) for d in EXPLAIN_DIMS}
        continuity = (sum(1 for i in range(len(t) - 1)
                          if t[i][2] == t[i + 1][0]) / max(len(t) - 1, 1))
        core = sum(1 for x in t if x[1] in self.CORE_RELATIONS) / float(len(t))
        return {
            "clarity": (0.6 * continuity + 0.4 * core, 0.85),
            "grounding": (0.55 + 0.45 * core, 0.80),
            "sufficiency": (min(1.0, 0.45 + 0.18 * len(t)), 0.75),
        }


class HallucinatingProvider(MockProvider):
    """
    模拟 LLM 幻觉：对某一个维度给出极端错误且「异常自信」的打分。

    dim 可取 ALL_DIMS 中任一维度，因此三项职责都能做抗幻觉对照；
    只用于 R6 的抗幻觉实验，默认路径不会用到它。
    """

    def __init__(self, dim="relevance", score=0.02, confidence=0.95):
        if dim not in ALL_DIMS:
            raise ValueError("幻觉维度必须是 %s" % (ALL_DIMS,))
        self.dim = dim
        self.score = _clip(score)
        self.confidence = _clip(confidence)

    def _inject(self, out):
        if self.dim in out:
            out[self.dim] = (self.score, self.confidence)
        return out

    def score_path(self, triples):
        return self._inject(dict(super(HallucinatingProvider, self).score_path(triples)))

    def score_action(self, triples, action):
        return self._inject(dict(
            super(HallucinatingProvider, self).score_action(triples, action)))

    def score_explanation(self, triples):
        return self._inject(dict(
            super(HallucinatingProvider, self).score_explanation(triples)))


def normalize_endpoint(raw):
    """
    把端点统一成完整的 /chat/completions URL。

    阿里云百炼 MaaS 兼容端点（以及 OpenAI SDK 的 base_url）通常给到
    .../compatible-mode/v1 这一层，直接 POST 会 404；这里自动补全，
    用户填 base URL 或完整 URL 都能用。

    返回 (规范化后的 URL, 是否发生了补全)。
    """
    u = (raw or "").strip().rstrip("/")
    if not u:
        return "", False
    if u.endswith("/chat/completions"):
        return u, False
    return u + "/chat/completions", True


class OpenAICompatibleProvider:
    """
    真实 LLM 接口（OpenAI 兼容 /chat/completions，默认不启用）。

    契约：三个方法都只回「固定维度 → 两个数值」的 JSON，任何实体/答案/
    自由文本字段在接口层被 _sanitize_scores 拦下。配置走环境变量，
    API key 不写进源码。三项职责共用 _evaluate() 这一个调用通道。

    网络/证书/解析异常退化为「完全弃权」(c=0)，既不编造答案也不阻断搜索；
    但会同时置 last_error，上层可用 last_ok 明确判断是否真的调通了模型，
    避免把「请求失败」误读成「模型认为这条路径不可信」。
    """

    PATH_PROMPT = (
        "你是推理路径评估器。只根据给出的三元组序列，评估这条推理链本身的质量。"
        "严格只输出 JSON：{\"logic\":[评分,置信度],\"concise\":[评分,置信度],"
        "\"relevance\":[评分,置信度]}，每个数在 0 到 1 之间。"
        "禁止输出答案实体、禁止补全路径、禁止输出任何解释文字。"
    )
    ACTION_PROMPT = (
        "你是搜索树动作评估器。只根据已走三元组与一个候选动作，评估把该动作"
        "接在链尾是否合理。严格只输出 JSON：{\"legality\":[评分,置信度],"
        "\"type_fit\":[评分,置信度],\"progress\":[评分,置信度]}，"
        "每个数在 0 到 1 之间。禁止输出答案实体、禁止补全后继动作、"
        "禁止输出任何解释文字。"
    )
    EXPLAIN_PROMPT = (
        "你是推理链解释质量评估器。只根据给出的三元组序列，评估这条链是否"
        "可被清晰解释。严格只输出 JSON：{\"clarity\":[评分,置信度],"
        "\"grounding\":[评分,置信度],\"sufficiency\":[评分,置信度]}，"
        "每个数在 0 到 1 之间。禁止输出答案实体、禁止生成解释文字、"
        "禁止输出任何自由文本。"
    )
    PROMPT = PATH_PROMPT              # 兼容旧引用

    def __init__(self, endpoint=None, model=None, api_key=None, timeout=None,
                 insecure=None):
        # 配置只从环境变量/显式参数取，密钥不写进源码、不写进文档。
        raw = (endpoint if endpoint is not None
               else os.environ.get("LLM_ENDPOINT", DEFAULT_LLM_ENDPOINT))
        self.endpoint_raw = raw.strip()
        self.endpoint, self.endpoint_completed = normalize_endpoint(raw)
        self.model = (model or os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)).strip()
        self.api_key = (api_key if api_key is not None
                        else os.environ.get("LLM_API_KEY", "").strip())
        # deepseek-v4.1-flash：百炼 DeepSeek-V4.1 系列模型；该系列 enable_thinking
        # 合法值为 true/false，推理力度可用 reasoning_effort 调。
        # 默认不传任何私有思考参数，让模型按自身默认运行 —— 换模型/换部署都不会
        # 再因参数取值校验（如旧部署的 restricted to True）撞 HTTP 400。
        # 显式控制：LLM_ENABLE_THINKING=0 关 / 1 开 / none 不传（默认）。
        self.thinking = os.environ.get("LLM_ENABLE_THINKING", "none").strip().lower()
        # 可选推理力度：该系列支持 low / high / max（默认 high），low 可明显省 reasoning token。
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT", "").strip().lower()
        try:
            self.timeout = float(timeout if timeout is not None
                                 else os.environ.get("LLM_TIMEOUT", 60))
        except (TypeError, ValueError):
            self.timeout = 60.0
        if insecure is None:
            insecure = os.environ.get("LLM_INSECURE", "").strip().lower() in (
                "1", "true", "yes", "on")
        self.insecure = bool(insecure)
        # 调用状态：用于区分「真的调通了」与「静默退化成弃权」
        self.calls = 0
        self.last_ok = False
        self.last_error = None
        self.last_latency = None
        self.last_http_status = None      # HTTP 状态码（仅失败时有值）
        self.last_api_message = ""        # 服务端 error.message，401 时的真正原因
        self.last_api_code = ""           # 服务端 error.code，如 invalid_api_key
        # token 用量：直接累计服务端 usage，避免靠字符数猜。
        # reasoning_tokens 是思考模型的大头，单独记一笔（部分端点不返回该字段）。
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0, "reasoning_tokens": 0}
        self.usage_calls = 0              # 返回了 usage 的响应次数

    def _accumulate_usage(self, body):
        u = body.get("usage")
        if not isinstance(u, dict):
            return
        try:
            p = int(u.get("prompt_tokens") or 0)
            c = int(u.get("completion_tokens") or 0)
            t = int(u.get("total_tokens") or (p + c))
        except (TypeError, ValueError):
            return
        det = u.get("completion_tokens_details") or {}
        r = 0
        if isinstance(det, dict):
            try:
                r = int(det.get("reasoning_tokens") or 0)
            except (TypeError, ValueError):
                r = 0
        self.usage["prompt_tokens"] += p
        self.usage["completion_tokens"] += c
        self.usage["total_tokens"] += t
        self.usage["reasoning_tokens"] += r
        self.usage_calls += 1

    @property
    def configured(self):
        return bool(self.endpoint and self.model)

    @property
    def key_hint(self):
        """只显示密钥前后各几位，便于确认已配置又不泄漏。"""
        if not self.api_key:
            return "(未设置)"
        k = self.api_key
        return "%s…%s（长度 %d）" % (k[:4], k[-4:], len(k)) if len(k) > 10 else "(已设置)"

    def _abstain(self, dims=DIMENSIONS):
        """完全弃权：各维度置信度都给 0 ⇒ 全部质量落到 Ω(未知)。"""
        return {d: (0.5, 0.0) for d in dims}

    def _evaluate(self, prompt, user_obj, dims):
        """三项职责共用的调用通道：只放行 dims 指定维度的数值，其余一律拒绝。"""
        self.calls += 1
        self.last_ok = False
        self.last_error = None
        self.last_latency = None
        self.last_http_status = None
        self.last_api_message = ""
        self.last_api_code = ""
        if not self.configured:
            self.last_error = "缺少环境变量 LLM_ENDPOINT / LLM_MODEL"
            return self._abstain(dims)

        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(
                    user_obj, ensure_ascii=False)},
            ],
            "temperature": 0,
        }
        if self.thinking in ("none", "skip", ""):
            pass                                # 默认：不传私有参数，模型按自身默认运行
        elif self.thinking in ("0", "false", "no", "off"):
            body["enable_thinking"] = False
        else:
            body["enable_thinking"] = True
        if self.reasoning_effort in ("low", "medium", "high", "max", "minimal", "xhigh"):
            body["reasoning_effort"] = self.reasoning_effort
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.endpoint, data=payload,
                                     headers=headers, method="POST")

        # 默认开启 TLS 证书校验；仅当端点使用自签证书且显式设置
        # LLM_INSECURE=1 时才关闭，避免无谓地降低安全性。
        ctx = None
        if self.insecure:
            import ssl
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE

        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout,
                                        context=ctx) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            self.last_latency = time.time() - t0
            # 无论后面解析是否成功，只要拿到响应就记用量（失败请求也可能计费）
            self._accumulate_usage(body)
            message = body["choices"][0]["message"]
            text = message.get("content") or ""
            if not isinstance(text, str) or not text.strip():
                # 强制思考的部署有时把思考过程与最终答案都放进 reasoning_content，
                # 只留空 content。此时改从它抽取（_extract_json 会取最后一个合法
                # 且含评估维度的 JSON，不会误拿思考过程里的示例）。
                text = message.get("reasoning_content") or ""
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    "模型 content / reasoning_content 都为空，可用字段：%s；"
                    "可设 LLM_ENABLE_THINKING=none 不传思考参数，或检查 reasoning_effort 取值"
                    % ",".join(sorted(message.keys())))
            # 两道关：容错抽取 JSON → 契约校验（越界字段照样拒绝）
            obj = _extract_json(text, dims)
            scores = _sanitize_scores(_normalize_scores(obj, dims), dims)
            self.last_ok = True
            return {d: scores[d] for d in dims}
        except urllib.error.HTTPError as exc:
            # HTTP 错误必须读响应体：urllib 默认只给 "HTTP Error 401"，
            # 而服务端会把「没带 key」与「key 无效」写在 error.message 里。
            if self.last_latency is None:
                self.last_latency = time.time() - t0
            self.last_http_status = exc.code
            detail = ""
            try:
                err = json.loads(exc.read().decode("utf-8", "ignore")).get("error", {})
                self.last_api_message = str(err.get("message", ""))
                self.last_api_code = str(err.get("code", ""))
                if self.last_api_message:
                    detail = " | 服务端：%s%s" % (
                        self.last_api_message,
                        " (%s)" % self.last_api_code if self.last_api_code else "")
            except Exception:
                pass
            self.last_error = "HTTP %d: %s%s" % (exc.code, exc.reason, detail)
            return self._abstain(dims)
        except Exception as exc:
            if self.last_latency is None:
                self.last_latency = time.time() - t0
            self.last_error = "%s: %s" % (type(exc).__name__, str(exc)[:220])
            return self._abstain(dims)

    # ---- ② 路径 reward 打分 ----
    def score_path(self, triples):
        return self._evaluate(self.PATH_PROMPT,
                              {"triples": [list(x) for x in triples]},
                              DIMENSIONS)

    # ---- ① 动作合法性校验（候选动作之外不含 goal）----
    def score_action(self, triples, action):
        return self._evaluate(self.ACTION_PROMPT,
                              {"triples": [list(x) for x in triples],
                               "action": list(action)},
                              ACTION_DIMS)

    # ---- ③ 解释质量评估（不生成解释文字）----
    def score_explanation(self, triples):
        return self._evaluate(self.EXPLAIN_PROMPT,
                              {"triples": [list(x) for x in triples]},
                              EXPLAIN_DIMS)


def validate_api_key(key):
    """
    发请求前先做密钥格式体检，避免把「示例占位符」当真密钥发出去。

    HTTP header 只能承载 latin-1 字符，中文占位符会直接抛 UnicodeEncodeError，
    比 401 更难排查；这里提前拦下并给出可操作的提示。
    返回 (是否合法, 原因)。
    """
    k = key or ""
    if "<" in k or ">" in k:
        return False, "含有尖括号 < >，说明示例占位符没有被替换"
    if not k.isascii():
        return False, "含有中文/非 ASCII 字符，HTTP 请求头无法编码"
    if re.search(r"\s", k):
        return False, "含有空格或换行（复制密钥时容易多带一个）"
    if re.search(r"(your|xxx|placeholder|example|replace|demo|example_key)",
                 k, re.I):
        return False, "看起来仍是示例文字，不是真实密钥"
    if len(k) < 8:
        return False, "长度过短（%d 字符），密钥可能没复制完整" % len(k)
    return True, ""


def build_provider_from_env():
    """从环境变量构造真实 provider；配置不全时返回 (None, 原因)，不静默回退 mock。"""
    p = OpenAICompatibleProvider()
    if not p.configured:
        return None, "缺少环境变量 LLM_ENDPOINT / LLM_MODEL"
    # 公网服务必须有密钥；本地代理（127.0.0.1 / localhost）允许留空。
    local = ("127.0.0.1" in p.endpoint or "localhost" in p.endpoint)
    if not p.api_key and not local:
        return None, ("未设置环境变量 LLM_API_KEY："
                      "  $env:LLM_API_KEY = \"sk-1234567890abcdef\"（换成真实密钥）")
    if p.api_key:
        ok, why = validate_api_key(p.api_key)
        if not ok:
            return None, ("LLM_API_KEY 格式不对：%s。"
                          "正确写法是把控制台复制的真实密钥整段贴进双引号，"
                          "不带尖括号、不带中文说明、不带空格" % why)
    return p, None


# 真实模型常见毛病的容错：```json 围栏、解释性前后缀、中文维度名、数字写成字符串
_DIM_ALIASES = {
    "logic": ("逻辑自洽", "逻辑", "logical", "coherence"),
    "concise": ("简洁无冗余", "简洁", "simplicity", "brevity"),
    "relevance": ("语义相关", "相关", "语义", "relevant", "related"),
    "legality": ("语义合法性", "合法性", "validity", "legal"),
    "type_fit": ("类型匹配", "类型", "type", "type_match"),
    "progress": ("目标推进", "推进", "advance", "progress_score"),
    "clarity": ("链清晰度", "清晰度", "clear", "clearness"),
    "grounding": ("事实依据", "依据", "evidence", "support"),
    "sufficiency": ("充分性", "充分", "sufficient", "adequacy"),
}


def _dim_keys(dims):
    """某组维度的合法键名（英文维名 + 中文名 + 别名），供 JSON 抽取使用。"""
    keys = set()
    for d in dims:
        keys.add(d)
        keys.add(DIM_CN.get(d, ""))
        keys.update(_DIM_ALIASES.get(d, ()))
    keys.discard("")
    return keys


def _extract_json(text, dims=DIMENSIONS):
    s = text.strip()
    # 部分部署模型把 <think>...</think> 思考段混进正文，先剥掉。
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    # 围栏只去标记、不截断内容，避免把围栏后面的最终答案一起丢掉。
    if "```" in s:
        s = s.replace("```json", "```").replace("```", "")

    # 按花括号配对抽出所有 JSON 对象。强制思考的部署常在思考过程里写示例
    # JSON、末尾才是最终答案，因此从后往前取，并优先选含评估维度键的对象。
    candidates, start = [], s.find("{")
    while start >= 0:
        depth, end = 0, -1
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end < 0:
            break
        try:
            candidates.append(json.loads(s[start:end + 1]))
        except (ValueError, TypeError):
            pass
        start = s.find("{", end + 1)
    if not candidates:
        raise ValueError("模型回复中没有可解析的 JSON 对象")

    dim_keys = {str(k).lower() for k in _dim_keys(dims)}
    def has_dims(obj):
        return isinstance(obj, dict) and bool(
            {str(k).lower() for k in obj.keys()} & dim_keys)
    good = [c for c in candidates if has_dims(c)]
    return (good or candidates)[-1]


def _normalize_scores(obj, dims=None):
    """补上中文/别名维度键；保留原键，让 _sanitize_scores 的越界检查继续生效。"""
    if not isinstance(obj, dict):
        raise TypeError("模型回复必须是 JSON 对象")
    out = dict(obj)
    for dim, aliases in _DIM_ALIASES.items():
        if dims is not None and dim not in dims:
            continue
        if dim in out:
            continue
        for a in aliases:
            if a in obj:
                out[dim] = obj[a]
                break
    return out


# ================= provider 输出净化（模型不给答案的硬保证）=================

def _sanitize_scores(raw, dims=DIMENSIONS):
    """
    只放行 dims 指定维度的数值 (score, confidence)，丢弃/拒绝其它一切内容。

    三项职责共用这一道边界：即使某个 provider 想回传答案实体或自由文本，
    也会在这里被拦下，never reaches 搜索层。
    """
    if not isinstance(raw, dict):
        raise TypeError("provider 必须返回 dict，收到 %s" % type(raw).__name__)
    for key in raw:
        low = str(key).lower()
        if any(h in low for h in FORBIDDEN_HINTS):
            raise ValueError("provider 不得输出答案/实体类字段：%s" % key)

    out = {}
    for dim in dims:
        val = raw.get(dim, (0.5, 0.0))
        if isinstance(val, dict):
            s, c = val.get("score", 0.5), val.get("confidence", 0.5)
        elif isinstance(val, (tuple, list)) and len(val) == 2:
            s, c = val[0], val[1]
        elif isinstance(val, (int, float)):
            s, c = val, 0.5
        else:
            raise ValueError("维度 %s 的评估值必须是数值，收到 %r" % (dim, val))
        # 真实模型偶尔把数字写成字符串；统一转 float，但不放宽类型边界。
        try:
            s, c = float(s), float(c)
        except (TypeError, ValueError):
            raise ValueError("维度 %s 只能返回数值评分/置信度" % dim)
        out[dim] = (_clip(s), _clip(c))
    return out


# ================= D-S 组合（路径框架）=================

def mass_of(score, confidence):
    """(评分, 置信度) → 一条 mass 证据；没把握的质量落到 Ω(未知)。"""
    s, c = _clip(score), _clip(confidence)
    return {F_GOOD: s * c, F_BAD: (1.0 - s) * c, OMEGA: 1.0 - c}


def discount_outlier(scores, masses, dims=DIMENSIONS, gap=0.60, lam=0.70):
    """
    证据源可靠性处理：找出疑似幻觉维度并做 Shafer 折扣。

    判据：某维度评分与「其余维度评分的中位数」差距超过 gap，说明它和
    其它视角严重不一致——单个幻觉源的典型特征。干净路径上三维度分歧
    通常只有零点几（如简洁性略低），不会触发。三项职责各自的维度组共用。

    折扣：m'(A) = (1−lam)·m(A)，m'(Ω) += lam。质量总和仍为 1，
    被折掉的部分全部变成「未知」，不会凭空变成支持或反对。

    返回 (折扣后的 masses, 被折扣的维度名或 None)。
    """
    if len(masses) < 3:
        return list(masses), None
    vals = [scores[d][0] for d in dims]
    bad_i, worst = None, 0.0
    for i in range(len(vals)):
        others = sorted(vals[j] for j in range(len(vals)) if j != i)
        med = (others[len(others) // 2] if len(others) % 2
               else (others[len(others) // 2 - 1] + others[len(others) // 2]) / 2.0)
        dev = abs(vals[i] - med)
        if dev > gap and dev > worst:
            bad_i, worst = i, dev
    if bad_i is None:
        return list(masses), None

    out = []
    for i, m in enumerate(masses):
        if i != bad_i:
            out.append(dict(m))
            continue
        d = {A: v * (1.0 - lam) for A, v in m.items()}
        d[OMEGA] = d.get(OMEGA, 0.0) + lam
        out.append(d)
    return out, dims[bad_i]


def _dempster_raw(m1, m2):
    """Dempster 交集规则的未归一化结果（与 combine_two 内部同源）。"""
    raw = {}
    for A, a in m1.items():
        for B, b in m2.items():
            inter = A & B
            if inter:
                raw[inter] = raw.get(inter, 0.0) + a * b
    return raw


def _combine_step(m1, m2, conflict_to_ignorance):
    """一次两两组合，返回 (融合后的 mass, 本次冲突质量)。"""
    raw = _dempster_raw(m1, m2)
    conflict = max(0.0, 1.0 - sum(raw.values()))
    if conflict_to_ignorance:
        # Yager 式：冲突不归一化掉，而是归入「未知」，抗单源幻觉
        out = dict(raw)
        out[OMEGA] = out.get(OMEGA, 0.0) + conflict
        return out, conflict
    # 标准 Dempster：直接复用原项目的组合规则
    if conflict >= 1.0 - 1e-12:
        return {OMEGA: 1.0}, conflict
    out = combine_two(m1, m2)
    # 边界：原模块在完全冲突时返回它自己识别框架的「全未知」，映射回 Ω
    return {(OMEGA if A == THETA_SET else A): v for A, v in out.items()}, conflict


def combine_path_masses(masses, conflict_to_ignorance=True):
    """
    融合多条证据源。返回 (combined_mass, max_conflict)。

    不用 uncertainty_reasoning.combine_all：它假定的是另一个识别框架，
    放到路径二元框架上会把所有焦元判成冲突。这里从第一条证据起两两组合，
    规则本身仍是 Dempster（见 _combine_step）。
    """
    if not masses:
        return {OMEGA: 1.0}, 0.0
    cur = dict(masses[0])
    conflicts = []
    for m in masses[1:]:
        cur, conf = _combine_step(cur, m, conflict_to_ignorance)
        conflicts.append(conf)
    return cur, max(conflicts, default=0.0)


def path_pignistic(m):
    """路径框架专用的 BetP：Ω 的质量平分给 GOOD/BAD。"""
    bet = {GOOD: 0.0, BAD: 0.0}
    for B, v in m.items():
        if not B:
            continue
        for x in B:
            if x in bet:
                bet[x] += v / len(B)
    return bet


# ================= 对外主类 =================

class LLMAssistant:
    """
    R4 辅助智能体：作业要求 3 的三项职责 + A*/MCTS 三个注入点。

      evaluate_action() / score_path() / explain_detail()  → 三项职责
      __call__() / allow() / reward()                      → 搜索层注入
    """

    def __init__(self, provider=None, graph=None, conflict_to_ignorance=True,
                 source_discount=True, action_threshold=0.35):
        self.provider = provider or MockProvider()
        self.graph = graph
        self.conflict_to_ignorance = bool(conflict_to_ignorance)
        # 源折扣属于稳健融合策略，只在「冲突归未知」模式下启用；
        # 标准 Dempster 模式保持原样，便于对照高冲突下的失真。
        self.source_discount = bool(source_discount) and self.conflict_to_ignorance
        self.mode = "yager" if self.conflict_to_ignorance else "dempster"
        # ① 软评估放行阈值：LLM 可信度低于它即视为「该动作不可信」。
        self.action_threshold = float(action_threshold)
        self.signatures = {}
        self._triple_set = set()
        self._cache = {}
        if graph is not None:
            self._build_signatures(graph)

    # ---- 数据驱动的符号硬校验（不依赖 LLM）----
    def _build_signatures(self, graph):
        """统计每种关系允许出现的 (头类型, 尾类型) 组合，并缓存真实三元组集合。"""
        sig = defaultdict(set)
        for h, r, t in graph.triples:
            sig[r].add((graph.type_of(h), graph.type_of(t)))
        self.signatures = dict(sig)
        self._triple_set = set(graph.triples)

    # ---- 三项职责共用的 D-S 融合 ----
    def _fuse(self, scores, dims):
        """把一组 (评分, 置信度) 融合成节点评估值；三个职责口径完全一致。"""
        masses = [mass_of(scores[d][0], scores[d][1]) for d in dims]
        discounted = None
        if self.source_discount:
            masses, discounted = discount_outlier(scores, masses, dims=dims)
        combined, conflict = combine_path_masses(
            masses, conflict_to_ignorance=self.conflict_to_ignorance)
        betp = path_pignistic(combined)
        return {
            "credibility": betp[GOOD],                       # 综合可信度（喂搜索层）
            "belief": belief(combined, F_GOOD),              # Bel(可信)
            "plausibility": plausibility(combined, F_GOOD),  # Pl(可信)
            "ignorance": combined.get(OMEGA, 0.0),           # 保留的「未知」
            "conflict": conflict,                            # 多源最大冲突
            "naive_mean": sum(scores[d][0] for d in dims) / len(dims),
            "dimensions": dict(scores),
            "discounted": discounted,                        # 被折扣的疑似幻觉维度
            "mass": {_label(A): round(v, 4) for A, v in combined.items() if v > 1e-9},
            "mode": self.mode,
        }

    @staticmethod
    def _abstain_scores(dims):
        """老 provider 只实现 score_path 时，另两项职责全维度弃权（不编造评估值）。"""
        return {d: (0.5, 0.0) for d in dims}

    # ---- 职责 ①：动作合法性校验（LLM 软评估 + 符号硬约束）----
    def evaluate_action(self, state, action, graph=None):
        """
        对一个候选动作给出搜索树节点评估值，并给出最终是否放行的判定。

        provider 只看 (已走三元组, 候选动作三元组)，返回 ACTION_DIMS 三维数值；
        D-S 融合得到 legality。放行需同时满足三层：
          hard_ok   关系类型签名（不依赖 LLM 的符号校验）
          in_graph  候选三元组确实存在于图谱（挡住 LLM 编造的边）
          soft_ok   LLM 融合可信度不低于阈值
        因此幻觉 provider 即使把编造边打成高分，也过不了硬约束。
        """
        graph = graph or self.graph
        rel, nxt = action
        cand = (state.entity, rel, nxt.entity)
        triples = tuple(tuple(x) for x in state.path)
        fn = getattr(self.provider, "score_action", None)
        raw = fn(triples, cand) if fn is not None else self._abstain_scores(ACTION_DIMS)
        scores = _sanitize_scores(raw, ACTION_DIMS)
        fused = self._fuse(scores, ACTION_DIMS)

        hard_ok = bool(self.validate_action(state, action, graph))
        in_graph = bool(graph is None or cand in self._triple_set)
        soft_ok = bool(fused["credibility"] >= self.action_threshold)
        fused.update({
            "legality": fused["credibility"],
            "hard_ok": hard_ok,
            "in_graph": in_graph,
            "soft_ok": soft_ok,
            "allowed": hard_ok and in_graph and soft_ok,
            "action": cand,
        })
        return fused

    # ---- 原有的布尔硬判定（数值口径不变，供 MCTS policy 使用）----
    def validate_action(self, state, action, graph=None):
        """
        判断 (relation, next_state) 这一跳是否语义合法。
        未见过的关系统一放行（不武断拒绝），「未知」类型也放行，避免误剪。
        """
        graph = graph or self.graph
        if graph is None or not self.signatures:
            return True
        rel, nxt = action
        sig = self.signatures.get(rel)
        if not sig:
            return True
        pair = (graph.type_of(state.entity), graph.type_of(nxt.entity))
        if "未知" in pair:
            return True
        return pair in sig

    def validate_action_detail(self, state, action, graph=None):
        """同上，但额外返回可读理由，便于打印失败案例。"""
        graph = graph or self.graph
        rel, nxt = action
        ok = self.validate_action(state, action, graph)
        pair = ((graph.type_of(state.entity), graph.type_of(nxt.entity))
                if graph is not None else ("?", "?"))
        reason = "合法" if ok else "关系「%s」不允许 %s→%s" % (rel, pair[0], pair[1])
        return ok, reason

    # ---- 职责 ②：路径 reward 打分（搜索树节点评估值）----
    def score_path(self, path, graph=None):
        """
        对一条（可能是部分）推理路径给出综合可信度。

        path 只作为评估对象传给 provider；goal 从不进入这一步——
        模型评估的是「这条链像不像一条好推理」，不是「答案对不对」。
        """
        triples = tuple(tuple(x) for x in path)
        if triples in self._cache:
            return self._cache[triples]

        scores = _sanitize_scores(self.provider.score_path(triples), DIMENSIONS)
        result = self._fuse(scores, DIMENSIONS)
        result["hops"] = len(triples)
        self._cache[triples] = result
        return result

    def score_node(self, state, graph=None):
        """② 的「节点」视角：对搜索树节点当前已走路径打分，与 score_path 同源。"""
        return self.score_path(state.path, graph)

    # ---- 职责 ③：推理自然语言解释（模型只给评估值，文本由本地模板生成）----
    def explain_detail(self, path, score=None, graph=None):
        """
        provider.score_explanation() 给 EXPLAIN_DIMS 三维数值，D-S 融合成
        解释质量；文本由本地模板把这些**数值**与已有三元组渲染成自然语言。

        no_answer_leak 为 True 当且仅当：provider 输出里没有自由文本字段，
        且解释文本没有出现 path 之外的图谱实体（模型没夹带答案/实体）。
        """
        triples = tuple(tuple(x) for x in path)
        fn = getattr(self.provider, "score_explanation", None)
        raw = fn(triples) if fn is not None else self._abstain_scores(EXPLAIN_DIMS)
        scores = _sanitize_scores(raw, EXPLAIN_DIMS)
        fused = self._fuse(scores, EXPLAIN_DIMS)
        text = self._render_explanation(triples, scores, fused, score)

        # 无答案泄漏判定：净化器已挡住禁用字段，这里再核对文本里的实体来源
        no_free_text = all(not isinstance(v, str) for v in raw.values())
        path_entities = {x[0] for x in triples} | {x[2] for x in triples}
        g = graph or self.graph
        outside = []
        if g is not None:
            outside = [e for e in g.entities
                       if e not in path_entities and e in text]
        fused.update({
            "text": text,
            "clarity": scores["clarity"][0],
            "grounding": scores["grounding"][0],
            "sufficiency": scores["sufficiency"][0],
            "explanation_quality": fused["credibility"],
            "no_answer_leak": bool(no_free_text and not outside),
            "entities_from_path": sorted(path_entities),
            "outside_entities": outside,
        })
        return fused

    def _render_explanation(self, triples, scores, fused, score):
        """只复述 path 里的三元组 + provider 给的数值，不推断、不补全答案。"""
        steps = ["%s —[%s]→ %s" % (h, r, t) for h, r, t in triples]
        text = "推理链：" + "；".join(steps) if steps else "推理链：空"
        detail = "；".join("%s %.2f" % (DIM_CN[d], scores[d][0])
                          for d in EXPLAIN_DIMS)
        text += "。解释质量评估（模型只给数值）：%s；融合可信度 %.3f" % (
            detail, fused["credibility"])
        if score is not None:
            text += "；路径 reward %.3f（未知 %.3f，冲突 %.3f，%s 融合）" % (
                score["credibility"], score["ignorance"], score["conflict"],
                "冲突归未知" if self.conflict_to_ignorance else "标准 Dempster")
        return text

    def explain(self, path, score=None):
        """兼容旧调用：返回职责 ③ 渲染出的自然语言（数值来自 provider）。"""
        return self.explain_detail(path, score)["text"]

    # ---- A* 注入点：value_net(state, graph) ----
    def __call__(self, state, graph=None):
        return self.score_path(state.path, graph)["credibility"]

    # ---- MCTS 注入点：policy.allow(state, action, graph) ----
    def allow(self, state, action, graph=None):
        return self.validate_action(state, action, graph)

    # ---- MCTS 注入点：reward_fn(path, won) ----
    def reward(self, path, won):
        """
        reward 塑形：只有命中目标的链才产生奖励，可信度决定加成大小。

        未命中一律返回 0.0，且**不调用 score_path**，原因有二：
          1) MCTS 会把 reward 沿路径回传给所有祖先节点，失败链给正奖励会
             抬高其 UCB 利用项，把搜索引向「看着漂亮但没到目标」的分支；
          2) score_path 在 --live 下是一次真实 LLM 请求，而一次 MCTS 里
             失败 rollout 通常占多数，评估它们纯属浪费 token。
        命中链仍返回 0.5 + 0.5*cred 的连续值，供 best 在等深解之间按
        D-S 综合可信度择优，R4 的评估信号因此完整保留。
        """
        if not won:
            return 0.0
        cred = self.score_path(path)["credibility"]
        return 0.5 + 0.5 * cred


class LLMActionPolicy:
    """
    把职责 ① 的评估值接入 MCTS policy：软评估 + 硬约束双层放行。

    默认的 LLMAssistant.allow() 仍是不依赖 LLM 的布尔硬判定，用于保证
    R2~R6 数值口径稳定；需要让 LLM 真正参与剪枝时改用本类。
    """

    def __init__(self, assistant):
        self.assistant = assistant

    def allow(self, state, action, graph=None):
        return self.assistant.evaluate_action(state, action, graph)["allowed"]


class CompositePolicy:
    """把多个 policy 的 allow 做逻辑与，用于「R4 语义校验 + R5 专家剪枝」叠加。"""

    def __init__(self, *policies):
        self.policies = [p for p in policies if p is not None]

    def allow(self, state, action, graph=None):
        return all(p.allow(state, action, graph) for p in self.policies)


def demo():
    from data.qa import QA_SET
    from data.students import KG_QA_STAR
    from search.graph import build_knowledge_graph
    from search.state import initial_state

    graph = build_knowledge_graph()
    assistant = LLMAssistant(graph=graph)
    qa = QA_SET[7]
    print("三项职责自检（默认 MockProvider，离线可跑；模型只给评估值）")

    # ① 动作合法性校验：合法动作 vs 编造动作
    st = initial_state(KG_QA_STAR, 4)
    legal = st.expand(graph, None)[0]
    fake = ("先修", type("S", (), {"entity": "高等数学"})())
    a_ok = assistant.evaluate_action(st, legal, graph)
    a_bad = assistant.evaluate_action(st, fake, graph)
    print("  ① evaluate_action: 合法动作 legality=%.3f 允许=%s | 编造边 "
          "hard_ok=%s in_graph=%s 允许=%s"
          % (a_ok["legality"], a_ok["allowed"],
             a_bad["hard_ok"], a_bad["in_graph"], a_bad["allowed"]))
    assert a_ok["allowed"] and not a_bad["allowed"], "编造边必须被硬约束拦下"

    # ② 路径 reward 打分
    s = assistant.score_path(qa["path"])
    print("  ② score_path     : credibility=%.3f  Bel=%.3f  Pl=%.3f  未知=%.3f  冲突=%.3f"
          % (s["credibility"], s["belief"], s["plausibility"],
             s["ignorance"], s["conflict"]))
    print("    融合后 mass    :", s["mass"])

    # ③ 推理自然语言解释
    e = assistant.explain_detail(qa["path"], s)
    print("  ③ explain_detail : 清晰度 %.3f 依据 %.3f 充分性 %.3f | "
          "解释质量 %.3f | 无答案泄漏=%s"
          % (e["clarity"], e["grounding"], e["sufficiency"],
             e["explanation_quality"], e["no_answer_leak"]))
    print("    解释文本       :", e["text"][:80] + "…")
    assert e["no_answer_leak"], "解释里不得出现 path 之外的实体"

    noisy = LLMAssistant(provider=HallucinatingProvider(), graph=graph)
    sn = noisy.score_path(qa["path"])
    print("  幻觉对照        : 干净 credibility=%.3f → 幻觉 %.3f（简单平均 %.3f → %.3f）"
          % (s["credibility"], sn["credibility"],
             s["naive_mean"], sn["naive_mean"]))
    print("  疑似幻觉源      :", s["discounted"], "→", sn["discounted"],
          "；幻觉下未知 %.3f → %.3f" % (s["ignorance"], sn["ignorance"]))


if __name__ == "__main__":
    demo()
