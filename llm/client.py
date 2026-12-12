# -*- coding: utf-8 -*-
"""
LLM 文本通道（llm/client.py）

把旧 `llm/assist.py` 里的 HTTP 部分抽出来，只保留 RAG 需要的一件能力：
给一组 messages，拿回一段文本。旧的三维打分契约不再出现在这里。

设计约束
--------
1. 默认离线：不构造就不发请求；`configured` 为假时 `complete()` 直接抛错，
   不做「静默退回 mock」—— mock 与 live 的数字必须能区分来源；
2. 密钥只从环境变量读，不落盘、不进 CSV；
3. 端点自动补 `/chat/completions`（官方与各家兼容端点常只给到 `/v1`）；
4. TLS 校验证书，不提供关闭通道——端点证书链正常，关校验只会把风险留在代码里；
5. usage 一律累计服务端返回的 token 数，失败请求也计（可能已计费）；
6. **思考模式显式关闭**：DeepSeek 官方 `deepseek-flash` 默认开启 thinking，
   开启后 ① `temperature` 被忽略（本项目靠 temp=0 保可复现）② 推理 token 计入
   completion（单题成本涨数倍）③ `max_tokens=512` 可能全被推理吃掉、正文被截断。
   本项目的任务是「按片段给一句话结论」，不需要思维链，所以默认发
   `{"thinking": {"type": "disabled"}}`。要开就设 `LLM_THINKING=enabled`。
7. **失败自动重试 3 次**：超时/连接中断/5xx 重发；4xx 直接抛（鉴权或参数错，
   重发无意义）。重试只在「这次请求没成功」时发生，成功路径与单次发送完全一致，
   因此不影响已跑产物的可比性。

环境变量
--------
LLM_ENDPOINT   兼容 /chat/completions 的端点（可只给到 base）
LLM_MODEL      模型名
LLM_API_KEY    密钥
LLM_TIMEOUT    超时秒数，默认 120
LLM_THINKING   enabled / disabled，默认 disabled（见约束 6）
"""

import json
import os
import time
import urllib.error
import urllib.request

from config.params import (GEN_TEMPERATURE, RETRY_ATTEMPTS, RETRY_BACKOFF)

DEFAULT_LLM_ENDPOINT = (
    "https://llm-6lf2g6hiwn653y3o.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
DEFAULT_LLM_MODEL = "deepseek-v4.1-flash-1017"
DEFAULT_LLM_THINKING = "disabled"

#: 单次请求的尝试次数与退避基数（秒）已集中到 config/params.py。一次 180 题的
#: 跑批要 20 分钟以上，不该被某一题的瞬时读超时整组废掉：超时的请求服务端多半
#: 已丢弃，重发即可。4xx（鉴权、参数）不重试——那是配置问题，重发只会把同一个
#: 错误再撞一遍。


class LLMError(RuntimeError):
    """调用失败：配置缺失、HTTP 错误、响应不可解析，一律显式抛。"""


def normalize_endpoint(raw):
    """把 base 或完整 URL 统一成 /chat/completions。返回 (url, 是否补全)。"""
    url = (raw or "").strip().rstrip("/")
    if not url:
        return "", False
    if url.endswith("/chat/completions"):
        return url, False
    return url + "/chat/completions", True


def check_api_key(key):
    """发请求前做格式体检，避免把占位符当真密钥发出去。返回 (ok, 原因)。"""
    k = key or ""
    if not k:
        return True, ""                      # 是否允许为空由调用方决定（本地代理）
    if not k.isascii():
        return False, "含非 ASCII 字符，HTTP 请求头无法编码"
    if any(ch.isspace() for ch in k):
        return False, "含空格或换行（复制密钥时容易多带一个）"
    if len(k) < 8:
        return False, "长度过短（%d 字符），密钥可能没复制完整" % len(k)
    return True, ""


class LLMClient(object):
    """OpenAI 兼容 chat/completions 的最小客户端。"""

    def __init__(self, endpoint=None, model=None, api_key=None, timeout=None):
        raw = (endpoint if endpoint is not None
               else os.environ.get("LLM_ENDPOINT", DEFAULT_LLM_ENDPOINT))
        self.endpoint_raw = (raw or "").strip()
        self.endpoint, self.endpoint_completed = normalize_endpoint(raw)
        self.model = (model if model is not None
                      else os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL)).strip()
        if api_key is None:
            api_key = os.environ.get("LLM_API_KEY", "")
        self.api_key = (api_key or "").strip()
        try:
            self.timeout = float(timeout if timeout is not None
                                 else os.environ.get("LLM_TIMEOUT", 120))
        except (TypeError, ValueError):
            self.timeout = 120.0
        self.thinking = (os.environ.get("LLM_THINKING", DEFAULT_LLM_THINKING)
                         or DEFAULT_LLM_THINKING).strip().lower()

        self.calls = 0
        self.failures = 0
        self.last_error = ""
        self.last_latency = None
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0, "reasoning_tokens": 0}
        self.usage_calls = 0

    # -- 状态 ---------------------------------------------------------
    @property
    def configured(self):
        return bool(self.endpoint and self.model)

    @property
    def is_local(self):
        return "127.0.0.1" in self.endpoint or "localhost" in self.endpoint

    def status(self):
        """一行可读状态，供实验入口打印（不含密钥本体）。"""
        key = "(未设置)" if not self.api_key else "已设置（长度 %d）" % len(self.api_key)
        return "endpoint=%s model=%s key=%s thinking=%s tls=校验证书" % (
            self.endpoint or "(空)", self.model or "(空)", key, self.thinking)

    # -- 主入口 -------------------------------------------------------
    def _send_thinking(self):
        """是否带 `thinking` 字段：只在 DeepSeek 官方端点或显式设了环境变量时带。

        别家兼容端点（百炼、自建代理、vLLM）见到不认识的字段可能直接 400，
        所以默认不污染请求体。`LLM_THINKING=enabled` 属显式覆盖，才无条件带。
        """
        if self.thinking not in ("enabled", "disabled"):
            return False
        if os.environ.get("LLM_THINKING"):
            return True
        return "deepseek.com" in (self.endpoint or "")

    def complete(self, messages, temperature=GEN_TEMPERATURE, max_tokens=None):
        """
        messages: [{"role": ..., "content": ...}]，返回模型文本。

        任何失败都抛 LLMError，调用方据此把该题标为 live 失败，
        不允许悄悄换回 mock（否则两组数字混在一起无法解释）。
        """
        if not self.configured:
            raise LLMError("未配置模型端点/模型名：需要 LLM_ENDPOINT 与 LLM_MODEL")
        ok, reason = check_api_key(self.api_key)
        if not ok:
            raise LLMError("API key 格式异常：%s" % reason)
        if not self.api_key and not self.is_local:
            raise LLMError("公网端点缺少 LLM_API_KEY")

        body = {"model": self.model, "messages": messages,
                "temperature": float(temperature)}
        if self._send_thinking():
            body["thinking"] = {"type": self.thinking}
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(self.endpoint, data=payload,
                                     headers=headers, method="POST")

        self.calls += 1
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = ""
                try:
                    err = json.loads(exc.read().decode("utf-8", "ignore")).get("error", {})
                    msg = str(err.get("message", ""))
                    code = str(err.get("code", ""))
                    if msg:
                        detail = " | 服务端：%s%s" % (msg, " (%s)" % code if code else "")
                except Exception:
                    pass
                self.failures += 1
                self.last_error = "HTTP %d: %s%s" % (exc.code, exc.reason, detail)
                # 4xx 是配置/鉴权错误，重试只会把同一个错误再发一遍
                if 400 <= exc.code < 500:
                    raise LLMError(self.last_error)
            except Exception as exc:
                self.failures += 1
                self.last_error = "%s: %s" % (type(exc).__name__, str(exc)[:220])
            if attempt < RETRY_ATTEMPTS:
                time.sleep(RETRY_BACKOFF * attempt)
        else:
            raise LLMError("重试 %d 次仍失败：%s" % (RETRY_ATTEMPTS, self.last_error))

        self.last_latency = time.time() - t0
        self._accumulate_usage(data)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            self.failures += 1
            self.last_error = "响应缺少 choices[0].message"
            raise LLMError(self.last_error)

        text = message.get("content") or ""
        if not isinstance(text, str) or not text.strip():
            text = message.get("reasoning_content") or ""
        if not isinstance(text, str) or not text.strip():
            self.failures += 1
            self.last_error = "content / reasoning_content 均为空"
            raise LLMError(self.last_error)
        return text.strip()

    def _accumulate_usage(self, data):
        usage = data.get("usage")
        if not isinstance(usage, dict):
            return
        try:
            prompt = int(usage.get("prompt_tokens") or 0)
            completion = int(usage.get("completion_tokens") or 0)
            total = int(usage.get("total_tokens") or (prompt + completion))
        except (TypeError, ValueError):
            return
        detail = usage.get("completion_tokens_details") or {}
        reasoning = 0
        if isinstance(detail, dict):
            try:
                reasoning = int(detail.get("reasoning_tokens") or 0)
            except (TypeError, ValueError):
                reasoning = 0
        self.usage["prompt_tokens"] += prompt
        self.usage["completion_tokens"] += completion
        self.usage["total_tokens"] += total
        self.usage["reasoning_tokens"] += reasoning
        self.usage_calls += 1

    def usage_line(self):
        u = self.usage
        return ("调用 %d 次（失败 %d）  token：prompt %d / completion %d / total %d"
                % (self.calls, self.failures, u["prompt_tokens"],
                   u["completion_tokens"], u["total_tokens"]))


def build_client():
    """从环境变量造客户端；配置不全返回 (None, 原因)，由调用方显式报错。"""
    client = LLMClient()
    if not client.configured:
        # 端点与模型都有内置默认值，只有显式设成空串才会走到这里；
        # 别再说成「缺少环境变量」，那会把排查引到错方向。
        return None, ("端点或模型名为空（当前 endpoint=%r model=%r）："
                      "两者未设置时用内置默认值，显式设成空串会覆盖掉默认值"
                      % (client.endpoint_raw, client.model))
    ok, reason = check_api_key(client.api_key)
    if not ok:
        return None, "LLM_API_KEY 格式异常：%s" % reason
    if not client.api_key and not client.is_local:
        return None, "公网端点缺少 LLM_API_KEY"
    return client, ""


def _selftest():
    """离线自检：只验配置解析与报错路径，不发真实请求，不打印密钥内容。"""
    client = LLMClient(endpoint="https://example.com/v1", model="m",
                       api_key="testtoken0123456789")
    print("端点补全：%s（补全=%s）" % (client.endpoint, client.endpoint_completed))
    print("完整 URL 不重复补：%s" % LLMClient(
        endpoint="https://example.com/v1/chat/completions", model="m").endpoint)
    print("状态：%s" % client.status())
    cases = [("", True), ("testtoken0123456789", True),
             ("bad token", False), ("abc", False)]
    for index, (key, want) in enumerate(cases, 1):
        ok, _reason = check_api_key(key)
        print("  用例 %d  ok=%-5s 期望=%-5s %s"
              % (index, ok, want, "通过" if ok == want else "不符"))
        if ok != want:
            raise SystemExit("密钥体检第 %d 例与预期不符" % index)
    try:
        LLMClient(endpoint="", model="").complete([{"role": "user", "content": "x"}])
    except LLMError as exc:
        print("未配置时显式报错：%s" % exc)
    else:
        raise SystemExit("未配置时应当抛 LLMError")
    print("自检通过（未发任何网络请求）")


if __name__ == "__main__":
    _selftest()
