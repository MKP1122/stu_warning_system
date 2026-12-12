# -*- coding: utf-8 -*-
"""
==========================================================================
第 4 步：片段图（DocGraph）
==========================================================================
把 520 条语料片段编译成「实体 → 片段」二部图，供意图定向扩展使用。

设计要点
--------
• 节点是问题里能出现的东西（学号、课程、条款编号、等级词），边来自
  片段自带的 `triples` 字段，本模块不复制任何知识。
• 实体邻接表之外额外维护 `node_docs` 倒排，让「走 2~3 跳」能落到片段上。
• 邻接表去重：同一 (头, 关系, 尾) 只保留一次，避免重复动作把
  扩展节点数虚高。
"""

import re
from collections import defaultdict

from config.params import BUDGET, HOPS, LEVEL_BOOST, SEED_LIMIT
from data.corpus import LEVEL_CN
from retrieve.entity_key import sid_of


class DocGraph(object):
    """
    把 520 条语料片段编译成「实体 → 片段」二部图，供意图定向扩展使用。

    第 4 步要的是**证据片段**：从问题里的学号 / 课程 / 条款 / 等级词出发，
    沿三元组走 2~3 跳，把沿途节点挂着的片段（画像 / 案例 / 等级条款 / 培养方案）
    收进候选。因此这里维护实体邻接表，外加 `node_docs` 倒排。

    等级节点做归一：`rule_lvl_yellow_1` 的 triples 写的是 `rule:YELLOW → 判定 →
    黄色预警`，案例卡写的是 `依据 → rule:lvl:YELLOW`，两套写法都归到
    `LEVEL:YELLOW`，BFS 从「学号 → 判级 → YELLOW」一跳就能摸到等级条款。
    """

    def __init__(self, docs):
        self.docs = list(docs)
        self.doc_by_id = {d["doc_id"]: d for d in self.docs}
        self.adj = defaultdict(list)          # 实体 -> [(关系, 后继实体)]
        self.node_docs = defaultdict(set)     # 实体 -> {doc_id}
        self.alias_docs = defaultdict(list)   # 别名原文 -> [doc_id]
        self.anchor_nodes = set()             # 问题里值得当锚点的实体
        self.level_clause_docs = {}           # 等级 -> [现行条款 doc_id]（分级索引）
        self._patterns = {}                   # ASCII 实体名 -> 预编译词边界正则
        self._build()

    # -- 构图 -----------------------------------------------------------
    @staticmethod
    def _level_keys(level):
        return [level, LEVEL_CN.get(level, ""), "rule:%s" % level,
                "rule:lvl:%s" % level, "LEVEL:%s" % level]

    def _link(self, node, doc_id):
        if not node:
            return
        node = str(node)
        self.node_docs[node].add(doc_id)
        if len(node) >= 2:
            self.anchor_nodes.add(node)

    def _build(self):
        for doc in self.docs:
            doc_id = doc["doc_id"]
            fields = doc.get("fields") or {}
            # 片段自身永远可以被 doc_id 直接命中
            self.node_docs[doc_id].add(doc_id)

            primary = []
            for key in ("sid", "entity", "course", "level", "code"):
                value = fields.get(key)
                if value:
                    primary.append(str(value))
            if fields.get("level"):
                primary.extend(self._level_keys(str(fields["level"])))
            for key in ("prerequisites", "knowledge_points"):
                for value in fields.get(key) or []:
                    primary.append(str(value))
            if fields.get("major"):
                primary.append(str(fields["major"]))
            for node in primary:
                self._link(node, doc_id)
                self.adj[doc_id].append(("片段", node))
                self.anchor_nodes.add(node)

            for triple in doc.get("triples") or []:
                head, rel, tail = triple
                self.adj[str(head)].append((str(rel), str(tail)))
                self._link(head, doc_id)
                self._link(tail, doc_id)

            for alias in doc.get("aliases") or []:
                alias = str(alias).strip()
                if len(alias) >= 2:
                    self.alias_docs[alias].append(doc_id)

        # 等级条款：把三份来源都挂到同一个 LEVEL 节点上，另按等级建一份
        # 现行条款索引，供 `inject_level_clauses()` 直接取用（不必每题扫 520 条）。
        for doc in self.docs:
            fields = doc.get("fields") or {}
            if doc.get("type") == "rule" and fields.get("role") == "level_definition":
                for node in self._level_keys(str(fields.get("level") or "")):
                    if node:
                        self.node_docs[node].add(doc["doc_id"])
                if doc.get("version") == "current":
                    level = str(fields.get("level") or "")
                    self.level_clause_docs.setdefault(level, []).append(doc["doc_id"])

        # 确定性：邻接表排序，BFS 出队顺序与重跑逐位一致
        for node in list(self.adj):
            self.adj[node].sort()
        for level in self.level_clause_docs:
            self.level_clause_docs[level].sort()
        self.alias_pairs = sorted(self.alias_docs.items(),
                                  key=lambda kv: (-len(kv[0]), kv[0]))

        # ASCII 实体名的词边界正则在这里一次编好。`re` 的缓存上限是 512 条，
        # 而本项目 ASCII 实体名有 559 条，逐题临时编译会把缓存冲掉、每道题
        # 重编 300 多条（实测 78 ms/题），预编译后降到 0.4 ms 量级。
        names = set(self.anchor_nodes) | set(self.alias_docs)
        self._patterns = {
            name: re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(name), re.I)
            for name in names if name.isascii() and len(name) >= 2
        }

    # -- 锚点 -----------------------------------------------------------
    def _mention(self, name, question):
        """ASCII 名字按词边界，中文按子串；避免 AI 命中 Artificial。"""
        if not name:
            return False
        if name.isascii():
            pat = self._patterns.get(name)
            if pat is None:
                pat = re.compile(r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(name), re.I)
                self._patterns[name] = pat
            return pat.search(question) is not None
        return name in question

    def find_seeds(self, question, limit=SEED_LIMIT):
        """从问题里抽锚点：学号 / 别名 / 等级词 / 课程名。"""
        seeds, exact_docs = [], set()
        sid = sid_of(question)
        if sid:
            seeds.append(sid)

        for alias, doc_ids in self.alias_pairs:
            if len(seeds) >= limit and exact_docs:
                break
            if self._mention(alias, question):
                for doc_id in doc_ids:
                    if doc_id not in exact_docs:
                        exact_docs.add(doc_id)
                        seeds.append(doc_id)
                if alias not in seeds:
                    seeds.append(alias)

        for node in sorted(self.anchor_nodes, key=lambda x: (-len(x), x)):
            if len(node) < 2 or node in seeds:
                continue
            if self._mention(node, question):
                seeds.append(node)
                if len(seeds) >= limit * 2:
                    break
        return seeds, exact_docs

    # -- 收集 -----------------------------------------------------------
    def inject_level_clauses(self, score, levels, boost=LEVEL_BOOST):
        """
        意图先验的实质部分：问题能推出等级时，把该等级的**现行**条款直接
        送进候选，按 `boost` 与已有分取大。

        为什么必须单独有这一步：F 类（反事实）题干写的是「绩点 2.20、缺勤
        15%」这种数字，词面没有「黄色预警」四个字，BM25 与双塔都检索不到
        对应条款，只能靠规则引擎从数值推出等级、再按等级取条款。实测把它
        关掉，100 道 F 题里候选含齐推出等级条款的只剩 5 道（开着是 100 道）。
        """
        for level in levels:
            for doc_id in self.level_clause_docs.get(level, ()):
                score[doc_id] = max(score.get(doc_id, 0.0), boost)
        return score

    def collect(self, question, hops=HOPS, budget=BUDGET, intent=None, use_intent=True,
                inject_levels=True):
        """
        从锚点出发收集候选片段，返回 [(doc_id, score)]。

        这是「收集模式」而不是路径搜索：不求到达单个目标，而是把 2~3 跳内
        触达节点上挂着的片段全部收进来。`use_intent=True` 时给意图期望的类型 /
        关系 / 等级加偏置，并由 `inject_levels=True` 调 `inject_level_clauses()`
        补等级条款；两者都关掉即 BFS 全展开（C5 消融）。
        """
        intent = intent or {}
        types = set(intent.get("types") or [])
        relations = set(intent.get("relations") or [])
        levels = set(intent.get("levels") or [])
        seeds, exact_docs = self.find_seeds(question)
        if not seeds:
            return []

        score = {}
        for doc_id in exact_docs:
            score[doc_id] = max(score.get(doc_id, 0.0), 1.2)

        dist = {}
        rel_bonus = {}
        queue = []
        for seed in seeds:
            if seed not in dist:
                dist[seed] = 0
                rel_bonus[seed] = 0.0
                queue.append(seed)
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            d = dist[node]
            if d > hops:
                continue
            for doc_id in sorted(self.node_docs.get(node, ())):
                doc = self.doc_by_id.get(doc_id)
                if doc is None:
                    continue
                base = 1.0 / (1.0 + d - rel_bonus.get(node, 0.0))
                if use_intent:
                    if types and doc.get("type") in types:
                        base += 0.25
                    if levels and (doc.get("fields") or {}).get("level") in levels:
                        base += 0.35
                score[doc_id] = max(score.get(doc_id, 0.0), base)

            for rel, nxt in self.adj.get(node, ()):
                if nxt in dist:
                    continue
                dist[nxt] = d + 1
                rel_bonus[nxt] = 0.4 if (use_intent and rel in relations) else 0.0
                queue.append(nxt)

        if use_intent and inject_levels and levels:
            self.inject_level_clauses(score, levels)

        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:budget]
