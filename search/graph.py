# -*- coding: utf-8 -*-
"""
==========================================================================
R2-1 图谱底座：把 KG_TRIPLES 变成可搜索的有向图
==========================================================================
搜索层只关心「当前节点能沿哪些边走到哪里」，因此这里把三元组列表
编译成邻接表，并顺带提供启发式需要的三类静态统计：

  1. successors(e)       → [(关系, 后继节点), ...]     动作空间
  2. distances_to(goals)  → {节点: 到目标的精确最少跳数}  反向 BFS 一次算完
  3. 实体类型 / 关系值域分布                              关系匹配度特征

设计要点
--------
• 唯一数据源是 data/kg.py 的 KG_TRIPLES，本模块不复制任何知识。
• 边是**有向**的：KG 里「先修」只有 课程→先修课 一个方向；
  「授课/授课教师」「开设/所属专业」「包含知识点/属于课程」在数据层
  已经是双向三元组，所以无需在这里额外加反向边。
• 邻接表去重：同一 (头, 关系, 尾) 只保留一次，避免重复动作把
  扩展节点数虚高。
• 反向邻接表 rev 用于「到目标的最少跳数」：在 rev 上从目标做 BFS，
  得到的就是正向图上「任意节点 → 目标」的最短有向距离，与 A* 的
  状态转移方向一致，因此该距离作为 h 是**可采纳**的（admissible）。
"""

from collections import defaultdict


class KnowledgeGraph:
    """有向知识图谱（邻接表 + 反向邻接表 + 类型/关系统计）。"""

    def __init__(self, triples, type_map=None):
        self.triples = []
        self.adj = defaultdict(list)     # 实体 -> [(关系, 后继), ...]
        self.rev = defaultdict(list)     # 实体 -> [(关系, 前驱), ...]
        self.entity_type = dict(type_map or {})
        self.rel_target_types = defaultdict(lambda: defaultdict(int))  # 关系 -> {尾实体类型: 次数}
        self.rel_counts = defaultdict(int)                              # 关系 -> 出现次数

        seen = set()
        for h, r, t in triples:
            self.triples.append((h, r, t))
            key = (h, r, t)
            if key in seen:          # 同一三元组只保留一条边
                continue
            seen.add(key)
            self.adj[h].append((r, t))
            self.rev[t].append((r, h))
            self.rel_target_types[r][self.type_of(t)] += 1
            self.rel_counts[r] += 1

        self.entities = sorted(set(self.adj) | set(self.rev))
        self.relations = sorted(self.rel_counts)
        self.max_degree = max((len(self.adj[e]) for e in self.entities), default=1)
        # 反向广搜的缓存：目标集合不同就重算（本项目 10 条 QA，开销可忽略）
        self._dist_cache = {}

    # ------------------------------------------------------------------
    # 基础查询
    # ------------------------------------------------------------------
    def type_of(self, entity):
        """实体类型；未登记的实体返回「未知」。"""
        return self.entity_type.get(entity, "未知")

    def successors(self, entity):
        """沿有向边一步可达的 (关系, 后继) 列表，动作空间即由此展开。"""
        return self.adj.get(entity, ())

    def degree(self, entity):
        """出度，用于「枢纽惩罚」：出度越大越像中转站，越不像答案。"""
        return len(self.adj.get(entity, ()))

    def rel_type_distribution(self, relation):
        """P(尾实体类型 | 关系)，由图谱统计得到，供关系匹配度使用。"""
        total = self.rel_counts.get(relation, 0)
        if not total:
            return {}
        return {t: c / total for t, c in self.rel_target_types[relation].items()}

    def distances_to(self, goals):
        """
        从 goals 出发在**反向图**上做 BFS，返回 {节点: 到任一目标的最少跳数}。

        正向图上 u → … → goal 的每一步，在反向图上都是 goal → … → u，
        因此 dist(u) 就是 u 到目标的最短有向距离；A* 的 h 直接用它，
        在不加其它特征项（w1=1、其余 w=0）时是可采纳且一致的。
        """
        key = tuple(sorted(goals))
        if key in self._dist_cache:
            return self._dist_cache[key]

        dist = {g: 0 for g in goals if g in self.entities or g in self.adj or g in self.rev}
        queue = list(dist)
        head = 0
        while head < len(queue):
            cur = queue[head]
            head += 1
            for _rel, pred in self.rev.get(cur, ()):
                if pred not in dist:
                    dist[pred] = dist[cur] + 1
                    queue.append(pred)
        self._dist_cache[key] = dist
        return dist

    # ------------------------------------------------------------------
    # 统计信息（打印/报告用）
    # ------------------------------------------------------------------
    def summary(self):
        edge_n = sum(len(v) for v in self.adj.values())
        return {
            "triples": len(self.triples),
            "edges": edge_n,
            "entities": len(self.entities),
            "relations": len(self.relations),
            "relation_names": self.relations,
            "avg_out_degree": round(edge_n / max(len(self.entities), 1), 2),
            "max_out_degree": self.max_degree,
        }


def build_knowledge_graph():
    """
    用 data/ 包里的真实知识构图，并补齐实体类型。

    实体类型是启发函数「关系匹配度」的前提，必须显式登记：
      学生=学号（从真实数据集分层抽样接入的一小批学生），课程=先修 DAG 的键，
      教师/专业/知识点=对应字典的键，
      成绩结点形如「数据结构:95」，占位结点「无」单独归为「占位」。
    """
    from data.kg import (KG_TRIPLES, COURSE_PREREQUISITES, TEACHERS,
                         MAJORS, KNOWLEDGE_POINTS)
    from data.students import KG_STUDENT_IDS

    type_map = {}
    for sid in KG_STUDENT_IDS:
        type_map[sid] = "学生"
    for course in COURSE_PREREQUISITES:
        type_map[course] = "课程"
    for teacher in TEACHERS:
        type_map[teacher] = "教师"
    for major in MAJORS:
        type_map[major] = "专业"
    for points in KNOWLEDGE_POINTS.values():
        for point in points:
            type_map[point] = "知识点"
    for _h, rel, tail in KG_TRIPLES:
        if rel == "成绩":
            type_map[tail] = "成绩"
        elif tail == "无":
            type_map[tail] = "占位"

    return KnowledgeGraph(KG_TRIPLES, type_map)


# ==========================================================================
# 第 4 步：片段图（DocGraph）
# ==========================================================================
class DocGraph(object):
    """
    把 520 条语料片段编译成「实体 → 片段」二部图，供 BFS/A* 定向扩展。

    与旧 KnowledgeGraph 的区别
    ---------------------------
    旧图服务「学生 → 课程 → 教师」路径搜索，节点是实体、目标是实体；
    第 4 步要的是**证据片段**：从问题里的学号 / 课程 / 条款 / 等级词出发，
    沿三元组走 2~3 跳，把沿途节点挂着的片段（画像 / 案例 / 等级条款 / 培养方案）
    收进候选。因此这里保留实体邻接表，额外维护 `node_docs` 倒排。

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
        self._build()

    # -- 构图 -----------------------------------------------------------
    @staticmethod
    def _level_keys(level):
        from data.corpus import LEVEL_CN
        return [level, LEVEL_CN.get(level, ""), "rule:%s" % level,
                "rule:lvl:%s" % level, "LEVEL:%s" % level]

    def _link(self, node, doc_id):
        if not node:
            return
        node = str(node)
        self.node_docs[node].add(doc_id)
        if node in self.anchor_nodes or len(node) >= 2:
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

        # 等级条款：把三份来源都挂到同一个 LEVEL 节点上
        for doc in self.docs:
            fields = doc.get("fields") or {}
            if doc.get("type") == "rule" and fields.get("role") == "level_definition":
                for node in self._level_keys(str(fields.get("level") or "")):
                    if node:
                        self.node_docs[node].add(doc["doc_id"])

        # 确定性：邻接表排序，BFS 出队顺序与重跑逐位一致
        for node in list(self.adj):
            self.adj[node].sort()
        self.alias_pairs = sorted(self.alias_docs.items(),
                                  key=lambda kv: (-len(kv[0]), kv[0]))

    # -- 锚点 -----------------------------------------------------------
    @staticmethod
    def _mention(name, question):
        """ASCII 名字按词边界，中文按子串；避免 AI 命中 Artificial。"""
        import re as _re
        if not name:
            return False
        if name.isascii():
            pat = r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % _re.escape(name)
            return _re.search(pat, question, _re.I) is not None
        return name in question

    def find_seeds(self, question, limit=24):
        """从问题里抽锚点：学号 / 别名 / 等级词 / 课程名。"""
        from retrieve.entity_key import sid_of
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
    def collect(self, question, hops=3, budget=40, intent=None, use_intent=True):
        """
        从锚点出发收集候选片段，返回 [(doc_id, score)]。

        这是「收集模式」而不是路径搜索：不求到达单个目标，而是把 2~3 跳内
        触达节点上挂着的片段全部收进来。`use_intent=True` 时给意图期望的类型 /
        关系 / 等级加偏置（A* 意图先验）；`False` 即 BFS 全展开（C6 消融）。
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

        if use_intent and levels:
            # A* 意图先验：问题里能推出等级时，把该等级的现行条款直接送进候选，
            # 不依赖「案例卡恰好连过去」这条偶然边（F 类召不回条款的缺口）。
            for doc in self.docs:
                fields = doc.get("fields") or {}
                if doc.get("type") != "rule" or fields.get("role") != "level_definition":
                    continue
                if fields.get("level") in levels and doc.get("version") == "current":
                    score[doc["doc_id"]] = max(score.get(doc["doc_id"], 0.0), 1.3)

        ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:budget]
