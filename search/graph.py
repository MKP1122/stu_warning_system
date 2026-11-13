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
