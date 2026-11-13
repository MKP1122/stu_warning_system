# -*- coding: utf-8 -*-
"""
==========================================================================
R5-1 路径价值分类器：由成功 / 失败路径样本学习 P(SUCCESS)
==========================================================================
作业要求 4 的「机器学习」一侧：用拉普拉斯平滑的朴素贝叶斯 CPT 学习思路，
把「路径特征 → 成功概率」建模成概率推断，输出概率而非硬分类。

与 R2 搜索的结合方式（解耦注入，不污染 search 包）：
  • A*：对「部分路径（state.path）」打分，作为 f 相等时的 tie-break，
        把搜索引向「更像成功路径」的分支（不改变可采纳性，仅排序）。
  • MCTS：可对 rollout 做价值加权（本仓库示例在 generate_deliverables.py / experiments.py 展示）。

特征（与 R3 启发函数同源但用于「整条/部分路径」的价值评估）：
  len_band      路径跳数：short(1~2) / mid(3) / long(4+)
  rel_div_band  关系多样度 = 不同关系数 / 跳数：low(<0.5) / mid(<1) / high(1)
  type_div_band 实体类型多样度 = 不同尾实体类型数 / 跳数：low / mid / high
  has_prereq    是否含「先修」关系：yes / no（先修链通常是有效推理方向）

标签：SUCCESS（路径朝目标/命中） / FAIL（偏离）。
训练样本：
  • 正例 = 每条 QA 标准路径的「所有前缀」（前缀也是朝正确方向的部分路径）
  • 负例 = 有界随机游走生成、且未命中的偏离路径
"""

import random

from data.qa import QA_SET
from search.graph import build_knowledge_graph
from search.state import initial_state

FEATURES = ["len_band", "rel_div_band", "type_div_band", "has_prereq"]
VALUE_SETS = {
    "len_band": ["short", "mid", "long"],
    "rel_div_band": ["low", "mid", "high"],
    "type_div_band": ["low", "mid", "high"],
    "has_prereq": ["yes", "no"],
}
LEVELS = ["SUCCESS", "FAIL"]


def _discretize_path(path_triples, graph):
    """把路径三元组序列抽成 4 个离散特征。path_triples: [(h,r,t), ...]"""
    L = len(path_triples)
    if L == 0:
        return None
    rels = [t[1] for t in path_triples]
    types = [graph.type_of(t[2]) for t in path_triples]
    rel_div = len(set(rels)) / L
    type_div = len(set(types)) / L
    has_prereq = "yes" if "先修" in rels else "no"
    len_band = "short" if L <= 2 else ("mid" if L == 3 else "long")
    rel_div_band = "low" if rel_div < 0.5 else ("mid" if rel_div < 1.0 else "high")
    type_div_band = "low" if type_div < 0.5 else ("mid" if type_div < 1.0 else "high")
    return {
        "len_band": len_band,
        "rel_div_band": rel_div_band,
        "type_div_band": type_div_band,
        "has_prereq": has_prereq,
    }


def _random_walk(start, goal, graph, hops, rng, max_tries=40):
    """free 模式有界随机游走，返回一条未命中的偏离路径（命中则返回 None）。"""
    for _ in range(max_tries):
        state = initial_state(start, hops)
        path = []
        visited = {start}
        cur = start
        for _ in range(hops):
            options = [(r, nx) for r, nx in state.expand(graph, None)
                       if nx.entity not in visited]
            if not options:
                break
            rel, nxt = rng.choice(options)
            path.append((cur, rel, nxt.entity))
            visited.add(nxt.entity)
            cur = nxt.entity
            state = nxt
        if path and cur not in goal:
            return path
    return None


class PathValueBN:
    """路径价值贝叶斯分类器：P(SUCCESS | 路径特征)。"""

    def __init__(self, graph=None):
        self.graph = graph
        self.prior = None
        self.likelihood = None
        self.n = 0

    # ------------------------------------------------------------------
    # 训练样本构造
    # ------------------------------------------------------------------
    def collect_training_samples(self, qa_list, graph=None, n_walks=6, seed=42):
        """正例 = 标准路径前缀；负例 = free 随机游走且未命中的路径。"""
        graph = graph or self.graph
        rng = random.Random(seed)
        samples = []

        for qa in qa_list:
            goal = set(qa["goal"])
            # 正例：标准路径的所有前缀（含完整路径）
            prefix = []
            for triple in qa["path"]:
                prefix.append(triple)
                feats = _discretize_path(prefix, graph)
                if feats:
                    samples.append(dict(feats, level="SUCCESS"))
            # 负例：随机游走
            collected = 0
            attempts = 0
            while collected < n_walks and attempts < n_walks * 8:
                attempts += 1
                walk = _random_walk(qa["start"], goal, graph, qa["hops"], rng)
                if walk is None:
                    continue
                feats = _discretize_path(walk, graph)
                if feats:
                    samples.append(dict(feats, level="FAIL"))
                    collected += 1
        return samples

    # ------------------------------------------------------------------
    # 拉普拉斯平滑学习（复用 bayesian_network 思路）
    # ------------------------------------------------------------------
    def _learn(self, samples):
        n = len(samples)
        level_count = {lvl: 0 for lvl in LEVELS}
        for s in samples:
            level_count[s["level"]] += 1
        prior = {lvl: (level_count[lvl] + 1) / (n + len(LEVELS)) for lvl in LEVELS}

        count = {feat: {lvl: {b: 0 for b in VALUE_SETS[feat]} for lvl in LEVELS}
                 for feat in FEATURES}
        for s in samples:
            for feat in FEATURES:
                count[feat][s["level"]][s[feat]] += 1

        likelihood = {}
        for feat in FEATURES:
            V = len(VALUE_SETS[feat])
            likelihood[feat] = {}
            for lvl in LEVELS:
                denom = level_count[lvl] + V
                likelihood[feat][lvl] = {
                    b: (count[feat][lvl][b] + 1) / denom for b in VALUE_SETS[feat]
                }
        return prior, likelihood, n

    def fit(self, qa_list=None, graph=None, n_walks=6, seed=42):
        graph = graph or self.graph
        qa_list = qa_list if qa_list is not None else QA_SET
        samples = self.collect_training_samples(qa_list, graph, n_walks, seed)
        self.prior, self.likelihood, self.n = self._learn(samples)
        return self

    # ------------------------------------------------------------------
    # 推断
    # ------------------------------------------------------------------
    def _prob_success(self, feats):
        """返回 P(SUCCESS | feats)（与 FAIL 归一化后的 SUCCESS 后验）。"""
        p_succ = self.prior["SUCCESS"]
        p_fail = self.prior["FAIL"]
        for feat in FEATURES:
            p_succ *= self.likelihood[feat]["SUCCESS"][feats[feat]]
            p_fail *= self.likelihood[feat]["FAIL"][feats[feat]]
        total = p_succ + p_fail
        if total <= 0:
            return 0.5
        return p_succ / total

    def score_path(self, path_triples, graph=None):
        """对一条路径（三元组列表）输出成功概率 [0,1]。"""
        graph = graph or self.graph
        if self.prior is None:
            raise RuntimeError("请先调用 fit() 训练")
        feats = _discretize_path(path_triples, graph)
        if feats is None:
            return 0.5
        return self._prob_success(feats)

    def __call__(self, state, graph=None):
        """供 A* 注入：对搜索中的部分状态（state.path）打分。"""
        graph = graph or self.graph
        return self.score_path([tuple(t) for t in state.path], graph)

    def prob_of_features(self, feats):
        """给定离散特征字典，返回 P(SUCCESS)。供外部评估区分度使用。"""
        return self._prob_success(feats)

    def summary(self):
        return {
            "n_samples": self.n,
            "prior_success": round(self.prior["SUCCESS"], 3) if self.prior else None,
            "features": FEATURES,
        }


def demo():
    graph = build_knowledge_graph()
    clf = PathValueBN(graph).fit(QA_SET, graph)
    print("训练样本 %d 条 | 先验 P(SUCCESS)=%.3f"
          % (clf.n, clf.prior["SUCCESS"]))
    # 取一条标准路径 vs 一条偏离路径对比
    qa = QA_SET[7]  # Q8 标准路径
    std = qa["path"]
    dev = [std[0], ("机器学习", "先修", "线性代数"),  # 偏离：应到 人工智能
           ("线性代数", "先修", "高等数学")]
    print("标准路径成功概率 = %.3f" % clf.score_path(std, graph))
    print("偏离路径成功概率 = %.3f" % clf.score_path(dev, graph))


if __name__ == "__main__":
    demo()
