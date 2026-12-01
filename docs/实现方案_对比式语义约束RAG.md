# 低资源条件下的对比式语义约束 RAG 框架

**应用域：学业预警问答 ｜ 路线：保留式重构 + 页面换主题**

| 项目 | 取值 |
| --- | --- |
| 输入 / 输出 | 自然语言问题 → 答案 + 引用片段 + 幻觉提示 |
| 低资源口径 | 标注问答 320 题（人工仅 40）+ 干净片段约 380 条 + 无句级平行语料（仅 120 条术语对照） |
| 双语口径 | 教务文档真实的中英混排：数据结构 / Data Structures / DS，不是冷门语种 |
| 交付物 | 可运行代码 + RAG 控制台页面 + `results/rag/metrics.csv` + 控制台同表打印；不写报告、不生成 SVG |
| 页面 | 旧预警列表 / 详情 / 数据集页下线，`app.py` 改为 RAG 问答与指标控制台 |

## 一、结论

1. 业务域不变，任务从「判等级」换成「答问题」；判等级仍由规则引擎做，只用它生成标准答案。
2. 流水线八步：意图识别 → 实体链接 → 混合召回 → 定向扩展 → 融合重排 → 可信度门 → 生成 → 双层校验与风险门。
3. 删除 2553 行、保留约 67%：搜索内核只留 BFS / A*，报告生成入口、旧报告层、旧可视化层与旧页面一起清掉；`app.py` 与模板/样式改造为 RAG 控制台，其余模块换岗保留。
4. 三个旧引擎只做门与反证：D-S 判参考可信度，贝叶斯网络估幻觉概率，归结引擎给 claim 反证。
5. 幻觉率用 F 类反事实扰动题客观判定：扰动画像字段使 gold 改变，模型仍答旧值即为幻觉。

## 二、关键原理

| 机制 | 做法 | 解决什么 | 落到哪一步 |
| --- | --- | --- | --- |
| 双语对比编码 | 中英混排文本映射到共享 128 维空间，两塔共享参数、加语言偏置；InfoNCE 为主损失，冲突片段作额外负样本 | 同一实体的三种写法召回不一致；「实体全对、关系错」的片段分不开 | 第 3 步 |
| 混合召回 + 定向扩展 | 双塔给片段级候选，BFS 从锚点做 2~3 跳补链；意图明确走 A* 关系约束，模糊走 BFS 全收 | 多跳问题（「为什么判橙色」需挂科 + 缺勤两条证据）靠单片段凑不齐 | 第 4 步 |
| 对比式重排 | 12 维特征打分，保留 5~6 条；阈值在 dev 上标定 | 小知识库噪声大；过期条例、字段缺失必须降权 | 第 4 步 |
| 两道门 | D-S 融合四源检索证据判「可信 / 可疑 / 不可用」；BN 由检索质量估 P(幻觉) | 参考本身不可靠时先拦住，不让生成器背锅；高风险题强制复检或拒答 | 第 5 步 |
| 双层事实校验 | claim 取反与规章 / 画像事实归结出符号判定，余弦兜底处理改述；三值 SUPPORT / CONTRADICT / UNVERIFIED | 幻觉提示从「没依据」变成「与 U00031 的挂科门数冲突」；F 类扰动给客观判据 | 第 5 步 |

MCTS 被删除：分支价值由双塔分 + 关系先验直接给出，随机模拟在 30ms 预算下更噪且不可复现，讲不清降低哪个指标。

## 三、保留与删除清单

| 对象 | 行数 | 处置 | 一句话理由 |
| --- | --- | --- | --- |
| `search/mcts.py` | 202 | 删整文件 | 岗位被双塔分替代 |
| `generate_deliverables.py` | 384 | 删整文件 | 旧报告生成入口，且依赖 mcts |
| `experiments.py` | 约 200 | 重写 | 三算法对比改为 A/B/C 九组 |
| `eval/report.py` | 474 | 删整文件 | 旧五段式报告无消费方 |
| `eval/deliverables.py` | 217 | 删整文件 | 旧页面下线后无处装配 |
| `eval/failure_cases.py` | 443 | 删整文件 | 只服务旧失败案例报告 |
| `viz/search_tree_viz.py` | 453 | 删整文件 | 旧搜索树 SVG 不在新交付内 |
| `eval/metrics.py` 旧扩展节点段 | 约 180 | 删 | 新框架无搜索树，旧报告也已删 |
| `viz/cases/*.svg`、`results/06_*` | 236KB | 删 | 旧页面缩略图不再引用 |
| `app.py` + 模板 + 样式 | 约 1221 | 改造 | 换成 RAG 问答与指标控制台 |
| `data/students_real.json` | 2.9MB | 抽样脱敏 | 200 人入片段，其余作库外实体测拒答 |

合计删除 2553 行（202 + 384 + 200 + 474 + 217 + 443 + 453 + 180），保留 5249 / 7802 ≈ 67%；改造约 1300 行，新增约 1800 行（语料 600 / 编码器 350 / 重排 250 / 校验 300 / 页面 300）。

## 四、流水线

```text
[0] 意图识别   expert/rules.py                 → qtype、关系序列、跳数
[1] 实体链接   search/graph.py + 中英别名表      → 学号 / 课程 / 专业 / 条款锚点
[2] 混合召回   enc/dual_encoder.py（top20）‖ search/bfs.py（2~3 跳）→ 候选片段
[3] 定向扩展   search/astar.py + heuristic.py   → 补齐断链
[4] 融合重排   retrieve/rerank.py + evidence_value.py → 保留 5~6 条
[5] 可信度门   uncertainty_reasoning.py         → 可信 / 可疑 / 不可用
[6] 生成       llm/generator.py                 → 答案 + cited[]
[7] 校验修正   factcheck.py + resolution_engine.py + bayesian_network.py → 三值判定 / 复检 / 拒答
```

单题开销目标 30ms；`[3]` 只补 `[2]` 未覆盖的跳数，不做全图搜索。

## 五、数据格式

片段（约 380 干净 + 140 噪声，噪声比 0.37）：

```text
{doc_id, type: rule|program|profile|case|noise, lang: zh|en|mix, title, text,
 fields, triples, topic, noise: bool, conflict_with: doc_id|null, version: current|2019}
```

| 类型 | 数量 | 内容 |
| --- | --- | --- |
| 规章卡 | 60 | 等级阈值、重修缓考、退学警示、申诉、解除条件 |
| 培养方案卡 | 45 | 课程目录、学分、先修要求（中英混排） |
| 画像卡 | 220 | 200 名学生各 1 卡 + 20 张按等级/专业汇总的字段卡 |
| 案例卡 | 55 | 某生判级理由 + 引用条款 |
| 噪声卡 | 140 | 2019 版过期阈值、同名课不同专业要求、经验帖、无关通知；必须带 `conflict_with` |

问答集 320 题：A 画像事实 80 / B 规则查询 60 / C 多跳判定 100 / D 边界对比 40 / E 跨语言 40 / F 反事实扰动 100。按学生与规章主题做 doc 级划分，train 60% / dev 15% / test 25%；F 类只用 test 学生。

术语表 `data/langpacks/zh_en.tsv` 四列制表符分隔：`中文\t英文\t缩写\t主题`，约 120 行。

## 六、实施步骤

总览：

| 步骤 | 主题 | 核心产物 | 验收一句话 |
| --- | --- | --- | --- |
| 1 | 清仓与语料层 | `corpus.json`、`qa_rag.json`、`profile_subset.json` | 数量与扰动断言通过；旧 `app.py` 到第 7 步重建后再验启动 |
| 2 | 基线与指标 | BM25、MockGenerator、新指标函数 | B 组三个锚点数字可复现 |
| 3 | 双语对比编码器 | `enc/dual_encoder.py`、`encoder.json` | dev `Recall@5` 比 BM25 高 ≥ 10 个百分点 |
| 4 | 混合召回与重排 | BFS 收集模式、A* 意图先验、`rerank.py` | 噪声率 < 10% 且 `Recall@5` 不降 |
| 5 | 门与校验 | D-S 门、BN 门、`factcheck.py` | 幻觉检出 F1 ≥ 0.75，CFR 显著低于 B 组 |
| 6 | 实验编排与落盘 | `pipeline.py`、重写的 `experiments.py` | 九组指标无空缺，重跑逐位一致 |
| 7 | 页面换主题 | 新 `app.py`、`templates/rag.html`、`static/rag.css` | 首页可问答，指标与 CSV 逐位一致 |

### 步骤 1：清仓与语料层

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `search/mcts.py` | 整文件删除 | — | 无残留 import |
| `generate_deliverables.py`、`eval/report.py`、`eval/deliverables.py`、`eval/failure_cases.py`、`viz/` | 整文件删除 | — | 旧 `app.py` 此时会缺依赖，第 7 步重建后统一验收 |
| `experiments.py` | 删 mcts 分支与旧对比主体 | 保留 `collect_silent()` | 模块可导入 |
| `eval/metrics.py` | 删旧扩展节点 / 冗余路径段 | 旧 `avg_expanded` 一并移除 | 旧报告已删，无引用 |
| `viz/cases/*.svg`、`results/06_*` | 删除 | — | 旧缩略图不再引用 |
| `data/langpacks/zh_en.tsv` | 从 `kg.py` / `warnings.py` 抽中英对照 | 约 120 行，4 列 TSV | 三种写法指向同一 `doc_id` |
| `data/corpus.py` | `build_corpus(students, rules, kg_pairs, terms, seed=7)`、`load_corpus(path)` | `data/corpus.json`；380 干净 + 140 噪声 | 各类型 ±10，噪声卡均带 `conflict_with` |
| `tools/import_students_xlsx.py` | 增加 `--sample 200 --seed 7` | `data/profile_subset.json`，哈希脱敏 | 仅留 GPA / 挂科门数 / 缺勤率 / 已修课程 / 等级 |
| `data/qa_rag.py` | `build_qa()`、`perturb(qa_item, field, delta)`、`split_doc_level(ratio=(0.6,0.15,0.25))` | `data/qa_rag.json`，320 题 | 六类 80/60/100/40/40/100；F 扰动后等级与 gold 都变；train/test 的 `doc_ids` 无交集 |
| 命令 | `python -m data.corpus --check`、`python -m data.qa_rag --check`、`python -c "import data.corpus, data.qa_rag"` | — | 三条全通过；`import app` 留到第 7 步 |

### 步骤 2：基线与指标

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `retrieve/bm25.py` | 中文 1~3 gram + 英文词切分，IDF 加权 | `k1=1.5, b=0.75`；`search(q,docs,k=20)`、`mine_hard_negs()` | top20 可复现 |
| `llm/generator.py` | `MockGenerator(seed=7, inject_rate=0.15)`；`LLMGenerator` 走 `client.py` | 注入模式 `normal / stale_value / wrong_relation / unsupported` | 同种子输出一致 |
| `eval/metrics.py` | 追加 13 个新函数 | `recall_at_k`、`mrr`、`ndcg`、`noise_rate`、`stale_rate`、`accuracy_l1_l2_l3`、`cite_precision`、`hallucination_rate`、`counterfactual_hallucination_rate`、`detect_prf`、`delta_hr` 等 | 输入统一为 `rows`；口径唯一来源 |
| `eval/smoke.py` | 只跑 B 组前 20 题 | 控制台打印 `Recall@5`、L1、幻觉率 | `results/rag/runs/B_smoke.json`，两次一致 |

### 步骤 3：双语对比编码器

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `enc/dual_encoder.py` | `DualEncoder`：`featurize` / `encode` / `fit` / `save` / `load` / `index` | 中文 1~3 gram + 英文词与词内 3~4 gram，约 1.3 万维，IDF + L2；两塔共享 `W(V×128)` + 语言偏置 | 权重可存取 |
| 训练数据 | 正样本 = 问题↔`gold_docs`；硬负样本 = BM25 前 5 非 gold；冲突负样本 = 噪声卡 `conflict_with` | `L = L_nce + 0.3·L_rank + 0.5·L_fact` | 三类样本齐全 |
| 优化 | batch 64，30 轮，SGD 动量 0.9，lr 0.05，warmup 3 轮，τ=0.07，seed=7 | `results/rag/encoder.json`；`--no-numpy` 时 d=64、20 轮 | dev `Recall@5` ≥ BM25 + 10 个百分点 |
| 统计 | 中英混排题单独报数 | 术语覆盖率 < 60% 的题单列 | 覆盖率先算出来 |

### 步骤 4：混合召回与重排

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `search/bfs.py` | `solved()` 加收集模式，新增 `search_collect(start, graph, hops, relations, max_nodes)` | 到跳数预算即返回访问片段集合 | 不漏多跳证据 |
| `search/astar.py` + `heuristic.py` | `h(n)` 改为「分支支撑问题意图的可能性」 | 明确意图走 A* 关系约束；模糊问题走 BFS 全收 | C6 消融记录噪声率与扩展节点 |
| `ml/evidence_value.py` | 由 `path_value_clf.py` 改造，过滤无用证据链 | 二值判断 | 证据链平均补回 ≥ 0.3 条 gold |
| `retrieve/rerank.py` | 12 维特征：双塔分 / BM25 分 / 实体命中 / 关系词命中 / 术语匹配 / 类型匹配 / 长度比 / 版本新旧 / 字段完备度 / 跳数匹配 / 共现实体 / 偏置 | sigmoid + 成对 logistic，L2=1e-3，lr=0.1，200 轮；负样本 60% 假阳性 + 30% 冲突 + 10% 随机；`τ_keep` dev 标定 | dev 噪声率 < 10% 且 `Recall@5` 不降 |

### 步骤 5：门与校验

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `uncertainty_reasoning.py` | 输入改四源：双塔分档 / 重排分档 / 术语覆盖率 / 证据链连通性 | 输出可信 / 可疑 / 不可用；`K>0.4` 强制校验，`K>0.6` 拒答 | 逐题明细保留证据明细 |
| `bayesian_network.py` | 特征 `{top1 分档, 重排通过率, 跨语言, 跳数, D-S 判决}` → `P(幻觉)` | `P>0.5` 二次校验；`P>0.75` 且 D-S 可疑 → 拒答 | 拒答样本单列 |
| `verify/factcheck.py` | `split_claims` / `verify_claim` / `check` / `revise` / `evaluate_detector` | 符号层用 `resolution_engine.py` 归结；语义层余弦兜底 `s_max≥0.55` | 幻觉检出 F1 ≥ 0.75 |
| 判定规则 | claim 取反 → 空子句 CONTRADICT、正向可证 SUPPORT、都不通 UNVERIFIED | `halluc_score=(1.0·N_c + 0.5·N_u + 0.2·N_p)/N_claim`；`τ_h=0.34` 触发修正 | 修正后复检并报残留幻觉率 |
| 启用范围 | 符号反证只对完备字段（GPA / 挂科门数 / 缺勤率 / 等级阈值） | 其余走语义兜底 | CSV 注明启用范围 |

### 步骤 6：实验编排与落盘

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `pipeline.py` | `ContrastiveRAG.answer(question, mode)` 只切开关 | mode 见下表 | 各组走同一代码路径 |
| `eval/ablation.py` | 逐题配对差 + 1000 次 bootstrap 95% CI；幻觉率 McNemar | 不显著写「不显著」 | 统计列无空缺 |
| `optimize/ga.py` | 搜 `λ1 / λ2 / τ_keep / keep_n` | `results/rag/runs/ga.json` | 替代手工网格 |
| `experiments.py` | 重写为唯一入口 | `python experiments.py --groups all`；`--live` 跑 40 题子集 | CSV 与控制台同表；重跑逐位一致 |
| `results/rag/` | `metrics.csv`（一行一组、一列一指标，含 mock/live 口径列）、`runs/<group>.json` | 逐题明细含 D-S 证据明细 | 九组 × 全部指标无空缺 |

实验组与 `mode` 对应：

| 组 | mode | 检索 / 重排 / 校验 |
| --- | --- | --- |
| A | `llm_only` | 无 / 无 / 无 |
| B | `mono_rag` | BM25 top3 / 无 / 无 |
| C | `full` | 双塔+子图 / 有 / 有 |
| C1 | `full_wo_rerank` | 双塔+子图 / 无 / 有 |
| C2 | `full_wo_check` | 双塔+子图 / 有 / 无 |
| C3 | `single_tower` | 单语双塔 / 有 / 有 |
| C4 | `no_ds_gate` | 双塔+子图 / 有 / 有（无 D-S） |
| C5 | `no_version` | 双塔+子图 / 有（去第 8 维） / 有 |
| C6 | `bfs_only` | 双塔 + BFS 全展开 / 有 / 有 |

### 步骤 7：页面换主题

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `app.py` | 删 `from eval import deliverables as D` 与旧预警路由；保留 Flask 启动方式 | 新增 `GET /`、`POST /api/ask`、`GET /api/metrics`、`GET /api/case/<qid>` | `python -c "import app"` 通过；旧 `/dashboard` 等路由返回 404 |
| `POST /api/ask` | 调 `pipeline.answer(q, mode)` | 返回 `answer / cited / halluc_score / 幻觉提示 / D-S 判决 / BN 概率 / 术语覆盖率` | 切换 mode 结果随之变化 |
| `GET /api/metrics` | 读 `results/rag/metrics.csv` | 表格 JSON | 与 CSV 逐位一致 |
| `templates/rag.html` | 替换旧模板：问题输入框 + mode 下拉 + 答案卡 + 引用片段列表 + 幻觉提示区 + 九组指标表 | 深色渐变 + 毛玻璃卡片 + 红色强调色 | 首页可完整走通一次问答 |
| `static/rag.css` | 替换旧样式 | 与上面同一视觉语言 | 页面无旧预警等级配色残留 |
| 隐私 | 只显示脱敏 ID 与聚合指标 | 不展示完整个人画像 | 抽查页面无真实学号 / 姓名 |

## 七、指标

`Recall@5`、`MRR@10`、`nDCG@5`、噪声率、过期条例率、准确率 L1/L2/L3（精确匹配 / 要点覆盖 ≥0.8 / 字符 F1）、引用正确率、幻觉率 HR、**反事实幻觉率 CFR**、检出 P/R/F1、修正增益 ΔHR。

预期量级（仅作参考，以实测替换）：`Recall@5` BM25 0.44 → 双塔 0.63 → 双塔+重排 0.80；噪声率 0.42 → 0.09；HR A 0.45 → B 0.29 → C 0.12；CFR A 0.55 → C 0.15。

## 八、目录与接口

```text
student_warning_system/
├── app.py                        # 改造：RAG 控制台 + 三个 JSON 接口
├── pipeline.py                   # 新增：八步编排
├── experiments.py                # 重写：九组实验唯一入口
├── data/  corpus.py, qa_rag.py, langpacks/zh_en.tsv, profile_subset.json
├── enc/   dual_encoder.py
├── retrieve/  bm25.py, dense.py, rerank.py
├── llm/   client.py（抽自 assist.py）, generator.py
├── verify/    factcheck.py
├── ml/    evidence_value.py（由 path_value_clf.py 改造）
├── search/    state, graph, bfs, astar, heuristic（mcts 已删）
├── expert/rules.py, optimize/ga.py, eval/{metrics,ablation,smoke}.py
├── templates/rag.html, static/rag.css   # 替换旧模板与样式
└── results/rag/{metrics.csv, runs/, encoder.json}
```

四个核心类：`DualEncoder`、`ContrastiveReranker`、`FactChecker`、`ContrastiveRAG`，签名见步骤 3~6。

## 九、纪律与风险

1. 指标只在 `eval/metrics.py` 定义；结论与页面数字都只引用 `metrics.csv`，不手抄。
2. 默认 mock、可复现；`--live` 才请求真实模型，失败显式报错，不静默退回 mock。
3. 同源泄漏：gold 与知识库同源于规则，靠 doc 级划分 + 40 题人工难集 + F 类扰动对冲。
4. 符号反证依赖封闭世界假设，只对完备字段启用，CSV 需注明启用范围。
5. mock 幻觉率是注入参数，只能证明机制有效；真实结论必须跑 `--live` 40 题子集。
6. 隐私：画像只入脱敏抽样 200 人，页面只显示脱敏 ID 与聚合指标。
