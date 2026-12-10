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
| 一道门 + 一道复检触发 | D-S 融合四源检索证据判「可信 / 可疑 / 不可用」；BN 由五源证据估 P(幻觉)，超 0.10 触发强制复检 | 参考本身不可靠时先拦住，不让生成器背锅；高风险题强制复检。BN 原设的拒答档已裁撤——朴素贝叶斯先验极低，C 组 bn_prob 上界仅 0.133，够不着拒答线，该分支从未触发 | 第 5 步 |
| 双层事实校验 | claim 取反与规章 / 画像事实归结出符号判定，余弦兜底处理改述；三值 SUPPORT / CONTRADICT / UNVERIFIED | 幻觉提示从「没依据」变成「与 U00031 的挂科门数冲突」；F 类扰动给客观判据 | 第 5 步 |

MCTS 被删除：分支价值由双塔分 + 关系先验直接给出，随机模拟在 30ms 预算下更噪且不可复现，讲不清降低哪个指标。

## 三、保留与删除清单

| 对象 | 行数 | 处置 | 一句话理由 |
| --- | --- | --- | --- |
| `search/mcts.py` | 202 | 删整文件 | 岗位被双塔分替代 |
| `generate_deliverables.py` | 384 | 删整文件 | 旧报告生成入口，且依赖 mcts |
| `experiments.py` | 约 200 | 重写 | 三算法对比改为 A/B/C 七组 |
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
[2] 混合召回   retrieve/{bm25,dense}.py（各自 top20）→ 候选片段
[3] 图扩展     search/astar.py:collect_intent()  → 2~3 跳内按意图补片段（C6 换 bfs）
[4] 融合重排   retrieve/rerank.py（12 维 logistic）→ 保留 5~6 条
[5] 可信度门   uncertainty_reasoning.py         → 可信 / 可疑 / 不可用
[6] 生成       llm/generator.py                 → 答案 + cited[]
[7] 校验修正   verify/factcheck.py + resolution_engine.py + bayesian_network.py → 三值判定 / 复检 / 拒答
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
| 画像卡 | 220 | 200 名学生各 1 卡 + 20 张按等级/专业汇总的字段卡；正文含两学期均分与差值，等级条款的「均分下滑」分支可由片段直接复算 |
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
| 3 | 双语对比编码器 | `enc/dual_encoder.py`、`encoder.json`、`eval/equivalence.py` | dev 等价类口径 `nDCG@5` ≥ 0.78 且无学号题 `Recall@5` ≥ 0.70，学号题不退化（实测 0.949 / 0.952 / 1.000） |
| 4 | 混合召回与重排 | BFS 收集模式、A* 意图先验、`rerank.py` | 噪声率 < 10%，`nDCG@5` 高于 B 组且 `Recall@5` 不降 |
| 5 | 门与校验 | D-S 门、BN 复检触发、`factcheck.py` | 幻觉检出 F1 ≥ 0.75（对模型原始输出口径；闭环后残留检出另记 `detect_final`），CFR 不高于 B 组（分母固定为 F 题总数，排除拒答与「引用条款」误判） |
| 6 | 实验编排与落盘 | `pipeline.py`、重写的 `experiments.py` | 七组指标无空缺，重跑逐位一致 |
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
| `llm/generator.py` | `MockGenerator(seed=7, inject_rate=0.15)`；`LLMGenerator(client, max_refs=3)` 与 Mock 同协议 | 注入模式 `normal / stale_value / wrong_relation / unsupported`；系统提示要求「只依据参考片段、数值不得改写、结论标 `[片段编号]`」 | 同种子输出一致；无参考时直接拒答不发请求 |
| `llm/client.py` | 从 `assist.py` 抽出文本通道：端点补 `/chat/completions`、密钥体检、usage 累计 | `complete(messages, temperature, max_tokens) -> text`；环境变量 `LLM_ENDPOINT / LLM_MODEL / LLM_API_KEY / LLM_TIMEOUT`；TLS 一律校验证书 | 未配置、HTTP 错误、响应为空一律抛 `LLMError`，不静默退回 mock |
| `eval/metrics.py` | 追加 13 个新函数 | `recall_at_k`、`mrr`、`ndcg`、`noise_rate`、`stale_rate`、`accuracy_l1_l2_l3`、`cite_precision`、`hallucination_rate`、`counterfactual_hallucination_rate`、`detect_prf`、`delta_hr` 等 | 输入统一为 `rows`；口径唯一来源 |
| `pipeline.py` | `Context(seed, inject_rate, live=False)`（语料 + 索引 + 生成器只建一次）、`answer(question, mode, k)` | A 不检索；B 走 BM25 top-20、学号命中时画像卡置顶（`promote_entity_key`）、取 top-k 送生成器；`live=True` 时 `Context` 用 `LLMGenerator` 并暴露 `source`；七组 mode 全在 `MODE_SPEC` 里，未知 mode 抛 `ValueError` | `--groups all` 一次跑完七组；缺配置或调用失败时 `--live` 直接报错退出，不退回 mock |
| `experiments.py` | 重写为唯一入口：`run_group()`、`save_run()`、`sync_metrics_csv()`、`--groups` 分派、`--live` 开关 | 产物 `results/rag/metrics.csv` + `results/rag/runs/<组>.json`；CSV 增 `source` 列标 mock/live，live 组落盘名带 `_live` 并打印 token 用量 | `python experiments.py --groups A,B` 跑通；重跑逐位一致；控制台表 = CSV |

### 步骤 3：双语对比编码器

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `enc/dual_encoder.py` | `Featurizer`：术语包把「数据结构 / Data Structures / DS」压成同一 token，叠加中文 1~3 字元 + 英文词与词内 3~4 字元；`DualEncoder` 双塔共享投影 | 哈希桶 8192 + `numpy` float32 稠密向量（缺 `numpy` 时才退回纯 Python 稀疏 dict）；d=128，τ=0.07，batch 16，lr 5e-4，动量 0.9 | `encode_questions / encode_docs / index / search / save / load` 齐备；权重存 `.npz`（float32 原样往返），存取后编码逐位一致 |
| `eval/equivalence.py` | 同义条款等价类：5 个等级 × 3 份出处（校级条例 / 学院细则 / 学生手册）共 15 条，阈值逐字相同 | `gold_classes()` 归并、`classify_rows()` 把 gold 与召回都压成类代表 id 并去重 | 只作用于评分行，索引与候选仍是全库；严格口径原值留在 `*_strict` |
| 训练数据 | 正样本 = 问题 ↔ `gold_docs`；硬负样本 = BM25 前 5 非 gold；冲突负样本 = 噪声卡 `conflict_with`；同义条款并入正类（多正样本 InfoNCE） | 只用 train 划分，dev 只作选型 | 三类样本齐全，train 与 test 文档无交集；同义条款不被当互斥负例 |
| 损失 | `L = L_nce + λ1·L_rank + λ2·L_fact` | `L_nce` 为多正样本 InfoNCE（同类候选共享正例质量）；`L_fact = softplus(m − s⁺/τ + s⁻/τ)`，λ1/λ2 由 `python -m eval.tune_lam` 在 3×3 网格上标定（实测不敏感，取 0.5/0.5） | `--gradcheck` 数值对拍相对误差 < 2e-3 |
| 验收 | 每轮评 dev 分层指标，按「nDCG@5、MRR@10、无学号 R@5」三项平均选轮次 | `python -m enc.dual_encoder --epochs 24` | 见下方「验收口径」，五条全过才进第 4 步 |

**实测（dev 48 题，`--epochs 24`，最优轮 8，综合分 0.9642）**

| 方案 | R@5 | MRR@10 | nDCG@5 |
| --- | --- | --- | --- |
| BM25 基线（等价类口径） | 0.896 | 0.854 | 0.852 |
| 稠密（无实体键） | 0.979 | 0.969 | 0.972 |
| 稠密 + 实体键 | 0.979 | 0.969 | 0.972 |
| ↳ 严格口径对照 | 0.979 | 0.875 | 0.814 |
| BM25 ↳ 严格口径对照 | 0.896 | 0.854 | 0.852 |

分层（稠密 + 实体键）：含学号 27 题 R@5 1.000 / MRR 1.000 / nDCG 1.000；无学号 21 题 R@5 0.952 / MRR 0.929 / nDCG 0.935。分型 nDCG：A 1.000、B 1.000、C 1.000、D 1.000、E 0.772。实体键置顶对稠密通道没有额外增益（两行数字相同），说明编码器自己就能把带学号的查询排到画像卡——这条规则留作兜底。

**为什么默认轮数 24**：补两学期均分重训后，第 8 轮综合分就到顶（0.9642），第 9~24 轮在 0.951~0.964 之间来回波动、不再上升，loss 却从 0.53 一路降到 0.41——继续训是在拟合 dev 的噪声。仍保留 24 轮而不砍到 8 轮，是因为 dev 只有 48 题，单轮 nDCG 差 0.01 就是一道题，靠一轮的偶然高分定权重不稳；多跑几轮才能看清「0.951~0.964」这个平台区，选轮本身就是在这个平台里挑一个点。dev 全量 `Recall@5` 停在 0.979（21 道无学号题里 E 类丢 1 道），E 类的增量留给第 4 步混合召回（BM25 通道对中英对照术语表敏感），不在第 3 步追。

**为什么默认 numpy 稠密**：环境已装 `numpy 2.5.5`（`requirements.txt` 已声明 `numpy>=2.1`），双塔的投影与批量余弦直接用 `float32` 矩阵乘即可，24 轮训练实测约 26 秒。纯 Python 稀疏 dict 只在导入不到 numpy 的机器上当兜底，不作为主路径；权重统一存 `.npz`，float32 写入读出原样一致，「逐位一致」的验收才站得住。

**验收口径（为什么不再用 `Recall@5 ≥ BM25 + 10pp`，以及为什么要等价类）**

第 2 步加了学号精确匹配后，BM25 在 dev 上全量 `Recall@5` 已到 0.896，其中含学号的 27 题是 1.000——这部分本来就顶满，双塔不可能再涨。原口径 +10pp 要求 0.912，等于要求 21 道无学号题从 12 道命中提到 17 道（81%），而这一档恰恰是最难的 D/E 类；验收线一开始就贴着天花板。

更关键的是 gold 本身有问题：每个预警等级都有 3 条阈值逐字相同、只差出处的条款，而 C/D/F 类题的 gold 只指向其中一条，题目又不点明出处。严格口径下 D 类稠密召回的 6 题里 5 题命中同等级的其他副本却被判 0——这不是模型错，是尺子错了。所以检索指标改走**等价类口径**：同类任一条款命中即算命中，类内多条同时进前 k 只算一个相关单元（回收表与金标表同粒度，nDCG 的 IDCG 不会被副本撑大）。严格口径同时打印，只用于看明细、不做验收。

| 项 | 基线（BM25 dev，等价类，n=48） | 通过线 | 实测 | 作用 |
| --- | --- | --- | --- | --- |
| dev `nDCG@5`（全量） | 0.852 | **≥ 0.78** | 0.972 | 主口径，考察排序整体质量 |
| dev `MRR@10`（全量） | 0.854 | **≥ 0.85** | 0.969 | 主口径，衡量首条证据的名次稳定性 |
| dev `Recall@5`（无学号 21 题） | 0.762 | **≥ 0.70** | 0.952 | 结构口径。D 类（判级对比）与 E 类（跨语言）全在这里 |
| dev `Recall@5`（含学号 27 题） | 1.000 | **不得低于基线** | 1.000 | 防线，不拿已满分的子集换分 |
| dev `Recall@5`（全量） | 0.896 | **不得低于基线** | 0.979 | 防线 |

D 类不单设门槛：dev 只有 6 题，一题动 16.7pp，噪声比信号大；D 类的效果在 test（10 题）上单独报，作为叙述材料而非验收条件。

> 基线由 `enc/dual_encoder.py` 读 `runs/B_dev.json` 的 `rows` 现场重算（`_baseline()`），保证与待测模型同一把尺；不读该文件里的 `summary`，因为那是严格口径。

**已知缺口（留给第 4 步）**

1. **F 类召得回条款，但排不进第一位**：dev 划分里没有 F 类（反事实改档），100 道 F 全在 test。纯稠密 `nDCG@5` test 0.792、F 类单看 0.696，但 R@5 是 95/100——top5 里 57% 是条款、22% 画像卡、14% 案例卡、6% 噪声。所以不是「召不回」，是名次靠后：反事实题面把改档后的四个数值全列出来，与画像卡和案例卡的字面重合更高，条款被挤到第 3~5 位，nDCG 因此低。第 4 步的 A* 意图定向扩展接的就是这个活（混到 C 组后 F 类 0.908）。
2. **E 类跨语言不靠编码器**：`python -m enc.dual_encoder --diagnose` 实测 E 类 trained 0.650 / mono 0.643 / untrained 0.656——训练权重贡献 −0.006（比随机底座还低一点），术语包贡献 −0.007，剩下全靠培养方案卡本身中英双语与词面 3~4 字元。第 4 步混合召回把这块彻底兜住（C 组 E 类 1.000），所以 E 类不能当作「双语对齐有效」的证据；反过来它也是「编码器学的是同义条款、不是跨语言」的旁证。

### 步骤 4：混合召回与重排

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `retrieve/dense.py` | 把编码器包成与 BM25 同接口的通道 | `search()` / `score()`；权重缺失时退回未训练底座并在 `note` 标注 | 通道可替换，不静默冒充已训练 |
| `retrieve/rerank.py` | 混合召回（BM25 top-20 ∪ 向量 top-20）+ 12 维特征 + 成对 logistic 重排 | 特征：BM25 分 / 余弦 / 两路名次 / 类型匹配 / 术语命中 / 版本新旧 / 字段完备度 / 实体精确命中 / 长度 / 非噪声 / 双通道共现 | 权重 `results/rag/rerank.json`；dev 标定保留阈值 τ_keep 与 keep_n |
| 负样本 | 名次靠前的非 gold；另加过期条例 / 噪声卡定向配对 | 否则版本与噪声两维无监督，会被 L2 压到 0 | 两维权重非零 |
| `pipeline.py` | 七组只切开关：C（全框架）、C1（去重排）、C2（去校验）、C3（去编码器）、C6（BFS 全展开） | 全部落地，`MODE_SPEC` 是唯一开关表 | `python experiments.py --groups all` 跑通 |
| 验收 | dev 四档对比：BM25 → Dense → Hybrid → +Rerank | `python -m retrieve.rerank` | 重排相对混合召回为正增益；`noise_rate@5` 低于 B 组；`nDCG@5` 高于 B 组 0.676，`Recall@5` 不低于 0.812 |

### 步骤 5：门与校验

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `uncertainty_reasoning.py` | 输入改四源：双塔分档 / 重排分档 / 术语覆盖率 / 证据链连通性 | 输出可信 / 可疑 / 不可用；阈值按 ROC 工作点标定：`K>0.40` 或 `OK<0.85` 标可疑，`K>0.30` 且 `OK<0.75` 拒答（`python -m eval.gate_calib`） | 逐题明细保留证据明细；`gate_calib.json` 记录标定过程 |
| `bayesian_network.py` | 特征 `{top1 分档, 重排通过率, 跨语言, 跳数, D-S 判决}` → `P(幻觉)` | `P>0.10` 触发强制复检。**拒答档（原 `P>0.40` 且 D-S 可疑）已裁撤**：C 组 `bn_prob` 上界仅 0.133，够不着；B 组虽有 4 题越过 0.40，但 `gate=False` 时 `decision=="suspect"` 不成立，该分支上线至今一次都没拒过题，属死代码。五个特征全在检索侧，与生成幻觉不相关，要它真正发挥拒答作用必须接入校验器的冲突数——现定位为「提示哪些答案值得复检」 | 复检触发次数可数 |
| `verify/factcheck.py` | `split_claims` / `verify_claim` / `check` / `revise` / `evaluate_detector` | 符号层用 `resolution_engine.py` 归结；语义层余弦兜底 `s_max≥0.55` | 幻觉检出 F1 ≥ 0.75 |
| 判定规则 | claim 取反 → 空子句 CONTRADICT、正向可证 SUPPORT、都不通 UNVERIFIED | `halluc_score=(1.0·N_c + 0.5·N_u + 0.2·N_p)/N_claim`；`τ_h=0.34` 触发修正 | 修正后复检并报残留幻觉率 |
| 启用范围 | 符号反证只对完备字段（GPA / 挂科门数 / 缺勤率 / 等级阈值） | 其余走语义兜底 | CSV 注明启用范围 |

**门阈值标定（`python -m eval.gate_calib`）**

在 dev 上造两组题：可答（48 题原样）与不可答（同批题屏蔽 gold 文档，模拟「语料里没有这条证据」），对每个证据信号算 AUC，再扫 (K, OK) 网格取工作点。

| 信号 | 可答 p50 | 不可答 p50 | AUC |
| --- | --- | --- | --- |
| K（冲突质量） | 0.318 | 0.411 | 0.665 |
| OK（可信质量） | 0.967 | 0.797 | 0.830 |
| term_coverage | 0.520 | 0.433 | 0.693 |
| dense_top1 | 0.622 | 0.426 | 0.839 |
| type_consistency（候选，未采用） | 0.667 | 0.667 | 0.465 |
| purity（候选，未采用） | 1.000 | 1.000 | 0.501 |

代码里的工作点保持 **拒答 = K>0.30 且 OK<0.75**，可疑 = K>0.40 或 OK<0.85。重训编码器并补语料后重新标定：该组合在 dev 人造集上误拒 2% / 不可答拒答 38%；网格在「零误拒」预算下搜出的是 OK<0.60（dev 误拒 0% / 拒答 29%）。

**判据方向要说清**：`refuse = K>0.30 and OK<阈值`，OK 越小才越容易拒，所以**下调阈值是收紧条件，不是放宽**。2026-12 曾按「重标工作点 0.60」把 `GATE_REFUSE_OK` 降下去，真实 test 集上拒答从 2/180 直接归零，指标虽略涨（C 组 L1c 0.889→0.900），但门等于失效、C 组与「无门」无法区分，已回滚到 0.75。C 组 180 题按行内 `K` 与 `pignistic.OK` 离线重算三档命中：

| OK 阈值 | 拒答题数 | 命中题型 |
| --- | --- | --- |
| < 0.60 | 0 | — |
| < 0.75（当前） | 2 | F×2 |
| < 0.85 | 114 | F×100、A×2、B×4、D×4、E×4 |

test 只验证不调参：当前阈值下误拒 0.0%、不可答拒答 10.0%（含 F 类）/ 22.5%（排除 F 类）。与重标前（误拒 0.6% / 拒答 50.6%）相比拒答能力明显下降，原因是画像卡补上两学期均分后正文变长、OK 信号尾部抬高，OK<0.75 能拦的样本变少——**但这不是「阈值该调」能解决的问题**：那 22.5% 全部来自 dev 人造的「屏蔽 gold」集，真实题集里几乎没有「该拒答」的样本，唯一可算不可答的 F 类是「证据冲突」而非「证据缺失」。往上调到 0.85 虽能拒 114 题，代价是 100 道 F 全被拒、`cfr_n` 归零，反事实幻觉率指标随之失效。因此阈值维持 0.75，门的适用边界如实写进下面一段。

边界：F 类（反事实）的可信质量与「证据缺失」同档，门对它有系统性误判倾向，七组里 C 组误拒的两道题（F037、F038）都在 F 类。要彻底解决得把校验器的冲突数接进门，纯调阈值只会把误拒挪到别的题型。

### 步骤 6：实验编排与落盘

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `pipeline.py` | `ContrastiveRAG.answer(question, mode)` 只切开关 | mode 见下表 | 各组走同一代码路径 |
| `eval/ablation.py` | 逐题配对差 + 1000 次 bootstrap 95% CI；幻觉率 McNemar | 不显著写「不显著」 | 统计列无空缺 |
| `eval/tune_lam.py` | λ1 / λ2 各取三档，9 次训练；控制组 0.5/0.5，采纳线 +0.005 | `results/rag/lam_grid.json`；τ_keep / keep_n 由 `retrieve/rerank.calibrate` 在 12 组上穷举 | 9 组跑完且结论明确（敏感 / 不敏感）；不覆盖 `encoder.npz` |
| `experiments.py` | 重写为唯一入口 | `python experiments.py --groups all`；`--live` 跑 40 题子集 | CSV 与控制台同表；重跑逐位一致 |
| `results/rag/` | `metrics.csv`（一行一组、一列一指标，含 mock/live 口径列）、`runs/<group>.json` | 逐题明细含 D-S 证据明细 | 七组 × 全部指标无空缺 |

实验组与 `mode` 对应：

| 组 | mode | 检索 / 重排 / 校验 |
| --- | --- | --- |
| A | `A` | 无 / 无 / 无 |
| B | `B` | BM25 top3 / 无 / 无 |
| C | `C` | 双塔+子图 / 有 / 有 |
| C1 | `C1` | 双塔+子图 / 无 / 有 |
| C2 | `C2` | 双塔+子图 / 有 / 无 |
| C3 | `dense="untrained"` | 双塔不加载训练权重（随机底座） / 有 / 有 |
| C6 | `C6` | 双塔 + BFS 全展开 / 有 / 有 |

> 消融组裁撤说明：原 C4（去 D-S 门）与 C5（去过期条例降权）在 mock 评测下与 C 组几乎同分——C4 的全部可观测差异只是「门的 2 次拒答消失、L1 反而 +1.1pp」（门的价值在 live 安全网，mock 无收益可量），C5 只动噪声率 +1.9pp / 过期率 +2pp 两个次要指标。为控制消融规模，两组裁撤，保留主指标差异 ≥3pp 的 C1/C2/C3/C6；`gate=False`、`drop_version` 等开关能力仍保留在代码里，需要时可随时恢复。
>
> BN 拒答档裁撤说明：`BN_REFUSE=0.40` 与「D-S 判可疑」的合取条件从未成立过——C 组 `bn_prob` 上界 0.133 够不着 0.40；B 组 4 题越过 0.40 但 `gate=False`，`decision` 不是 `suspect`。该分支已从 `pipeline.answer` 删除，只保留 `BN_REVISE=0.10` 的强制复检触发。裁撤后重跑 C 组（180 题 mock），summary 各字段逐位不变，确认是死代码而非隐性生效。

### 步骤 7：页面换主题

| 文件 | 动作 | 参数 / 产物 | 验收 |
| --- | --- | --- | --- |
| `app.py` | 删 `from eval import deliverables as D` 与旧预警路由；保留 Flask 启动方式 | 新增 `GET /`、`POST /api/ask`、`GET /api/metrics`、`GET /api/case/<qid>` | `python -c "import app"` 通过；旧 `/dashboard` 等路由返回 404 |
| `POST /api/ask` | 调 `pipeline.answer(q, mode)` | 返回 `answer / cited / halluc_score / 幻觉提示 / D-S 判决 / BN 概率 / 术语覆盖率` | 切换 mode 结果随之变化 |
| `GET /api/metrics` | 读 `results/rag/metrics.csv` | 表格 JSON | 与 CSV 逐位一致 |
| `templates/rag.html` | 替换旧模板：问题输入框 + mode 下拉 + 答案卡 + 引用片段列表 + 幻觉提示区 + 七组指标表 | 深色渐变 + 毛玻璃卡片 + 红色强调色 | 首页可完整走通一次问答 |
| `static/rag.css` | 替换旧样式 | 与上面同一视觉语言 | 页面无旧预警等级配色残留 |
| 隐私 | 只显示脱敏 ID 与聚合指标 | 不展示完整个人画像 | 抽查页面无真实学号 / 姓名 |

**落地情况（已跑通）**

`python app.py` 起在 `127.0.0.1:8080`，四个接口都接既有模块、不复制任何口径：

- `GET /` 渲染单页：提问框 + 七组下拉 + 回答卡（标签 / 6 个指标、四源证据堆叠条、引用片段）+ 七组指标表 + 题号回看；
- `POST /api/ask` 调 `pipeline.answer(question, mode, ctx)`，返回 `answer / cited / refs / gate（含每源 mass 与合成）/ bn_prob / term_coverage / halluc_score / flags / latency_ms`；`switches` 回传该组的检索 / 重排 / 门 / 校验开关，页面据此显示「门未启用 · 证据只记录」而不是把未启用的判决当成拒答；
- `GET /api/metrics` 读 `metrics.csv`，只保留七组（`B_dev`、`B_live_probe` 这类锚点行不进表）；
- `GET /api/case/<qid>?group=C` 读 `runs/<group>.json` 的逐题明细，带 gold 答案与 gold 文档。

两处刻意的取舍：mock 模式下每次提问重置 `MockGenerator(seed=7)`，同一问题反复问结果一致（live 不重置，保留真实随机性）；引用片段只下发 `title / text / type / lang / noise / version`，`fields` 里的课程分数表与 `triples` 不下发。`python -c "import app"` 通过（导入不建索引），`--live` 缺配置在启动时报错退出。

## 七、指标

`Recall@5`、`MRR@10`、`nDCG@5`、噪声率、过期条例率、准确率 L1/L2/L3（精确匹配 / 要点覆盖 ≥0.8 / 字符 F1）、**L1c（gold 原句被答案包含，供 live 读）**、引用正确率、幻觉率 HR（权威集 = gold + 检索片段 + **题干前提**，只统计带数字断言的答案）、**反事实幻觉率 CFR**（F 题上「断言旧等级」的比例，分母固定为 F 题总数，拒答与「引条款带出等级词」不计入分子）、检出 P/R/F1、修正增益 ΔHR。

等级词按语义归一识别，不按字面：`橙色预警`、`橙色`、`橙色（ORANGE）`、`ORANGE` 都算同一档，先剥零宽字符再匹配，英文代码要求前后不是标识符字符（否则 doc_id `rule_lvl_red_3` 里的 `red` 会被当成红色预警）。L2 的等级要点同样按代码比，不再要求答案逐字写出「橙色预警」全称。

检出指标分两套口径，不能混读：

- `detect`（对模型原始输出的检出）：`detected` 在修正之前取值，标签是「该题注入了幻觉」。它衡量检测器本身的能力，检索证据相同的组结果必然相同（B/C/C2 都是同一份 refs，所以列联表一致，均为 TP28/FP12/FN1/TN139），这是口径正确而非指标失效。
- `detect_final`（闭环后的残留检出）：`detected_final` 在修正 / 拒答全部结束后对**最终对外文本**重新取值，标签是 `residual`（最终仍残留的幻觉）。七组的修正开关差异只在这里体现：C/C1/C3/C6 残留 2 题、C2 残留 29 题，列联表随之分开（C 组 TP1/FP1/FN1/TN177，C2 组 TP28/FP12/FN1/TN139）。某组把残留压到 0 时该指标写空（无正例，不拿 0 冒充 F1=0）。

L1 要求与 gold 归一化全等，只对抽取式 mock 成立；真实模型自由作答永远不全等，L1 恒为 0 无区分度。L1c 只问「gold 那句/那个值有没有出现在答案里」，两组都可读，但不替代 L1。

三个检索指标（`Recall@k` / `MRR@k` / `nDCG@k`）在评分前先经 `eval/equivalence.py` 压成等价类粒度：同一规定的三份副本算一个相关单元，召回任一副本即为命中。原因是 15 条等级条款只差出处、gold 只标一条，严格口径会把对的判成错的。噪声率、过期率仍按原始文档计，不做归并。

实测（`--groups all`，test 180，mock，k=3，seed=7，注入率 0.15）：

| 组 | R@5 | nDCG@5 | 噪声率@5 | L1 | HR | CFR | 拒答率 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A 原生生成 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.010 | 0 |
| B BM25 单语 | 0.956 | 0.716 | 0.191 | 0.828 | 0.167 | 0.000 | 0 |
| C 全框架 | 1.000 | 0.949 | 0.047 | 0.883 | 0.000 | 0.000 | 0.011 |
| C1 去重排 | 1.000 | 0.867 | 0.018 | 0.883 | 0.000 | 0.000 | 0.011 |
| C2 去校验 | 1.000 | 0.949 | 0.047 | 0.828 | 0.156 | 0.000 | 0.011 |
| C3 去编码器 | 1.000 | 0.917 | 0.029 | 0.883 | 0.006 | 0.000 | 0.006 |
| C6 BFS 全展开 | 1.000 | 0.873 | 0.056 | 0.883 | 0.000 | 0.000 | 0.011 |

> B 组噪声率 0.191 高于 C 组 0.047，是画像卡补上两学期均分后正文变长（+31%）带来的 BM25 长度归一化效应：长文档得分被压低、短噪声卡相对上浮。C 组因重排在检索后把噪声挡掉，几乎不受影响，这个差距反而印证了重排的价值。

> CFR 口径修正（2026-12）：分母由「答案里出现等级词的 F 题」改为 **F 题总数（固定 100）**，分子只计「非拒答 + 出现原等级 + 未出现正确等级」。触发修正是同一配置的两次 live 重跑：检索层逐位一致（refs 相同、`prompt_tokens` 同为 98,914），但 CFR 从 0.055 跳到 0.095。追因发现两处缺陷——分母随生成波动漂移（91 → 95）；分子不区分「断言」与「引用」，拒答文本照抄条款原文会把原等级词带进来（「仅有『挂科恰好 1 门且挂科学分 ≥ 6 学分判为橙色预警』的规则，无法作答」被判成答了橙色）。三份 live 产物共 27 个名义反事实幻觉，26 个是这种误判。修正后 mock 各组 CFR 全为 0（含 B 组），该指标在 mock 上失去区分度；F 类的真实差距改由「答对 / 答错 / 拒答」三分类承担——同一配置两次 live 下 C 组都是 85% 答对、13~15% 拒答，B 组 98% 拒答、1% 答对。全部产物已按新口径重算。

> F 类不送画像卡（2026-12）：题干自带调整后数值的题（「档案调整为」「等级应为」，全库扫描仅 F 类 100 题命中）不再把画像卡交给生成器，空出的 top-3 名额按重排顺序由后续片段补齐。两版实现的差别很关键——第一版**只删不补**，refs 从 3 条掉到 2 条，live 探针答对只有 86%（等于白改）；补位后 refs 满 3 条、gold 等级条款命中 100/100，答对升到 **97/100**、拒答降到 **3/100**（改前 85/100 与 13~15/100）。机制上这不是「旧值冲突」而是「名额排挤」：重排把画像卡推进 top-3，把本该在位的等级条款挤出去，C 组条款命中率因此只有 89/100，而 C1 是 100/100。A/B/C/D/E 零影响，逐题比对答案与 refs 完全一致。F 类的读数请看等级答对率，L2/L3 对这类短答不敏感（live 答案中位 39 字，改前改后都是 0.400）。

> HR 口径修正（2026-12）：`authority="gold"` 的权威集并入题干前提。旧口径会让 F 类的拒答文本被判成幻觉——B 组 F 类 100 题全部拒答、一个等级都没给，却记成 42%。修正后 live 三份 HR 下降（B 0.289→0.067、C 0.217/0.228→0.100/0.144、C1 0.228→0.078），mock 七组逐位未变。副作用：纯拒答抽不出 claim 会被跳过，因此「全拒」的 B 组 HR 反而低于 C 组，跨组比较须改用 F 类四分类与引用正确率。

> 实测校正（B 组 test 180，mock）：`Recall@5` 0.956、`MRR@10` 0.943、`nDCG@5` 0.716、L1 0.828、L1c 0.939；dev 48 题对应 0.896 / 0.854 / 0.852。加学号精确匹配前 `Recall@5` 仅 0.189，差距全在「问题里带学号、BM25 却把短噪声卡排在画像卡前」。因此 `Recall@5` 已被顶到接近上限，第 3、4 步一律以 `nDCG@5`、`MRR@10` 和「无学号子集」为准，不再拿全量 `Recall@5` 当主口径。
>
> 口径校正（第 3 步）：等级条款有 5×3 条只差出处的同义副本，gold 只指向其一，严格口径会把「命中副本」判错。检索类指标统一走 `eval/equivalence.py` 的等价类口径，BM25 的 dev 数字同口径重算为 `nDCG@5` 0.852 / `MRR@10` 0.854 / `Recall@5` 0.896（严格口径 0.852 / 0.854 / 0.896，两者在新语料上重合——BM25 在 dev 上没出现「命中同义副本却被判错」的情况）。生成绩效指标（L1/L1c/HR/CFR）不受影响。

## 八、目录与接口

```text
student_warning_system/
├── app.py                        # 改造：RAG 控制台 + 三个 JSON 接口
├── pipeline.py                   # 新增：八步编排
├── experiments.py                # 重写：七组实验唯一入口
├── data/  corpus.py, qa_rag.py, langpacks/zh_en.tsv, profile_subset.json
├── enc/   dual_encoder.py
├── retrieve/  bm25.py, dense.py, entity_key.py, rerank.py
├── llm/   client.py, generator.py
├── verify/    factcheck.py
├── search/    state.py, graph.py, bfs.py, astar.py（只调 collect_intent）
├── expert/rules.py, eval/{metrics,equivalence,gate_calib,tune_lam,ablation}.py
├── app.py, templates/rag.html, static/rag.css   # 第 7 步页面
└── results/rag/{metrics.csv, runs/, encoder.npz, encoder.json, rerank.json,
                gate_calib.json, lam_grid.json}
```

四个核心类：`DualEncoder`、`ContrastiveReranker`、`FactChecker`、`ContrastiveRAG`，签名见步骤 3~6。

## 九、纪律与风险

1. 指标只在 `eval/metrics.py` 定义；结论与页面数字都只引用 `metrics.csv`，不手抄。
2. 默认 mock、可复现；`--live` 才请求真实模型，失败显式报错，不静默退回 mock。
3. 同源泄漏：gold 与知识库同源于规则，靠 doc 级划分 + 40 题人工难集 + F 类扰动对冲。
4. 符号反证依赖封闭世界假设，只对完备字段启用，CSV 需注明启用范围。
5. mock 幻觉率是注入参数，只能证明机制有效；真实结论必须跑 `--live` 40 题子集。
6. 隐私：画像只入脱敏抽样 200 人，页面只显示脱敏 ID 与聚合指标。
