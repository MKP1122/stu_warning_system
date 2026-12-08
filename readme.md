# 低资源条件下的对比式语义约束 RAG（学业预警域）

## 一、项目定位

任务从「判预警等级」换成「答预警问题」，判等级仍由规则引擎做、只用来生成标准答案。
域数据沿用 4424 名真实学生（UCI #697），检索语料 520 片段、问答集 420 题。
方案见 `docs/实现方案_对比式语义约束RAG.md`；**交付物是代码与指标，不产出报告、不出图**。

| 迁移步骤 | 状态 |
| --- | --- |
| 1 清仓与语料层（520 片段 + 420 题） | ✅ 完成 |
| 2 基线与指标（BM25 / MockGenerator / 指标函数） | ✅ 完成 |
| 3 双语对比编码器（dev nDCG@5 0.972 / MRR 0.969） | ✅ 完成 |
| 4 混合召回与重排（test nDCG@5 0.955，B 组 0.702） | ✅ 完成 |
| 5 门与校验（检出 F1 0.817，CFR 0，门按 ROC 工作点重标） | ✅ 完成 |
| 6 实验编排与落盘（九组无空缺，重跑逐位一致） | ✅ 完成 |
| 7 页面（`app.py` + 5 页模板 + `base.css`/`pages.css`，问答走真实 pipeline） | ✅ 完成 |

## 二、环境要求

- Python 3.7+；对比式编码器需 numpy：`pip install -r requirements.txt`
- 只有从 Excel 重新导入学生数据时才需要 pandas + openpyxl

## 三、运行方法

```bash
cd D:\student_warning_system

# —— 语料层与问答集（步骤一）——
python -m data.corpus --check    # 520 片段：干净 380 + 噪声 140
python -m data.qa_rag --check    # 420 题：A~E 320 + 反事实 F 100

# —— 编码器（步骤三）——
python -m enc.dual_encoder --gradcheck     # 解析梯度 vs 中心差分，相对误差 < 2e-3
python -m enc.dual_encoder --epochs 24     # 训练 + dev 验收，写 results/rag/encoder.{npz,json}

# —— 主实验（步骤二 / 四 / 五 / 六）——
python experiments.py --groups all                 # 九组全量，mock，180 题
python experiments.py --groups B --live --n 40     # 真实模型，需环境变量（见第十节）

# —— 页面（步骤七）——
python app.py                    # http://127.0.0.1:8080，mock 生成器
python app.py --live             # 同上但接真实模型；缺配置启动即报错退出
```

页面拆成五个，一个页面一件事：

| 路由 | 页面 | 内容 |
| --- | --- | --- |
| `/` | 概览 | 四个规模数字、八步流水线、语料与题目分布、三条结论、四个入口 |
| `/ask` | 问答 | 提问 + 切实验组 + 回答卡（门证据 / 引用）；mock 下首屏自动跑一条示例，live 不跑（会烧 token） |
| `/corpus` | 语料 | 520 片段按类型/主题/语言/版本/噪声筛，看正文、结构化字段、三元组、别名 |
| `/qa` | 题库 | 420 题按六类挑，看 gold 怎么由规则复算得出；test 题可直接送去评测页回看 |
| `/runs` | 评测 | 九组指标、九组开关对照（MODE_SPEC）、按题号回看某组实跑结果 |

接口 9 个：`POST /api/ask`、`GET /api/metrics`、`GET /api/case/<qid>`、`GET /api/corpus`、
`GET /api/corpus/<doc_id>`、`GET /api/qa`、`GET /api/qa/<qid>`、`GET /api/stats`、`GET /api/health`。
页面只负责排版，检索/门/校验/指标全在既有模块里，这里不复制任何口径。

- `experiments.py` 是唯一实验入口（`--groups A,B,C,C1~C6,all` / `--live` / `--tag`），控制台一张表、`results/rag/metrics.csv` 同源、逐题明细落 `results/rag/runs/<run>.json`。
- 默认离线 mock（幻觉率是注入参数，只能证明机制有效）；`--live` 请求真实模型，配置缺失或调用失败一律显式报错，不退回 mock。CSV 的 `source` 列区分两批数字，不可混读。

## 四、目录结构

```
student_warning_system/
├── app.py                   # 第 7 步页面：5 个页面 + 9 个接口，见下表
├── templates/               # base.html 共用导航，overview / ask / corpus / qa / runs 各一页
├── static/base.css          # 组件层：卡片、表单、标签、表格、门证据条
├── static/pages.css         # 版面层：问答两栏、概览 KPI、语料/题库分栏
├── experiments.py           # 唯一实验入口：九组、--live、CSV/明细落盘
├── pipeline.py              # 八步流水线编排：意图 → 实体链接 → 混合召回 → 定向扩展
│                            #   → 融合重排 → 可信度门 → 生成 → 校验修正
├── bayesian_network.py      # BN 门：由五源证据判幻觉概率
├── uncertainty_reasoning.py # 四源 D-S 证据融合（retrieval_gate）
├── resolution_engine.py     # 归结判级（等级口径唯一来源）
├── data/
│   ├── students_real.json   # 4424 名真实学生（tools/ 脚本从 Excel 生成）
│   ├── students.py          # STUDENTS（4424）+ KG_STUDENTS（35 名接入图谱）
│   ├── warnings.py          # 5 级等级定义（唯一定义）
│   ├── kg.py                # 课程领域图谱三元组
│   ├── corpus.py / .json    # ★ RAG 语料层：380 干净 + 140 噪声
│   ├── qa_rag.py / .json    # ★ RAG 问答集：A~E 320 + F 反事实 100
│   ├── profile_subset.json  # 200 张哈希脱敏画像（五档各 40）
│   └── langpacks/zh_en.tsv  # 术语表：120 行 4 列（中文/英文/缩写/主题）
├── tools/import_students_xlsx.py  # Excel → JSON；--sample 200 --seed 7 出画像子集
├── enc/dual_encoder.py      # 双语双塔（Featurizer + 共享投影 W + 三种负样本）
├── retrieve/
│   ├── bm25.py              # 词面通道
│   ├── dense.py             # 双塔通道（读 results/rag/encoder.npz）
│   ├── entity_key.py        # 学号实体键置顶
│   └── rerank.py            # 12 维成对 logistic 重排（--train 拟合，dev 标定 tau_keep）
├── search/                  # state / graph / bfs / astar（定向扩展用）
├── expert/rules.py          # 意图分类与硬剪枝
├── llm/client.py            # HTTP 文本通道（唯一对外出口）
├── llm/generator.py         # MockGenerator / LLMGenerator（注入对照与陈旧值）
├── verify/factcheck.py      # 符号归结 + 语义余弦的断言级校验与修正
├── eval/
│   ├── metrics.py           # 唯一指标口径（检索 / 答案 / 幻觉 / 检出 / 汇总）
│   ├── equivalence.py       # 同义条款压等价类
│   ├── gate_calib.py        # 门阈值标定（可答 / 屏蔽 gold 双集 + ROC 工作点）
│   ├── tune_lam.py          # λ1 / λ2 网格标定（替代原第 6 步 GA）
│   └── ablation.py          # 与 B 组逐题配对：nDCG 差 + bootstrap CI + McNemar
├── results/rag/             # metrics.csv、runs/*.json、encoder.npz、rerank.json、ablation.json
└── docs/实现方案_对比式语义约束RAG.md
```

## 五、核心模块与实现落点

| 能力 | 实现落点 | 现状 |
| --- | --- | --- |
| 语料与问答集 | `data/corpus.py`、`data/qa_rag.py` | ✅ 步骤一 |
| 双语对比编码器 | `enc/dual_encoder.py`：术语包压同义 token + 中文 1~3gram + 英文词/词内 3~4gram，blake2b 哈希到 8192 桶；问题塔与文档塔共享 8192→128 投影；多正样本 InfoNCE + 硬负样本 + 冲突负样本 | ✅ 步骤三 |
| 混合召回 | `retrieve/rerank.py:collect_candidates`：BM25 top20 ∪ 双塔 top20 ∪ DocGraph 2~3 跳（A* 意图先验） | ✅ 步骤四 |
| 实体键置顶 | `retrieve/entity_key.py`：命中 `P-<10 hex>` 则对应画像卡置顶，其余按 BM25 原序补齐 | ✅ 步骤四 |
| 融合重排 | 12 维特征 + 成对 logistic；权重只在 train 拟合，dev 标定 `tau_keep` / `keep_n` | ✅ 步骤四 |
| 四源 D-S 门 | `uncertainty_reasoning.retrieval_gate`：双塔分档 / 重排分档 / 术语覆盖率 / 证据链连通性 | ✅ 步骤五 |
| BN 门 | `bayesian_network.py`：top1 档位 / 通过档位 / 跨语言 / 跳数 / D-S 判决 | ✅ 步骤五 |
| 校验与修正 | `verify/factcheck.py`：断言切分 → 归结消解 + 语义余弦兜底 → 定向改写 | ✅ 步骤五 |
| 九组消融 | `pipeline.MODE_SPEC` 只切开关，九组走同一路径 | ✅ 步骤六 |

## 六、数据来源与口径

数据来源：`Predict Students' Dropout and Academic Success`（UCI #697，4424 名学生、17 个专业、CC BY 4.0）。原始 Excel 由 `tools/import_students_xlsx.py` 转成 `data/students_real.json`，映射规则与缺字段补齐口径全部写在导出文件的 `meta` 里：

| 项目字段 | 来源 / 补法 |
|----------|-------------|
| `gpa` | 两学期平均分 ÷ 5（0~20 分制 → 4.0 制，10 分及格 ↔ 2.0） |
| `failed_courses` | 二学期未通过门数（最近学期）；两学期合计另存 `failed_courses_total` |
| `failed_credits` | 课程目录学分求和（原表无学分，按专业课程目录补齐） |
| `absence_rate` | 0.6×(1−二学期通过率) + 0.4×未参加考核占比（原表无考勤） |
| `courses` | 按专业课程目录 + 学期均分 + 挂科门数还原 |
| `name` | 源数据不含姓名，按学号确定性生成脱敏化名 |

`dataset_level`（原表按通过率/学期均分/欠费判的等级）与 `outcome` 只做口径对照与规则校验，绝不进入推理。

除压缩后的真实学生表外，语料与题目全部自建：规则 60（15 条等级阈值 + 45 条细则）、培养方案 45（来自 `data/kg.py`）、画像 220、案例 55、噪声 140、术语表 120 行手写；题目 A80/B60/C100 模板生成、D40 人工撰写、E40 术语表轮换、F100 由 test 画像扰动后重算 gold。

## 七、步骤一：语料层与问答集

| 产物 | 规模 | 关键约束（`--check` 逐条断言） |
| --- | --- | --- |
| `data/corpus.json` | 520 条 = 规章 60 + 培养方案 45 + 画像 220 + 案例 55 + 噪声 140 | 各类型 ±10；140 张噪声卡全部带 `conflict_with` 且与目标同 split；doc 级划分 314/80/126，train 与 test 的 doc_id 零交集；120 条术语的三种写法指向同一 doc_id |
| `data/qa_rag.json` | 420 题 = A80 / B60 / C100 / D40 / E40 / F100 | 六类数量逐个命中；F 类只用 test 学生，扰动后等级与 gold 都变；每题 `doc_ids` 同 split；同 seed 重建字节一致 |
| `data/profile_subset.json` | 200 张画像，五档各 40 | 学号 → `P-<sha256(salt|学号)[:10]>`；姓名 / 专业 / 年龄 / 结局不落盘 |

三处口径判断（方案没明说，这里定下来并写进产物 meta）：

1. **320 与 420 不自洽**：取 320 = A~E 带标注基础题（D 类 40 即「人工仅 40」），F 类 100 题由 test 画像自动派生、不需人工标注，因此 `n_base=320 / n_counterfactual=100 / n_total=420` 同时成立。
2. **等级阈值卡 15 张**（5 级 × 校级条例 / 学院细则 / 学生手册），三份分别固定到 train / dev / test，否则每个 split 凑不齐五级阈值。
3. **画像卡不写等级**：等级是规则引擎的结论，只写在 `profile_subset.json` 与案例卡里，C 类才是真的「画像 + 阈值」两跳。

## 八、步骤三：双语对比编码器

不依赖预训练模型的双塔，纯 CPU 24 轮训完（约 30 秒）。`Featurizer` 把「数据结构 / Data Structures / DS」压成同一哈希 token，再叠中文 1~3 字元与英文词/词内 3~4 字元；两塔共享 8192→128 投影，损失为多正样本 InfoNCE + 硬负样本成对排序 + 冲突负样本。

dev 48 题（等价类口径，最优轮 19）：

| 方案 | R@5 | MRR@10 | nDCG@5 |
| --- | --- | --- | --- |
| BM25 基线 | 0.812 | 0.792 | 0.709 |
| 稠密（无实体键） | 0.979 | 0.969 | 0.972 |
| 稠密 + 实体键 | 0.979 | 0.969 | 0.972 |
| ↳ 严格口径对照 | 0.917 | 0.869 | 0.781 |

四条实现判断：

1. **同义条款必须归为同一正类**。5 级 × 3 份出处 = 15 条阈值逐字相同只差出处，gold 只标一条。当互斥负例会迫使模型互推，D 类全错。训练用多正样本 InfoNCE，评测用 `eval/equivalence.py` 压成等价类粒度。
2. **按三项综合分选轮次**，不只看 nDCG。dev 只有 48 题，nDCG 差 0.01 就是一道题。
3. **默认轮数 24**。第 19 轮综合分最高（0.9642），第 20 轮起在 0.957~0.964 之间波动、不再上升；24 轮足够，再加轮次只是在 dev 上抖动。
4. **标题与等级条款文本单独构造**。出处只留一次做弱区分，否则按出处精确查询时出处名会盖过阈值。

## 九、步骤四~六：混合召回、门与校验、编排

**步骤四**（`retrieve/rerank.py --train`，dev 标定）：

| 通道 | R@5 | MRR@10 | nDCG@5 |
| --- | --- | --- | --- |
| BM25 | 0.833 | 0.632 | 0.581 |
| 稠密 | 1.000 | 0.984 | 0.922 |
| 混合（fuse） | 1.000 | 0.899 | 0.925 |
| 混合 + 重排 | 1.000 | 1.000 | 1.000 |

test 180 题（mock，`--groups all`，k=3，seed=7，注入率 0.15）：

| 组 | R@5 | nDCG@5 | 噪声率@5 | L1 | HR | CFR | 检出 F1 | 拒答率 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A 原生生成 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 | 0.091 | 1.000 | 0 |
| B BM25 单语 | 0.950 | 0.702 | 0.052 | 0.828 | 0.167 | 0.000 | 0.817 | 0 |
| C 全框架 | 1.000 | 0.955 | 0.019 | 0.878 | 0.006 | 0.000 | 0.817 | 0.006 |
| C1 去对比重排 | 1.000 | 0.875 | 0.017 | 0.878 | 0.006 | 0.000 | 0.817 | 0.006 |
| C2 去事实校验 | 1.000 | 0.955 | 0.019 | 0.828 | 0.161 | 0.000 | 0.817 | 0.006 |
| C3 去双语编码器 | 1.000 | 0.928 | 0.033 | 0.872 | 0.011 | 0.000 | 0.817 | 0.006 |
| C4 去 D-S 门 | 1.000 | 0.955 | 0.019 | 0.883 | 0.006 | 0.000 | 0.817 | 0 |
| C5 去过期降权 | 1.000 | 0.953 | 0.024 | 0.878 | 0.006 | 0.000 | 0.817 | 0.006 |
| C6 BFS 替 A* | 1.000 | 0.901 | 0.029 | 0.878 | 0.006 | 0.000 | 0.817 | 0.006 |

- 步骤四验收：噪声率 0.019 < 0.10 ✅；nDCG@5 0.955 > B 组 0.702 ✅；R@5 1.000 不低于 B 组 0.950 ✅。
- 步骤五验收：检出 F1 0.817 ≥ 0.75 ✅；CFR 0 < B 组 0.091 ✅；HR 0.006 vs 0.167（C2 去掉校验后回到 0.161）。
- 检出指标两套口径：`detect` 在修正前取值，衡量检测器对模型原始输出的能力（九组检索证据相同时必然相同）；`detect_final` 在修正 / 拒答后对最终文本取值，标签是 `residual`，C 组列联表 TP1/FP0/FN1/TN178、C2 组 TP29/FP12/FN1/TN138，差异只在这里体现。

### C3 消融：编码器贡献在通道级，不在端到端

C3 现在切的是「双塔不加载训练权重」（未训练底座），不是「只关术语包」——只关术语包时训练出的投影还在，E 类照样命中，实测只掉 0.001，那是无效消融。

端到端 C3 掉 0.027（0.955→0.928），分型看是 B 0.909 / D 0.976 / E 0.963 / F 0.890。但端到端差异量不出编码器真正的价值，要看纯稠密通道：

```bash
python -m enc.dual_encoder --diagnose   # → results/rag/encoder_diag.json
```

| 纯稠密通道（test 180，不混合不重排） | ALL | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trained（训练权重） | 0.854 | 1.000 | 0.975 | 0.994 | 0.822 | 0.663 | 0.794 |
| mono（权重不变、关术语桥接） | 0.847 | 1.000 | 0.975 | 0.930 | 0.917 | 0.643 | 0.789 |
| untrained（随机底座） | 0.584 | 1.000 | 0.871 | 0.663 | 0.039 | 0.656 | 0.485 |

三条结论，都要照实说：

1. **编码器的价值在 D 类同义条款**：0.822 vs 0.039（未训练），差 0.78。训练把「同一规定的三份副本」拉到同一区域，这是它唯一的大幅贡献。
2. **跨语言对齐的增益≈0**：E 类 0.663 vs 0.656，几乎不变。E 类能命中靠的是培养方案卡本身中英双语 + 词面 3~4 字元，不是双塔学出来的对齐。叫「双语编码器」名不副实，实际是「同义条款编码器」。
3. **端到端只掉 0.027，因为 BM25 通道冗余**：混合召回里词面通道已经把可达证据捞回来了，双塔坏了也不致命。这是架构的冗余度，不是编码器没用。

顺带一个反直觉结果：关掉术语桥接（mono）后 D 类反而从 0.822 升到 0.917。术语包把「正常 / 正常等级」压成同一 token，让同级条款互相挤压。这是可以试的改进项，但不在本轮范围。

### D-S 门：阈值按 ROC 工作点重标

旧阈值（K>0.6 且 OK<0.40）落在分布之外——实测九组 `refused` 全为 0，不是「保守」，是「永不触发」。重标流程：

```bash
python -m eval.gate_calib    # dev 造可答 / 屏蔽 gold 两集，扫 (K, OK) 网格
```

| 信号 | 可答 p50 | 不可答 p50 | AUC | 判读 |
| --- | --- | --- | --- | --- |
| K（冲突质量） | 0.411 | 0.411 | 0.689 | 有区分度 |
| OK（可信质量） | 0.967 | 0.797 | 0.872 | 有区分度 |
| term_coverage | 0.520 | 0.421 | 0.691 | 有区分度 |
| dense_top1 | 0.696 | 0.491 | 0.863 | 有区分度 |
| type_consistency（候选） | 0.667 | 0.667 | 0.494 | 无信息 |
| purity（候选） | 1.000 | 1.000 | 0.512 | 无信息 |

取「dev 误拒 ≤2%」的工作点：**K>0.30 且 OK<0.75**。dev 误拒 0% / 不可答拒答 42%；迁到 test（只验证不调参）误拒 0.6% / 不可答拒答 50.6%。重标后 C 组拒答 1/180、C4 拒答 0，两个消融终于分开。

代价要写清：唯一被误拒的是 F033（一道反事实题），它的可信质量 0.747 与「证据缺失」同档——门的判据在 F 类上系统性偏低，这是当前证据源的已知边界，不是可以靠再调阈值解决的。

## 十、真实 LLM（可选）

默认全离线、0 token。真实模型只走 `pipeline.Context(live=True)` 的 `LLMGenerator`（拼 prompt、回填 `cited`、空 refs 直接拒答不发请求）；检索、编码、判级、指标全不用 LLM。

```powershell
$env:LLM_API_KEY = "<真实密钥>"
python experiments.py --groups B --live --n 40 --tag probe
```

可覆盖变量：`LLM_ENDPOINT`（base URL 自动补 `/chat/completions`）、`LLM_MODEL`、`LLM_TIMEOUT`、`LLM_ENABLE_THINKING`、`LLM_REASONING_EFFORT`。密钥不写进源码、不打印明文；TLS 一律校验证书，不提供关闭校验的开关。

## 十一、已知缺口

1. **页面只在 mock 上验过**：`python app.py` 的九个接口都用 mock 跑通（五个页面、九组可切换、片段/题目浏览、题号回看都可用），但 `--live` 分支没有真 key 实测过；它复用 `pipeline` 同一条路径，风险只在 token 用量与延迟展示。另外 `/ask` 在 mock 下首屏会自动跑一条示例，进页面就有内容，那是 mock 造的答案而不是真实模型输出（`--live` 下不自动跑，避免自动消耗真实 token）。
2. **门的判据在 F 类上偏低**：反事实题的证据结构是「画像 + 案例 + 条款」，术语覆盖天然低，可信质量与「证据缺失」同档。重标后 test 上只误拒 1 道 F 题，但要让门在 F 类上稳定工作，得换证据源（答案侧冲突），不是调阈值。
3. **候选证据源两个都无效**：`type_consistency`（AUC 0.494）与 `purity`（AUC 0.512）对「有无答案」没有信息，已记录在 `gate_calib.json`，不要再用。
4. **λ1 / λ2 对检索没有影响**：`python -m eval.tune_lam` 在 3×3 网格上跑了 9 次 24 轮训练，8 组 dev 指标完全相同（nDCG 0.9715 / MRR 0.9688 / 无学号 R@5 0.9524），只有 λ2=0.75 两组掉 0.0005。原第 6 步的 GA 已删除：它要搜的 4 个基因里，τ_keep / keep_n 早被 `rerank.calibrate` 穷举，λ1 / λ2 本身不可分，搜不出东西。
5. **live 只跑过 B 组 40 题**：九组尚无全量 live 数字，CSV 里仅 `B_live_probe` 一行 `source=live`。
6. **术语桥接可能有害**：关掉术语包后 D 类稠密 nDCG 从 0.822 升到 0.917，值得单独验一轮（会影响 E 类，需同时看）。
