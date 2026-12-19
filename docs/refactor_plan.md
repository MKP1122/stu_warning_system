# 改造新方案（2026-12-18）

> 本文件取代此前的 `docs/dataset_ingest_plan.md`。旧方案的 P0~P3 已全部落地并通过实测，不再作为待办；下面只记「现在还有什么问题、按什么顺序改、怎么验收」。

---

## 一、已经完成、不再回改的部分

| 层 | 内容 | 落点 | 自检方式 |
|---|---|---|---|
| 数据接入 | 通用导入（映射文件 + 校验 + 落盘 + 索引）、`/import` 四步页、批次快照 | `ingest/`、`web/imports.py`、`web/batches.py` | 上传小样 CSV → 试跑 → 入库 |
| 规则外置 | 阈值与条款在 `rules/default.rules.json`，`classify_profile` 与 `build_kb` 同一份口径 | `rules/engine.py` | `python -m rules.engine --check` |
| 语料/题库 | 按数据集重建（`--dataset`），页面 `?ds=` 跟随与回落 | `data/corpus.py`、`data/qa_rag.py`、`web/store.py` | `python -m data.corpus --check`、`python -m data.qa_rag --check` |
| 主线 B 实证层 | 四代范式 × 三轴框架、S/N 谱系基线、并表口径 v1、框架图 | `taxonomy/`、`review/` | `python -m taxonomy.check`、`python -m review matrix`、`python -m review figure` |

现状体检：`import app` 正常（21 条路由）；无 TODO/FIXME；工作区干净（1.4 已处置唯一的未跟踪 `.miora` 文件）。

---

## 二、Phase 1 · 口径红线（已完成 2026-12-19，1.1~1.4 全部落地）

### 1.1 `review/matrix.py` 四处修正（已完成 2026-12-19）

| # | 问题 | 做法 | 验收 |
|---|---|---|---|
| a | 终端表格用 `%-4s` 打组名，`C2_live` 溢出，后续列右推 | 组名列宽改 `%-8s` | `python -m review matrix` 输出里 mock 行与 `_live` 行逐列对齐 |
| b | A 组 coverage 0.167、L1 0.000，notes 没提示，读者会误判「llm 范式全面失败」 | coverage < 0.5 时自动追加「大量拒答，L1 不可与满覆盖组直接比」 | A 行 notes 出现该提示；B 行不出现 |
| c | docstring 写「三条约定」，实际列了 4 条（live 行是后补的） | 标题改「四条约定」，条目顺序与正文一致 | 文档与实现一一对应 |
| d | `unmeasured` 里列名写错时 `if col in row` 静默跳过，声明失效 | 声明的列必须在 `COLUMNS` 内，否则 `raise ValueError` | 故意写错列名 → 立即报错，不静默 |

复核结论：四项全部落地。实现上比原方案更通用——阈值提为常量 `LOW_COVERAGE = 0.5` 并写入 `CONVENTIONS`；新增 `REASON_NOTES`（原因码 → 说明）替代按组名硬写；S 组声明里撤掉了不在并表列中的 `hallucination_rate_refs`，声明与列严格对齐。故障注入实测：传错列名抛 `ValueError` 并列出可用列，传合法列正常写 n/a。

### 1.2 `data/corpus.py --check` 的红灯（已完成 2026-12-19）

- 原来：磁盘 `data/corpus.json` 里有 17 条片段（`rule_lvl_blue_*` / `rule_lvl_normal_*` 及其案例卡）写「低于 3.0」，代码按 `%g` 输出「低于 3」，同 seed 重建摘要不一致。
- **采用方案 B（回退格式）**：`data/corpus.py` 新增 `_gpa(v) -> "%.1f"`，`LEVEL_COND` 与 `_reason` 的绩点阈值统一按一位小数输出；缺勤率仍保留 `%g`（20 而不是 20.0）。不改 `data/corpus.json`、不动 `results/rag/` 历史基线。
- 验收：`python -m data.corpus --check` 退出码 0（`[OK] 语料校验全部通过`），`data.qa_rag --check`、`taxonomy.check` 同时通过。
- 连带更新：S 组 16 道 C/F 类题的「低于 3」与 gold 对齐，重跑 `review lineage --groups S` 后 S 的 L1 / L1c 由 0.772 升到 0.861、L1_cov 由 0.897 升到 1.000，`results/review/` 并表同步。

### 1.3 `/qa` 页去留（已完成 2026-12-19）

- 结论：**删干净**（已在 `e0215be` 落地）；原 `/qa` 路由、`templates/qa.html`、`/api/qa*`、`pages.css` 里的题库专属样式与窄屏规则均已移除。
- 导航与路由只剩六页：`/` 概览、`/desk` 工作台、`/import` 导入、`/ask` 问答、`/corpus` 语料、`/runs` 评测；辅助路由 `/desk/export.csv`、`/figures/<name>`，导入表单 `/import/upload|preview|commit`，JSON 接口 9 个。
- 复核：上述六页实测均 200，`/qa`、`/api/qa` 均 404；readme 第三节页面表、辅助路由与接口清单与实际 `url_map` 逐项一致，无「隐形页」。

### 1.4 未跟踪文件（已完成 2026-12-19）

- 原文件：`低资源语言对比式检索增强生成框架设计.miora`，1 030 字节的二进制白板视图，内容是 UUID + `Page 1` + 若干 `results/figures/live/*.png` 的路径引用，不含设计正文，引用的图均已在库内。
- 处置：**删除文件 + `.gitignore` 加 `*.miora`**（选方案 1「不留档」）。理由：纯引用缓存，提交后只是 clone 也打不开的二进制块，对阅卷方零价值；同类文件再次生成时自动忽略。
- 验收：`git status` 中不再出现该文件；临时建 `test_ignore.miora` 不进入 `git status`（规则生效）。

---

## 三、Phase 2 · 回归防线（现在零测试，这是最结构性的缺口）

### 2.1 最小 pytest 集（已完成 2026-12-19，含评审补充的第 6 条写入用例）

| 测试 | 断言 | 结果 |
|---|---|---|
| `tests/test_taxonomy.py` | `validate(load())` 返回 0 错误；向某范式的 `experiment_groups` 注入未知组 `X_unknown` 后恰返回 1 条错误 | 2 条通过 |
| `tests/test_matrix.py` | `build_matrix()` 行数 = 七组 + 存在 `<组>_live.json` 的组 + S/N，且组名集合一致；S 行 `L1c`/`hallucination_rate`/`cfr` 为 `n/a`；全部 `source=live` 行的 `L1`/`L1_cov` 为 `n/a` | 2 条通过 |
| `tests/test_imports.py` | ① Flask test client 走 `POST /import/upload` → 取其 token 再 `POST /import/preview`（CSV 3 行 + 显式映射），两步 200、预览页「3 行有效记录」且三个学号出现在试跑表；不产生数据集目录、索引条目与判级存档。② `ingest.writer.write_dataset` 单元测试：把 `DATASETS_DIR` / `INDEX_PATH` 指到 `tmp_path`，写两份数据集后索引各一条、先写的是默认集不被顶掉；同名重导索引仍只有一条（替换后落在末尾）；同批次重复学号后者覆盖前者、空学号跳过 | 2 条通过 |
| `tests/test_selfcheck.py` | 假步骤里混入退出码 1 → `selfcheck.run` 返回 1 且输出含 `FAIL` / `exit=1` / 失败项名与子进程输出；全 0 步骤返回 0；`rules.engine.check` 能拦住缺处置建议和规则 id 重复的坏规则集 | 3 条通过 |

- 新增 `tests/conftest.py`：把仓库根放进 `sys.path`，直接跑 `pytest` 也能 import 项目模块。
- 导入用例用 `monkeypatch` 把 `web.imports.UPLOAD_DIR` 指到 pytest 的 `tmp_path`，不在 `data/uploads/` 留文件；数据集 id 每次随机，避免撞已有数据。`MAPPING` 的 `col_<字段>` 前缀与 `web/imports.py` 的表单字段名一致，已在常量和用例头注明。
- 入库写入路径由 `test_write_dataset_index` 接管同一套 `tmp_path` 重定向，不再只靠人工验证；真实 `data/datasets/` 全程不碰。
- `.gitignore` 补 `.pytest_cache/`，不再依赖系统清理。
- 验收：`python -m pytest -q` → `9 passed`（约 2 秒），不改任何数据文件与 `results/`。

### 2.2 统一自检入口（已完成 2026-12-19）

- 新增 `selfcheck.py`（`python -m selfcheck [-v]`）：在独立子进程里依次跑 `rules.engine --check`、`data.corpus --check`、`data.qa_rag --check`、`taxonomy.check`，每项一行 `[i/4] OK/FAIL 模块 耗时 摘要`，失败项附完整输出；`-v` 打印全部输出。`PYTHONIOENCODING=utf-8` / `PYTHONUTF8=1`，Windows 管道不乱码；单步超时 300 秒记 124。退出码取最差：0 全绿、1 有失败、2 参数错误。
- 同时补上 `rules/engine.py` 的 `--check` 入口：原来 `python -m rules.engine --check` 只是把模块当脚本执行，什么都不校验就退出 0。现新增 `check(rs)`（规则 id 不重复、每个等级都有处置建议且无多余等级、阈值参数都是数值）与 `main()`，输出 `规则集校验通过：default（6 条规则 / 5 个等级 / 6 个阈值）`。
- 验收：`python -m selfcheck` 退出 0，输出 4/4 全部通过（总耗时约 1.3 秒）；故障注入（子进程 `exit 1`）被 `tests/test_selfcheck.py` 断言为返回 1 并打印失败项；`-h` 退出 0、未知参数退出 2。

---

## 四、Phase 3 · 交付与体积优化（已完成 2026-12-19）

1. **readme 速查表（已完成）**：`readme.md` 第三节命令段后新增「命令速查表」，5 列（层次 / 用途 / 命令 / 产物或落点 / 自检方式）× 15 行，覆盖「数据与接入」「实验与主线 B」「页面与演示」三层；目录树补 `selfcheck.py`、`tests/`、`tools/demo_p3.py`。命令逐条按各模块 argparse / 源码核对，只读校验与写产物命令分开标注。
2. **`results/review/runs/*.json` 只存 `doc_id`（已完成，早于本节计划）**：评审第 5 条落地后 S/N 落盘已压成 doc_id 列表并写 `config.rows_refs="doc_id"`，`N.json` 1.49 MB → 366 KB、`S.json` 633 KB → 199 KB（共 556 KB）；并表与指标在内存完整行上算，逐位回归一致。
3. **依赖 pin 版本（已完成）**：`requirements.txt` → `flask>=2.0,<4`、`numpy>=2.1,<3`（对齐当前 flask 3.1.2 / numpy 2.3.5），附一行注释：`openpyxl` 仅读 `.xlsx` 时需要，不随本文件安装。
4. **演示脚本（已完成）**：新增 `tools/demo_p3.py`（`python -m tools.demo_p3 [--dataset demo_p3] [--keep]`）与 `tests/test_demo_p3.py`（3 条：默认清理全链路、重名冲突退出 2、非法 id 退出 2）。流程五步：系统临时目录造 6 行五档小样 CSV → `ingest --auto` 入库 → `data.corpus --dataset` → `data.qa_rag --dataset` → `app.test_client()` 校验 `/corpus?ds=`、`/desk?ds=` 及 `/api/desk`、`/api/stats` 跟随（`/ask` 只保证 200，该页不消费 `?ds=`，问答题库钉在全局基线）。默认（含失败）在 `finally` 删除 `data/datasets/<id>/` 并按运行前字节还原 `index.json`；`--keep` 仅在成功时保留并打印页面地址与手动清理提示；与已有目录/索引重名直接退出 2，不覆盖真实数据集。验收：默认跑退出 0（6 人 / 277 片段 / 166 题），运行前后索引 sha256 与 `git status` 一致。

---

## 五、明确不做

- 评测链路不因新数据集重跑：`results/rag/` 只对默认基线有意义，`/runs` 已加提示、非默认集隐藏跨链入口。
- 升降级对比：已按需求取消，只留批次快照。
- `web/store.py` 的语料分布统计暂不做增量缓存：520 条规模下页面级刷新无感。

---

## 六、验收总闸

全部完成后应同时满足：

1. `python -m selfcheck` 退出码 0（四条自检全绿）。
2. `pytest` 全绿。
3. `/`、`/desk`、`/import`、`/corpus`、`/ask`、`/runs` 六个页面 200，无 500。
4. `git status` 干净，无未跟踪的临时产物。
5. `results/rag/metrics.csv` 与七组基线数字未被本次改造改动。
