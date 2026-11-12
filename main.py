# -*- coding: utf-8 -*-
"""
==========================================================================
知识图谱多跳问答搜索 · 一键自检入口
==========================================================================
默认行为（python main.py）
  以子进程依次串联 R2~R7 五个分阶段自检脚本，真实执行各自的断言；
  控制台只打摘要与每阶段结论行，任一阶段失败即以非零码退出。

可选参数
  --quick       GA 8 代、随机 400 组，快速回归（默认 20 代 / 2000 组）
  --live        把 --live 透传给 run_r6.py，启用真实 LLM（需 LLM_API_KEY）

设计约束
  • 不改任何推理 / 搜索 / 评价模块，自检脚本原样调用（子进程，隔离干净）；
  • 默认离线 mock、不触网、0 token，结果可复现；
  • 本入口只做自检编排与控制台摘要，不生成实验报告文件（报告由他人编写）。

Web 演示：python app.py → http://127.0.0.1:5000/kg
"""

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))

# (阶段名, 脚本, 附加参数)；按依赖顺序排：R7 生成 SVG 后 /kg 页面才能展示
STAGES = [
    ("R2/R3 状态空间 + BFS/A*/MCTS + GA", "run_r2_r3.py", ()),
    ("R4 LLM 三项职责 + 抗幻觉", "run_r4.py", ()),
    ("R5 路径价值分类器 + 专家规则", "run_r5.py", ()),
    ("R6 四指标对比 + 三段式分析", "run_r6.py", ()),
    ("R7 搜索树 SVG + 失败案例", "run_r7.py", ()),
]


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _short(text, limit=88):
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _tail(output, fallback=""):
    """从子脚本输出里挑最有信息量的一行（优先 [OK] 断言行）写进摘要。"""
    lines = [l.strip() for l in output.splitlines() if l.strip()]
    ok = [l for l in lines if "[OK]" in l]
    chosen = ok[-1] if ok else (lines[-1] if lines else fallback)
    return _short(chosen.replace("[OK] ", ""))


def _run_stage(stage, quick=False, live=False):
    """跑一个自检脚本（子进程 + 同解释器 + UTF-8 输出），返回检查结果 dict。"""
    name, script, extra = stage
    args = [sys.executable, os.path.join(ROOT, script), *extra]
    if quick and script in ("run_r2_r3.py", "run_r6.py"):
        args.append("--quick")
    if live and script == "run_r6.py":
        args.append("--live")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")

    t0 = time.time()
    proc = subprocess.run(args, cwd=ROOT, env=env, capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    seconds = time.time() - t0
    output = proc.stdout or ""
    err = proc.stderr or ""
    ok = (proc.returncode == 0)
    return {
        "name": script + (" --quick" if "--quick" in args else "")
                        + (" --live" if "--live" in args else ""),
        "stage": name, "ok": ok, "seconds": seconds,
        "tail": _tail(output, "无输出") if ok else _short(err.splitlines()[-1]
                                                      if err.splitlines() else "退出码 %d" % proc.returncode),
        "output": output,
    }


def run_checks(quick=False, live=False):
    """串联五个自检脚本，控制台只打摘要；完整输出留在内存里备查。"""
    print("=" * 74)
    print("知识图谱多跳问答搜索 · 一键自检（R2–R7）")
    print("状态空间 / BFS·A*·MCTS / GA-h / LLM 三职责 / ML+规则 / 对比分析")
    print("默认离线 mock，0 token")
    print("=" * 74)
    checks = []
    for i, stage in enumerate(STAGES, 1):
        r = _run_stage(stage, quick=quick, live=live)
        checks.append(r)
        flag = "OK  " if r["ok"] else "FAIL"
        print("  [%d/%d] %-38s %s  %5.2fs"
              % (i, len(STAGES), _short(r["stage"], 38), flag, r["seconds"]))
        print("        %s" % r["tail"])
        if not r["ok"]:
            tail = "\n".join((r["output"] or "").splitlines()[-12:])
            print("        ---- 失败输出末尾 ----")
            for line in tail.splitlines():
                print("        " + line)
    return checks


def main():
    argv = sys.argv[1:]
    quick = "--quick" in argv
    live = "--live" in argv

    checks = run_checks(quick=quick, live=live)

    failed = [c for c in checks if not c["ok"]]
    print("\n" + "=" * 74)
    if failed:
        print("[FAIL] %d/%d 个自检脚本未通过：%s"
              % (len(failed), len(checks), "、".join(c["name"] for c in failed)))
        return 1
    print("[OK] %d/%d 个分阶段自检全部通过。" % (len(checks), len(checks)))
    print("      Web 演示：python app.py → http://127.0.0.1:5000/kg")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())
