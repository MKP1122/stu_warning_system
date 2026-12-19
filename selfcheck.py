# -*- coding: utf-8 -*-
"""统一自检入口：一条命令跑完四项只读校验，给出全绿 / 红灯清单。

用法：
    python -m selfcheck        # 汇总：每项一行，失败项附完整输出
    python -m selfcheck -v     # 每项的完整输出都打印

步骤（全部只读，不写任何文件）：
    rules.engine --check     规则集 JSON 结构、表达式与等级/处置建议完整性
    data.corpus --check      语料数量 / 噪声 / 别名 / 划分 / 可复现
    data.qa_rag --check      六类题量 / F 扰动 / 划分 / 可复现
    taxonomy.check           分类框架与仓库现状（模块、语料、实验组、谱系组）一致

每项都在独立子进程里跑，某项 import 崩溃不影响其余项；退出码取最差值：
0 全部通过，1 至少一项失败，2 参数错误。
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STEP_TIMEOUT = 300

#: (显示名, 命令参数)；显示名就是 `-m` 后面的模块名
STEPS = [
    ("rules.engine", [sys.executable, "-m", "rules.engine", "--check"]),
    ("data.corpus", [sys.executable, "-m", "data.corpus", "--check"]),
    ("data.qa_rag", [sys.executable, "-m", "data.qa_rag", "--check"]),
    ("taxonomy.check", [sys.executable, "-m", "taxonomy.check"]),
]


def _env():
    env = dict(os.environ)
    # 子进程输出统一走 UTF-8：Windows 默认 GBK，管道里遇到生僻字会炸
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _run_one(argv):
    """跑一步，返回 (退出码, 合并输出, 耗时毫秒)；超时记 124。"""
    t0 = time.time()
    try:
        proc = subprocess.run(argv, cwd=ROOT, env=_env(),
                              capture_output=True, text=True,
                              encoding="utf-8", errors="replace",
                              timeout=STEP_TIMEOUT)
        code = proc.returncode
        text = (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        code, text = 124, "超时（超过 %d 秒）" % STEP_TIMEOUT
    return code, text, int((time.time() - t0) * 1000)


def run(steps=None, verbose=False, out=None):
    """依次执行并打印清单，返回最差退出码（0 全绿 / 1 有失败 / 2 空步骤）。"""
    stream = out or sys.stdout
    steps = list(STEPS if steps is None else steps)
    if not steps:
        stream.write("自检结果：没有可执行的步骤\n")
        return 2
    width = max(len(name) for name, _ in steps)
    passed = 0
    failed = []
    for idx, (name, argv) in enumerate(steps, 1):
        code, text, ms = _run_one(argv)
        lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
        ok = code == 0
        if ok:
            passed += 1
        else:
            failed.append(name)
        tail = lines[-1].strip() if (ok and lines) else ("exit=%d" % code)
        stream.write("[%d/%d] %-4s %-*s  %.2fs  %s\n"
                     % (idx, len(steps), "OK" if ok else "FAIL",
                        width, name, ms / 1000.0, tail))
        if lines and (verbose or not ok):
            for ln in lines:
                stream.write("      | %s\n" % ln)
    if not failed:
        stream.write("自检结果：%d/%d 全部通过\n" % (passed, len(steps)))
        return 0
    stream.write("自检结果：%d/%d 通过，失败 %d 项：%s\n"
                 % (passed, len(steps), len(failed), ", ".join(failed)))
    return 1


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print("用法：python -m selfcheck [-v]")
        print("  依次跑：%s" % "、".join(name for name, _ in STEPS))
        print("  -v  同时打印每一步的完整输出（默认只在失败时打印）")
        return 0
    if args and args[0] not in ("-v", "--verbose"):
        print("未知参数：%s（用法：python -m selfcheck [-v]）" % args[0])
        return 2
    return run(verbose=bool(args))


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
