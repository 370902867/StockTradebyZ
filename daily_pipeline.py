#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""每日选股 + LLM 分析 + 推送的编排脚本。

由 launchd 在工作日 16:30 触发，执行链路：

    1. fetch_kline.py  增量抓取最新日线到 ./data
    2. select_stock.py 按 configs.json 中的战法批量选股（--json-out 输出）
    3. 多战法命中去重，按命中战法数排序后取前 N 只
    4. daily_stock_analysis/main.py --stocks <codes> 做 LLM 分析并推送通知

两个项目依赖不同的 conda 环境，因此每一步都用各自的解释器通过子进程执行。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

STOCK_ROOT = Path(__file__).resolve().parent

DEFAULT_DSA_ROOT = Path(
    os.getenv("DSA_ROOT", "/Users/hanter/opt/trae/daily_stock_analysis")
)
STOCK_PYTHON = os.getenv("STOCK_PYTHON", "/Users/hanter/miniforge3/envs/stock/bin/python")
DSA_PYTHON = os.getenv("DSA_PYTHON", "/Users/hanter/miniforge3/envs/dsa/bin/python")

LOG_FILE = STOCK_ROOT / "daily_pipeline.log"
logger = logging.getLogger("daily_pipeline")


def _setup_logging() -> None:
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    file_handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


def _run(cmd: Sequence[str], cwd: Path) -> int:
    """流式执行子进程，把输出逐行写入日志，返回退出码。"""
    logger.info("执行: %s (cwd=%s)", " ".join(shlex.quote(c) for c in cmd), cwd)
    process = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        logger.info("  | %s", line.rstrip())
    return process.wait()


def _is_trading_day(dsa_root: Path) -> Optional[bool]:
    """借用 daily_stock_analysis 的交易日历判断今天 A 股是否开市。

    返回 None 表示探测失败（调用方按交易日放行，避免漏跑）。
    """
    probe = (
        "from datetime import date\n"
        "from src.core.trading_calendar import is_market_open\n"
        "print('1' if is_market_open('cn', date.today()) else '0')\n"
    )
    try:
        result = subprocess.run(
            [DSA_PYTHON, "-c", probe],
            cwd=str(dsa_root),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception as exc:  # noqa: BLE001 - 探测失败不应阻断主流程
        logger.warning("交易日探测失败(%s)，按交易日继续", exc)
        return None

    output = (result.stdout or "").strip().splitlines()
    if result.returncode != 0 or not output:
        logger.warning(
            "交易日探测失败(returncode=%s, stderr=%s)，按交易日继续",
            result.returncode,
            (result.stderr or "").strip()[:200],
        )
        return None
    return output[-1].strip() == "1"


def _rank_picks(results: Dict[str, List[str]]) -> List[str]:
    """多战法命中合并：按命中战法数降序，同分按代码升序，保证结果稳定。"""
    hit_count: Dict[str, int] = {}
    for codes in results.values():
        for code in codes:
            hit_count[code] = hit_count.get(code, 0) + 1
    return sorted(hit_count, key=lambda c: (-hit_count[c], c))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="抓取行情 -> 选股 -> LLM 分析推送 的每日编排脚本"
    )
    parser.add_argument("--limit", type=int, default=25, help="送去 LLM 分析的标的数量上限")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过行情抓取，直接用现有 CSV 选股")
    parser.add_argument("--dry-run", action="store_true", help="只跑到选股为止，不调用 LLM 分析")
    parser.add_argument("--force", action="store_true", help="非交易日也强制执行")
    parser.add_argument("--date", help="选股基准日 YYYY-MM-DD；缺省=数据最新日期")
    parser.add_argument("--datasource", default="tx", help="fetch_kline 数据源（默认 tx，速度快）")
    parser.add_argument("--workers", type=int, default=15, help="fetch_kline 并发线程数")
    parser.add_argument("--dsa-root", default=str(DEFAULT_DSA_ROOT), help="daily_stock_analysis 仓库路径")
    parser.add_argument(
        "--dsa-args",
        default="",
        help="透传给 daily_stock_analysis/main.py 的附加参数，如 '--no-market-review'",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    _setup_logging()
    args = _build_parser().parse_args(argv)

    dsa_root = Path(args.dsa_root).expanduser().resolve()
    if not (dsa_root / "main.py").exists():
        logger.error("未找到 %s/main.py，请用 --dsa-root 指定正确路径", dsa_root)
        return 2

    started = datetime.now()
    logger.info("=" * 70)
    logger.info("每日流水线启动 %s", started.strftime("%Y-%m-%d %H:%M:%S"))

    # ---------- 1. 交易日检查 ----------
    if not args.force:
        trading_day = _is_trading_day(dsa_root)
        if trading_day is False:
            logger.info("今天不是 A 股交易日，跳过本次执行（--force 可强制执行）")
            return 0

    # ---------- 2. 抓取行情 ----------
    if args.skip_fetch:
        logger.info("跳过行情抓取（--skip-fetch）")
    else:
        fetch_cmd = [
            STOCK_PYTHON,
            str(STOCK_ROOT / "fetch_kline.py"),
            "--datasource",
            args.datasource,
            "--workers",
            str(args.workers),
        ]
        if _run(fetch_cmd, STOCK_ROOT) != 0:
            logger.error("行情抓取失败，终止流水线")
            return 1

    # ---------- 3. 选股 ----------
    trade_date = args.date or datetime.now().strftime("%Y%m%d")
    picks_path = STOCK_ROOT / "runs" / "daily" / f"picks_{trade_date}.json"
    select_cmd = [
        STOCK_PYTHON,
        str(STOCK_ROOT / "select_stock.py"),
        "--json-out",
        str(picks_path),
    ]
    if args.date:
        select_cmd += ["--date", args.date]
    if _run(select_cmd, STOCK_ROOT) != 0:
        logger.error("选股失败，终止流水线")
        return 1

    if not picks_path.exists():
        logger.error("选股结果文件 %s 未生成", picks_path)
        return 1
    payload = json.loads(picks_path.read_text(encoding="utf-8"))
    results: Dict[str, List[str]] = payload.get("results", {})

    for alias, codes in results.items():
        logger.info("战法 [%s] 命中 %d 只: %s", alias, len(codes), ", ".join(codes) or "无")

    ranked = _rank_picks(results)
    selected = ranked[: args.limit]
    logger.info(
        "去重后共 %d 只，本次取前 %d 只: %s",
        len(ranked),
        len(selected),
        ", ".join(selected) or "无",
    )

    if not selected:
        logger.info("无符合条件的标的，跳过 LLM 分析")
        return 0

    if args.dry_run:
        logger.info("--dry-run 已启用，跳过 LLM 分析")
        return 0

    # ---------- 4. LLM 分析 + 推送 ----------
    dsa_cmd = [
        DSA_PYTHON,
        str(dsa_root / "main.py"),
        "--stocks",
        ",".join(selected),
    ]
    dsa_cmd += shlex.split(args.dsa_args)

    if _run(dsa_cmd, dsa_root) != 0:
        logger.error("LLM 分析/推送失败")
        return 1

    elapsed = (datetime.now() - started).total_seconds()
    logger.info("每日流水线完成，耗时 %.1f 秒", elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
