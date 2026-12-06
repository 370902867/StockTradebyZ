#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
predict.py — 用已训练的 LightGBM 模型对「最新截面」打分，输出选股表

设计要点
--------
1. 不按文件取最后一行。不同股票最后一个交易日可能不同（退市/停牌），
   直接取 tail(1) 会把旧数据当成今天的信号。这里统一取一个 target_date，
   只保留当天特征齐备的股票。

2. 截面 rank 不在本脚本重算。ret_5_r 等特征是「当日全市场分位」，
   必须用 features.py 产出的整张面板，本脚本只消费 panel 结果。

3. 可交易性过滤：bar_ok（真实成交）、is_limit（涨跌停无法成交）、
   gap_days（长期停牌复牌）。

4. 输出附带市值/动量分位，便于判断组合是否过度集中在小盘。

用法
----
    python fetch_kline.py --datasource tx --frequency 4 --end today --out ./data
    python features.py --data-dir ./data --out ./panel
    python predict.py --panel ./panel --model ./runs/ev_base --out ./pred

    python predict.py --date 20261127 --top 20

输出
----
    pred/pred_YYYYMMDD.csv    全量打分表（已过滤不可交易）
    pred/top_YYYYMMDD.csv     Top N 选股清单
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
LOG = logging.getLogger("predict")

# 输出列：主键 + 打分 + 交易参考 + 风格暴露 + 战法注释
OUT_COLS = [
    "date", "code", "close", "score", "rank", "pct",
    "turnover", "real_mktcap", "amount",
    "ret_5", "ret_20", "amp_20", "vr_5", "bias_20",
    "log_mktcap_r", "bias_20_r", "ret_5_r",
    "ev_bbi_kdj", "ev_breakout",
]


def load_model(model_path: Path):
    """model_path 可以是 model.txt，或包含 model.txt + metrics.json 的目录。"""
    import lightgbm as lgb

    if model_path.is_dir():
        model_file = model_path / "model.txt"
        meta_file = model_path / "metrics.json"
    else:
        model_file = model_path
        meta_file = model_path.with_suffix(".json")

    if not model_file.exists():
        raise SystemExit(f"[FATAL] 模型文件不存在: {model_file}")

    booster = lgb.Booster(model_file=str(model_file))
    features = booster.feature_name()

    # 保存后的 booster 常见 best_iteration=-1，此时用全部树
    n_iter = booster.best_iteration if booster.best_iteration > 0 else booster.num_trees()

    if meta_file.exists():
        meta = json.load(meta_file.open(encoding="utf-8"))
        if meta.get("features") != features:
            LOG.warning("metrics.json 的特征列表与模型不一致，以模型内嵌的顺序为准")
        LOG.info(
            "模型指标: valid IC=%.4f  test IC=%.4f",
            meta.get("splits", {}).get("valid", {}).get("rank_ic_mean", float("nan")),
            meta.get("splits", {}).get("test", {}).get("rank_ic_mean", float("nan")),
        )

    LOG.info("模型 %s | %d 特征 | %d 棵树", model_file.name, len(features), n_iter)
    return booster, features, n_iter


def load_panel(panel_dir: Path, target_date, features: list[str]) -> pd.DataFrame:
    """读取目标日截面。

    year=*/part.parquet 只保留有标签的行，因此最近 5 个交易日（fwd_ret_5
    尚未落地）只能在 latest.parquet 中。默认日期须取两者的最大值，否则
    会退回 5 天前，拿旧数据当今天的信号。
    """
    files = sorted(panel_dir.glob("year=*/part.parquet"))
    if not files:
        raise SystemExit(f"[FATAL] {panel_dir} 下没有 year=*/part.parquet，请先运行 features.py")

    latest_file = panel_dir / "latest.parquet"
    latest = pd.read_parquet(latest_file) if latest_file.exists() else pd.DataFrame()
    latest_max = latest["date"].max() if not latest.empty else None
    part_max = pd.read_parquet(files[-1], columns=["date"])["date"].max()

    if target_date is None:
        vals = [d for d in (part_max, latest_max) if d is not None and pd.notna(d)]
        target_date = max(vals)
        LOG.info("未指定 --date，使用面板最新日期 %s", target_date.date())

    cols = list(dict.fromkeys([
        "date", "code", "open", "close", "high", "low",
        "volume", "amount", "turnover",
        "bar_ok", "gap_days", "is_limit",
        "ret_5", "ret_20", "amp_20", "vr_5", "bias_20",
        "real_mktcap", "log_mktcap", "ev_bbi_kdj", "ev_breakout",
        *features,
    ]))

    df = pd.DataFrame()
    part_file = panel_dir / f"year={target_date.year}" / "part.parquet"
    if part_file.exists():
        got = pd.read_parquet(part_file, columns=cols)
        df = got[got["date"] == target_date].copy()

    if df.empty and latest_max is not None and latest_max == target_date:
        use = [c for c in cols if c in latest.columns]
        df = latest.reindex(columns=use).copy()
        LOG.info("%s 尚未进入年度分区（标签未落地），改从 latest.parquet 读取", target_date.date())

    if df.empty:
        raise SystemExit(
            f"[FATAL] {target_date.date()} 在面板中没有数据。"
            f"分区最新 {part_max.date()}，latest.parquet 最新 "
            f"{latest_max.date() if latest_max is not None else '不存在'}"
        )

    LOG.info("目标日 %s：面板内 %d 只股票", target_date.date(), len(df))
    return df


def filter_tradeable(df: pd.DataFrame, keep_limit: bool):
    """剔除不可交易行，返回 (保留后的 DataFrame, 统计字典)。"""
    stats = {"input": len(df)}

    mask = df["bar_ok"].ne(1)
    stats["drop_bar_not_ok"] = int(mask.sum())
    df = df[~mask]

    mask = df["gap_days"] > 10
    stats["drop_long_gap"] = int(mask.sum())
    df = df[~mask]

    if not keep_limit:
        mask = df["is_limit"].eq(1)
        stats["drop_limit"] = int(mask.sum())
        df = df[~mask]

    stats["output"] = len(df)
    return df.copy(), stats


def main() -> None:
    p = argparse.ArgumentParser(description="LightGBM 选股预测")
    p.add_argument("--panel", default="./panel", help="features.py 产出的面板目录")
    p.add_argument("--model", default="./runs/ev_base", help="model.txt 或其所在目录")
    p.add_argument("--out", default="./pred", help="输出目录")
    p.add_argument("--date", default=None, help="特征基准日 YYYYMMDD；缺省=面板最新日")
    p.add_argument("--top", type=int, default=20, help="额外输出 Top N 清单，默认 20")
    p.add_argument("--min-turnover", type=float, default=0.0,
                   help="最小换手率(%%)过滤，默认不过滤")
    p.add_argument("--min-mktcap", type=float, default=0.0,
                   help="最小流通市值(亿元)过滤，默认不过滤")
    p.add_argument("--keep-limit", action="store_true",
                   help="保留涨跌停股票（默认剔除）")
    args = p.parse_args()

    panel_dir, out_dir = Path(args.panel), Path(args.out)
    if not panel_dir.is_dir():
        raise SystemExit(f"[FATAL] 面板目录不存在: {panel_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    target = pd.to_datetime(args.date) if args.date else None
    booster, features, n_iter = load_model(Path(args.model))

    df = load_panel(panel_dir, target, features)
    trade_date = df["date"].max()

    X = df[features].to_numpy("float32")
    df["score"] = booster.predict(X, num_iteration=n_iter).astype("float32")

    df, stats = filter_tradeable(df, args.keep_limit)

    if args.min_turnover > 0:
        n0 = len(df)
        df = df[df["turnover"] >= args.min_turnover]
        stats["drop_low_turnover"] = n0 - len(df)
    if args.min_mktcap > 0:
        n0 = len(df)
        df = df[df["real_mktcap"] >= args.min_mktcap * 1e8]
        stats["drop_small_mktcap"] = n0 - len(df)

    if df.empty:
        raise SystemExit("[FATAL] 过滤后没有可交易股票")

    df["rank"] = df["score"].rank(ascending=False, method="first").astype(int)
    df["pct"] = df["score"].rank(pct=True).astype("float32")
    df = df.sort_values("rank")

    ordered = [c for c in OUT_COLS if c in df.columns]
    ordered += [c for c in df.columns if c not in OUT_COLS]
    out = df.reindex(columns=ordered)

    tag = f"{trade_date:%Y%m%d}"
    full_path = out_dir / f"pred_{tag}.csv"
    top_path = out_dir / f"top_{tag}.csv"
    out.to_csv(full_path, index=False, encoding="utf-8-sig")
    out.head(args.top).to_csv(top_path, index=False, encoding="utf-8-sig")

    LOG.info("过滤统计: %s", stats)
    LOG.info("打分表 %d 行 → %s", len(out), full_path.resolve())
    LOG.info("Top %d → %s", args.top, top_path.resolve())

    show = ["rank", "code", "close", "score", "pct", "turnover",
            "real_mktcap", "ret_5", "bias_20"]
    view = out.head(args.top)[show].copy()
    view["real_mktcap"] = (view["real_mktcap"] / 1e8).round(1)
    for c in ("close", "score", "pct", "turnover", "ret_5", "bias_20"):
        view[c] = view[c].round(4)
    LOG.info("Top %d 预览（real_mktcap 单位: 亿元）:\n%s",
             args.top, view.to_string(index=False))

    # 风格暴露提示
    small_all = float((out["real_mktcap"].rank(pct=True) <= 0.2).mean() * 100)
    small_top = float((out.head(args.top)["real_mktcap"].rank(pct=True) <= 0.2).mean() * 100)
    LOG.info("风格提示: 全样本小盘(市值最低20%%)占 %.1f%%，Top%d 内占 %.1f%%；"
             "Top%d 中位流通市值 %.1f 亿（全样本 %.1f 亿）",
             small_all, args.top, small_top, args.top,
             out.head(args.top)["real_mktcap"].median() / 1e8,
             out["real_mktcap"].median() / 1e8)


if __name__ == "__main__":
    main()
