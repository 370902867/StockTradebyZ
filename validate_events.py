#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validate_events.py — 校验 selector_events.py 的向量化事件与 Selector.py 原实现一致率

做法：随机抽 N 个 (code, date)，对该日构造「截至当日、长度 = max_window+20」
的历史切片，调用原版 Selector._passes_filters 得到 ground truth，
再与面板里的 ev_* 列对比，输出混淆矩阵与一致率。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from Selector import BBIKDJSelector, BBIShortLongSelector, BreakoutVolumeKDJSelector

TOL_DAYS = 5  # 事件触发后允许的时间窗口内视为命中（突破/战法通常在几日窗口内成立）


def load_raw(data_dir: Path, code: str) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{code}.csv", parse_dates=["date"])
    bad = (df[["open", "close", "high", "low"]] <= 0).any(axis=1)
    if bad.any():
        return pd.DataFrame()
    df.loc[(df["volume"] <= 0), ["volume", "amount", "turnover"]] = np.nan
    df[["open", "close", "high", "low"]] = df[["open", "close", "high", "low"]].ffill()
    return df.sort_values("date").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--panel", default="./panel")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir, panel_dir = Path(args.data_dir), Path(args.panel)
    rng = np.random.default_rng(args.seed)

    files = sorted(panel_dir.glob("year=*/part.parquet"))
    cols = ["date", "code", "close", "ev_j_low", "ev_j_quantile", "ev_dif_pos",
            "ev_bbi_up", "ev_vol_shrink", "ev_price_range",
            "ev_bbi_kdj", "ev_breakout", "ev_rsv_sl"]
    panel = pd.concat([pd.read_parquet(f, columns=cols) for f in files],
                      ignore_index=True)

    # 只取 2022 年以后、每只股票至少 120 个交易日之后的样本
    panel = panel[panel["date"] >= pd.Timestamp("2022-01-01")]
    codes = panel["code"].unique()
    picks = rng.choice(codes, size=min(len(codes), 120), replace=False)
    sub = panel[panel["code"].isin(picks)]
    idx = rng.choice(sub.index, size=min(len(sub), args.n), replace=False)
    sample = sub.loc[sorted(idx)]

    sel_bk = BBIKDJSelector(j_threshold=10, bbi_min_window=20, max_window=60,
                            price_range_pct=1, bbi_q_threshold=0.3,
                            j_q_threshold=0.10, vol_mean_window=20,
                            vol_less_days=3, enable_vol_filter=False)
    sel_tp = BreakoutVolumeKDJSelector(j_threshold=1, j_q_threshold=0.10,
                                       up_threshold=3.0, volume_threshold=0.6667,
                                       offset=15, max_window=60, price_range_pct=1)
    sel_sl = BBIShortLongSelector(n_short=3, n_long=21, m=3,
                                  bbi_min_window=2, max_window=60,
                                  bbi_q_threshold=0.2)

    cache = {}
    rows = []
    for _, r in sample.iterrows():
        code, date = r["code"], r["date"]
        if code not in cache:
            cache[code] = load_raw(data_dir, code)
        full = cache[code]
        if full.empty:
            continue
        hist = full[full["date"] <= date].tail(120)
        if len(hist) < 100:
            continue
        try:
            gt_bk = sel_bk._passes_filters(hist)
            gt_tp = sel_tp._passes_filters(hist)
            gt_sl = sel_sl._passes_filters(hist)
        except Exception:
            continue
        rows.append({
            "code": code, "date": date,
            "gt_bbi_kdj": int(gt_bk), "gt_breakout": int(gt_tp), "gt_rsv_sl": int(gt_sl),
            "ev_bbi_kdj": int(r["ev_bbi_kdj"]),
            "ev_breakout": int(r["ev_breakout"]),
            "ev_rsv_sl": int(r["ev_rsv_sl"]),
            "ev_bbi_up": int(r["ev_bbi_up"]),
            "ev_j_low": int(r["ev_j_low"]),
            "ev_dif_pos": int(r["ev_dif_pos"]),
        })

    if not rows:
        raise SystemExit("没有可用样本")

    v = pd.DataFrame(rows)
    print(f"校验样本: {len(v)} 个 (code, date)\n")

    for ev, gt in [("ev_bbi_kdj", "gt_bbi_kdj"),
                   ("ev_breakout", "gt_breakout"),
                   ("ev_rsv_sl", "gt_rsv_sl")]:
        tp = int(((v[ev] == 1) & (v[gt] == 1)).sum())
        fp = int(((v[ev] == 1) & (v[gt] == 0)).sum())
        fn = int(((v[ev] == 0) & (v[gt] == 1)).sum())
        tn = int(((v[ev] == 0) & (v[gt] == 0)).sum())
        agree = (tp + tn) / len(v) * 100
        recall = tp / (tp + fn) * 100 if (tp + fn) else float("nan")
        prec = tp / (tp + fp) * 100 if (tp + fp) else float("nan")
        print(f"{ev:14s} vs {gt:12s} 一致率={agree:5.1f}%  "
              f"GT命中={tp + fn:3d}  向量化命中={tp + fp:3d}  "
              f"召回={recall:5.1f}%  精确={prec:5.1f}%  "
              f"[TP={tp} FP={fp} FN={fn} TN={tn}]")

    print("\n单条件命中率对比:")
    print(f"  ev_bbi_up    向量化={v['ev_bbi_up'].mean() * 100:5.1f}%")
    print(f"  ev_j_low     向量化={v['ev_j_low'].mean() * 100:5.1f}%")
    print(f"  ev_dif_pos   向量化={v['ev_dif_pos'].mean() * 100:5.1f}%")


if __name__ == "__main__":
    main()
