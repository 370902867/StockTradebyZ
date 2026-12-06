#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
features.py — 从 data/*.csv 构建 A 股日频训练面板（只读源数据）

设计约束
--------
* 对 data/ 目录 **只读**。脚本启动时记录所有 CSV 的 mtime，结束时校验一致，
  若发现任何源文件被改动会直接报错退出。
* 输出目录不允许与 data/ 相同或互相嵌套，启动时强制校验。
* 所有字段均由 CSV 中 8 列（date/open/close/high/low/volume/amount/turnover）推导，
  不依赖任何外部数据。

用法
----
    python features.py --data-dir ./data --out ./panel

    python features.py --data-dir ./data --out ./panel --start 20190101 --end today

输出
----
    panel/
      year=2019/part.parquet   # 按年分区的长表面板
      year=2020/part.parquet
      ...
      latest.parquet           # 最后一个交易日，无标签，供实盘推理
      meta.json                # 字段清单 / 训练特征列表 / 统计信息

主键 (date, code)，一行 = 一只股票在一个交易日的截面样本。
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
LOG = logging.getLogger("features")

RAW_COLS = ["date", "open", "close", "high", "low", "volume", "amount", "turnover"]

# ---- 特征分组 ----
# 基础量价因子（已做截面 rank）
BASE_FEATURES = [
    "ret_5_r", "std_20_r", "amp_20_r", "vr_5_r", "turnover_ma20_r",
    "bias_20_r", "pos_in_range_60_r", "cv_dt_r", "log_mktcap_r",
    "close_pos", "ret_20", "vr_20",
]
# 市场状态（同日对所有股票相同，对截面排序无信息量，默认不喂模型）
MARKET_FEATURES = ["market_ret", "market_breadth"]
# 复用 Selector.py 的 KDJ / BBI / RSV / MACD 指标
SELECTOR_FEATURES = [
    "kdj_k_r", "kdj_j_r", "bbi_bias_r", "bbi_slope_5_r",
    "rsv_21_r", "dif_norm_r",
]
# 战法触发条件（0/1 事件，见 selector_events.py）
EVENT_FEATURES = [
    "ev_j_low", "ev_j_quantile", "ev_dif_pos", "ev_bbi_up",
    "ev_vol_shrink", "ev_price_range", "ev_bbi_kdj", "ev_breakout", "ev_rsv_sl",
]
FEATURE_COLS = BASE_FEATURES + MARKET_FEATURES + SELECTOR_FEATURES + EVENT_FEATURES

LABEL_CLS = "y_cls"
LABEL_REG = "fwd_ret_5"

PANEL_COLS = [
    "date", "code",
    "open", "close", "high", "low", "volume", "amount", "turnover",
    "bar_ok", "gap_days", "is_limit",
    "ret_1", "ret_5", "ret_20",
    "std_20", "amp_20", "close_pos", "pos_in_range_60",
    "vr_5", "vr_20", "turnover_ma20", "vwap", "cv", "cv_dt",
    "float_shares", "real_mktcap", "log_mktcap",
    "ma_20", "bias_20",
    "market_ret", "market_breadth",
    # Selector.py 指标原始值（便于人工核对，不直接入模）
    "kdj_k", "kdj_d", "kdj_j", "bbi", "bbi_bias", "bbi_slope_5",
    "rsv_3", "rsv_21", "dif", "dif_norm",
    "ret_5_r", "std_20_r", "amp_20_r", "vr_5_r", "turnover_ma20_r",
    "bias_20_r", "pos_in_range_60_r", "cv_dt_r", "log_mktcap_r",
    "kdj_k_r", "kdj_j_r", "bbi_bias_r", "bbi_slope_5_r",
    "rsv_21_r", "dif_norm_r",
    # 战法事件特征
    "ev_j_low", "ev_j_quantile", "ev_dif_pos", "ev_bbi_up",
    "ev_vol_shrink", "ev_price_range", "ev_bbi_kdj", "ev_breakout", "ev_rsv_sl",
    "fwd_ret_5", "y_rank", "y_cls",
    "split",
]


# --------------------------------------------------------------------------- #
# 安全校验
# --------------------------------------------------------------------------- #

def snapshot_mtimes(data_dir: Path) -> Dict[str, int]:
    return {p.name: p.stat().st_mtime_ns for p in sorted(data_dir.glob("*.csv"))}


def assert_disjoint(data_dir: Path, out_dir: Path) -> None:
    d, o = data_dir.resolve(), out_dir.resolve()
    if d == o or d in o.parents or o in d.parents:
        raise SystemExit(
            f"[FATAL] 输出目录 {o} 与数据目录 {d} 相同或互相嵌套，拒绝执行。"
        )


# --------------------------------------------------------------------------- #
# 读取与清洗
# --------------------------------------------------------------------------- #

def load_raw(path: Path) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path, usecols=RAW_COLS, parse_dates=["date"])
    except Exception as exc:  # 单文件损坏不应中断整个流程
        LOG.warning("读取 %s 失败，跳过：%s", path.name, exc)
        return None
    if df.empty:
        LOG.warning("%s 为空，跳过", path.name)
        return None
    df["code"] = path.stem
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """标记无效 bar。价格不在此处置空，留给调用方按股票整体决策。"""
    px = df[["open", "close", "high", "low"]]
    bad_price = (px <= 0).any(axis=1) | px.isna().any(axis=1)
    no_trade = (
        df["volume"].isna() | (df["volume"] <= 0)
        | df["amount"].isna() | (df["amount"] <= 0)
        | df["turnover"].isna() | (df["turnover"] <= 0)
    )
    df = df.copy()
    df["bad_price"] = bad_price
    df["bar_ok"] = (~(bad_price | no_trade)).astype("int8")
    return df


# --------------------------------------------------------------------------- #
# 因子计算
# --------------------------------------------------------------------------- #

def _roll(s: pd.Series, n: int, shift: int = 0, how: str = "mean",
          minp: Optional[int] = None) -> pd.Series:
    r = s.shift(shift).rolling(n, min_periods=n if minp is None else minp)
    return getattr(r, how)()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df 已按 (code, date) 排序且已 reset_index。"""
    df = df.copy()
    g = df.groupby("code", sort=False)

    # ---- 时间间隔（仅统计相邻有效 bar 之间的自然日跨度）----
    valid = df.loc[df.bar_ok == 1, ["code", "date"]]
    gap = valid.groupby("code")["date"].diff().dt.days
    df["gap_days"] = gap.reindex(df.index).astype("float32")

    # ---- 收益（停牌 bar 强制置 NaN，避免 0 收益污染）----
    for n in (1, 5, 20):
        df[f"ret_{n}"] = g["close"].pct_change(n)
    df.loc[df.bar_ok == 0, ["ret_1", "ret_5", "ret_20"]] = np.nan

    # ---- 波动 / 形态 ----
    df["std_20"] = g["ret_1"].transform(lambda s: _roll(s, 20, how="std"))
    prev_close = g["close"].shift(1)
    df["amp"] = (df["high"] - df["low"]) / prev_close.replace(0, np.nan)
    df["amp_20"] = g["amp"].transform(lambda s: _roll(s, 20))
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["close_pos"] = ((df["close"] - df["low"]) / rng).clip(0, 1)

    lo60 = g["low"].transform(lambda s: _roll(s, 60, how="min"))
    hi60 = g["high"].transform(lambda s: _roll(s, 60, how="max"))
    df["pos_in_range_60"] = (df["close"] - lo60) / (hi60 - lo60).replace(0, np.nan)

    # ---- 量能 ----
    df["vr_5"] = df["volume"] / g["volume"].transform(lambda s: _roll(s, 5, shift=1))
    df["vr_20"] = df["volume"] / g["volume"].transform(lambda s: _roll(s, 20, shift=1))
    df["turnover_ma20"] = g["turnover"].transform(lambda s: _roll(s, 20, shift=1))

    # ---- 均价与收盘强弱（去复权基准漂移）----
    df["vwap"] = df["amount"] / (df["volume"] * 100)
    df["cv"] = df["close"] / df["vwap"] - 1
    df["cv_dt"] = df["cv"] - g["cv"].transform(lambda s: _roll(s, 60, how="median", minp=20))

    # ---- 规模（不受前复权影响）----
    df["float_shares"] = df["volume"] * 10000 / df["turnover"]
    df["real_mktcap"] = df["amount"] * 100 / df["turnover"]
    # amount=0 或 turnover<=0 的行（已标记 bar_ok=0）会产生 0/负市值，取对数前置空
    df["log_mktcap"] = np.log(df["real_mktcap"].where(df["real_mktcap"] > 0))

    # ---- 趋势 ----
    df["ma_20"] = g["close"].transform(lambda s: _roll(s, 20))
    df["bias_20"] = df["close"] / df["ma_20"] - 1

    # ---- 市场状态（跨股票，同一天）----
    df["market_ret"] = df.groupby("date")["ret_1"].transform("median")
    df["market_breadth"] = df.groupby("date")["ret_1"].transform(lambda s: (s > 0).mean())

    # ---- 涨跌停（股票池仅主板 00/60，阈值 9.8%）----
    df["is_limit"] = (df["ret_1"].abs() > 0.098).astype("int8")

    # ---- 复用 Selector.py 的 KDJ / BBI / RSV / MACD ----
    df = add_selector_indicators(df)

    # ---- 标签 ----
    df["fwd_ret_5"] = g["close"].shift(-5) / df["close"] - 1

    return df


def add_selector_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """直接调用 Selector.py 的实现，保证与选股战法口径一致。

    Selector.compute_kdj 是逐行递推（K[i]=2/3*K[i-1]+1/3*rsv[i]，K[0]=D[0]=50），
    无法向量化，这里按股票分组调用。
    """
    from Selector import compute_bbi, compute_dif, compute_kdj, compute_rsv

    names = ["kdj_k", "kdj_d", "kdj_j", "bbi", "rsv_3", "rsv_21", "dif"]
    buf = {n: np.full(len(df), np.nan, dtype="float64") for n in names}

    for _, sub in df.groupby("code", sort=False):
        px = sub[["high", "low", "close"]]
        kdj = compute_kdj(px, n=9)
        bbi = compute_bbi(px)
        rsv3 = compute_rsv(px, 3)
        rsv21 = compute_rsv(px, 21)
        dif = compute_dif(px, fast=12, slow=26)

        idx = sub.index.to_numpy()
        buf["kdj_k"][idx] = kdj["K"].to_numpy()
        buf["kdj_d"][idx] = kdj["D"].to_numpy()
        buf["kdj_j"][idx] = kdj["J"].to_numpy()
        buf["bbi"][idx] = bbi.to_numpy()
        buf["rsv_3"][idx] = rsv3.to_numpy()
        buf["rsv_21"][idx] = rsv21.to_numpy()
        buf["dif"][idx] = dif.to_numpy()

    for n in names:
        df[n] = buf[n]

    # 派生：把价位量纲的指标变成可跨股票比较的比例型
    df["bbi_bias"] = df["close"] / df["bbi"] - 1
    df["bbi_slope_5"] = df["bbi"] / df.groupby("code")["bbi"].shift(5) - 1
    df["dif_norm"] = df["dif"] / df["close"]

    # 停牌 bar 的指标不可信
    mask = df["bar_ok"] == 0
    df.loc[mask, ["kdj_k", "kdj_d", "kdj_j", "bbi", "rsv_3", "rsv_21",
                  "dif", "bbi_bias", "bbi_slope_5", "dif_norm"]] = np.nan

    # ---- 战法触发事件（0/1）----
    from selector_events import add_event_features
    df = add_event_features(df)
    df.loc[mask, EVENT_FEATURES] = 0

    return df


def add_cross_section(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    base = ["ret_5", "std_20", "amp_20", "vr_5", "turnover_ma20",
            "bias_20", "pos_in_range_60", "cv_dt", "log_mktcap"]
    # 技术指标同样做截面 rank（指标本身量纲一致，但 rank 更稳健）
    indicators = ["kdj_k", "kdj_j", "bbi_bias", "bbi_slope_5", "rsv_21", "dif_norm"]
    by_date = df.groupby("date")
    for col in base + indicators:
        df[f"{col}_r"] = by_date[col].rank(pct=True)
    df["y_rank"] = by_date["fwd_ret_5"].rank(pct=True)
    df["y_cls"] = pd.cut(
        df["fwd_ret_5"], [-np.inf, -0.02, 0.02, np.inf], labels=[0, 1, 2]
    ).astype("Int8")
    return df


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="构建 A 股日频训练面板（只读 data/）")
    p.add_argument("--data-dir", default="./data", help="CSV 行情目录（只读）")
    p.add_argument("--out", default="./panel", help="输出目录，不能与 data-dir 重叠")
    p.add_argument("--start", default=None, help="起始日期 YYYYMMDD 或 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="结束日期 YYYYMMDD 或 YYYY-MM-DD")
    p.add_argument("--min-rows", type=int, default=250,
                   help="单只股票有效 bar 少于此值则剔除（次新股）")
    p.add_argument("--max-gap-days", type=int, default=10,
                   help="相邻有效 bar 跨度超过此天数，视为长期停牌，剔除该行")
    p.add_argument("--train-end", default="2024-01-01", help="train/valid 分界（不含）")
    p.add_argument("--valid-end", default="2025-01-01", help="valid/test 分界（不含）")
    p.add_argument("--format", default="parquet", choices=["parquet", "csv"],
                   help="输出格式；parquet 不可用时自动回退 csv")
    return p.parse_args()


def to_date(s: Optional[str]) -> Optional[pd.Timestamp]:
    if not s:
        return None
    return pd.to_datetime(str(s))


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)

    if not data_dir.is_dir():
        raise SystemExit(f"[FATAL] 数据目录不存在: {data_dir}")
    assert_disjoint(data_dir, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    before = snapshot_mtimes(data_dir)
    if not before:
        raise SystemExit(f"[FATAL] {data_dir} 下没有 CSV")
    LOG.info("发现 %d 个 CSV，源文件只读，输出到 %s", len(before), out_dir.resolve())

    start, end = to_date(args.start), to_date(args.end)

    # ---- 1. 读取 ----
    frames: List[pd.DataFrame] = []
    dropped_bad_price: List[str] = []
    dropped_short: List[str] = []

    for fp in sorted(data_dir.glob("*.csv")):
        df = load_raw(fp)
        if df is None:
            continue
        df = df.sort_values("date").reset_index(drop=True)
        if start is not None:
            df = df[df["date"] >= start]
        if end is not None:
            df = df[df["date"] <= end]
        if df.empty:
            continue
        df = clean(df)
        # 前复权价为负 → 复权基准不可用，整只剔除（如 601919/601225）
        if df["bad_price"].any():
            dropped_bad_price.append(fp.stem)
            continue
        frames.append(df)

    if not frames:
        raise SystemExit("[FATAL] 没有可用数据")

    LOG.info("剔除前复权价为负的股票 %d 只: %s",
             len(dropped_bad_price), ",".join(dropped_bad_price) or "-")

    # ---- 2. 因子 ----
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    df = build_features(df)

    # 长期停牌断层之后的收益不可信
    if args.max_gap_days is not None:
        far = df["gap_days"] > args.max_gap_days
        df.loc[far, ["ret_1", "ret_5", "ret_20", "fwd_ret_5"]] = np.nan

    # 剔除历史过短的股票
    n_valid = df.loc[df["bar_ok"] == 1].groupby("code").size()
    short = n_valid[n_valid < args.min_rows].index
    dropped_short = sorted(short.tolist())
    df = df[~df["code"].isin(short)]

    # ---- 3. 截面 ----
    df = add_cross_section(df)

    # ---- 4. 训练面板 ----
    need = [c for c in FEATURE_COLS if c in df.columns] + ["y_rank"]
    panel = df[(df["bar_ok"] == 1) & (df["gap_days"] <= args.max_gap_days)]
    panel = panel.dropna(subset=need).copy()

    panel["split"] = np.where(
        panel["date"] < pd.Timestamp(args.train_end), "train",
        np.where(panel["date"] < pd.Timestamp(args.valid_end), "valid", "test"),
    )

    panel = panel.reindex(columns=PANEL_COLS)
    for col in panel.select_dtypes("float64").columns:
        panel[col] = panel[col].astype("float32")

    # ---- 5. 写出 ----
    fmt = args.format
    if fmt == "parquet":
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            LOG.warning("pyarrow 未安装，回退为 csv.gz")
            fmt = "csv"

    def dump(sub: pd.DataFrame, path_noext: Path) -> None:
        if fmt == "parquet":
            sub.to_parquet(path_noext.with_suffix(".parquet"), index=False, compression="zstd")
        else:
            sub.to_csv(path_noext.with_suffix(".csv.gz"), index=False, compression="gzip")

    for year, sub in panel.groupby(panel["date"].dt.year, sort=True):
        d = out_dir / f"year={year}"
        d.mkdir(parents=True, exist_ok=True)
        dump(sub, d / "part")

    # 推理表取「特征齐备的最后一个交易日」，不能用 panel 的 max(date)
    # （panel 因 fwd_ret_5 需要未来 5 天，最后 5 个交易日会被 dropna 丢掉）
    infer_need = [c for c in FEATURE_COLS if c in df.columns]
    infer = df[(df["bar_ok"] == 1) & (df["gap_days"] <= args.max_gap_days)]
    infer = infer.dropna(subset=infer_need)
    latest_date = infer["date"].max()
    latest = infer[infer["date"] == latest_date].reindex(columns=PANEL_COLS)
    latest = latest.drop(columns=["fwd_ret_5", "y_rank", "y_cls", "split"])
    for col in latest.select_dtypes("float64").columns:
        latest[col] = latest[col].astype("float32")
    dump(latest, out_dir / "latest")

    # ---- 6. 元信息 ----
    meta = {
        "generated_from": str(data_dir.resolve()),
        "n_source_files": len(before),
        "date_range": [str(panel["date"].min().date()), str(panel["date"].max().date())],
        "n_rows": int(len(panel)),
        "n_codes": int(panel["code"].nunique()),
        "n_dates": int(panel["date"].nunique()),
        "feature_cols": FEATURE_COLS,
        "label_cls": LABEL_CLS,
        "label_reg": LABEL_REG,
        "splits": panel.groupby("split").agg(
            rows=("code", "size"), dates=("date", "nunique")
        ).astype(int).to_dict("index"),
        "dropped_bad_price": dropped_bad_price,
        "dropped_short_history": dropped_short,
        "columns": list(panel.columns),
        "latest_infer_date": str(latest_date.date()),
        "latest_infer_rows": int(len(latest)),
        "dtypes": {c: str(t) for c, t in panel.dtypes.items()},
        "null_rate_pct": (panel.isna().mean() * 100).round(3).to_dict(),
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # ---- 7. 校验源数据未被改动 ----
    after = snapshot_mtimes(data_dir)
    changed = [k for k in before if before[k] != after.get(k)]
    added = sorted(set(after) - set(before))
    if changed or added:
        raise SystemExit(f"[FATAL] 检测到 data/ 被修改！changed={changed} added={added}")

    LOG.info("数据校验通过：%d 个源 CSV 的 mtime 均未变化", len(before))
    LOG.info("面板 %d 行 × %d 列 | %s ~ %s | %d 只股票",
             len(panel), len(panel.columns),
             panel["date"].min().date(), panel["date"].max().date(),
             panel["code"].nunique())
    for name, st in meta["splits"].items():
        LOG.info("  %-5s %8d 行 / %4d 交易日", name, st["rows"], st["dates"])
    LOG.info("输出目录: %s", out_dir.resolve())


if __name__ == "__main__":
    main()
