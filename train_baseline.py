#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_baseline.py — 用 panel/ 训练 LightGBM 基线并输出 valid / test 评估

方案
----
* 任务：截面排序。回归目标为 `y_rank`（当日未来 5 日收益的截面分位）。
* 切分：fit(<2023-01-01) 训练 / es(2023) 早停 / valid(2024) / test(>=2025) 只评估一次。
* 防泄漏：fit 和 es 各砍掉最后 5 个交易日（`fwd_ret_5` 需未来 5 天，与后段重叠）。
* 评估：
    - 每日 RankIC（预测分 vs 原始 fwd_ret_5 的 Spearman）、ICIR、t 值、IC>0 占比
    - 分位组合：Top10% / Bottom10% 的平均未来 5 日收益、多空价差、胜率
    - 三分类准确率 / macro-F1（预测按当日分位切三分）
    - 单因子基准线（std_20_r / amp_20_r）作对照

用法
----
    python train_baseline.py --panel ./panel --out ./runs/baseline
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
LOG = logging.getLogger("train")

EMBARGO_DAYS = 5          # 标签跨期，训练段尾部需留空
DECILE = 0.10             # 组合分位
PERIODS_PER_YEAR = 244 / 5

# 与 features.py 保持一致的特征分组
MARKET_FEATURES = ["market_ret", "market_breadth"]
SELECTOR_FEATURES = [
    "kdj_k_r", "kdj_j_r", "bbi_bias_r", "bbi_slope_5_r",
    "rsv_21_r", "dif_norm_r",
]
EVENT_FEATURES = [
    "ev_j_low", "ev_j_quantile", "ev_dif_pos", "ev_bbi_up",
    "ev_vol_shrink", "ev_price_range", "ev_bbi_kdj", "ev_breakout", "ev_rsv_sl",
]


# --------------------------------------------------------------------------- #
# 数据
# --------------------------------------------------------------------------- #

def load_panel(panel_dir: Path, feature_cols: List[str],
               extra: List[str]) -> pd.DataFrame:
    files = sorted(panel_dir.glob("year=*/part.parquet"))
    if not files:
        raise SystemExit(f"[FATAL] {panel_dir} 下没有 year=*/part.parquet")
    cols = list(dict.fromkeys(["date", "code", "is_limit"] + feature_cols + extra))
    frames = [pd.read_parquet(f, columns=cols) for f in files]
    df = pd.concat(frames, ignore_index=True)
    LOG.info("载入 %d 行 × %d 列，%s ~ %s",
             len(df), df.shape[1], df["date"].min().date(), df["date"].max().date())
    return df


def trading_days(df: pd.DataFrame) -> np.ndarray:
    return np.sort(df["date"].unique())


def build_splits(df: pd.DataFrame) -> Dict[str, pd.Series]:
    d = df["date"]
    all_days = trading_days(df)
    fit = d < pd.Timestamp("2023-01-01")
    es = (d >= pd.Timestamp("2023-01-01")) & (d < pd.Timestamp("2024-01-01"))
    valid = (d >= pd.Timestamp("2024-01-01")) & (d < pd.Timestamp("2025-01-01"))
    test = d >= pd.Timestamp("2025-01-01")

    # 各段尾部 embargo：去掉最后 EMBARGO_DAYS 个交易日
    fit_days = np.sort(df.loc[fit, "date"].unique())[:-EMBARGO_DAYS]
    es_days = np.sort(df.loc[es, "date"].unique())[:-EMBARGO_DAYS]
    fit = fit & d.isin(fit_days)
    es = es & d.isin(es_days)

    for name, m in [("fit", fit), ("es", es), ("valid", valid), ("test", test)]:
        sub = df.loc[m]
        LOG.info("  %-6s %8d 行 | %4d 交易日 | %s ~ %s",
                 name, len(sub), sub["date"].nunique(),
                 sub["date"].min().date(), sub["date"].max().date())
    return {"fit": fit, "es": es, "valid": valid, "test": test}


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #

def daily_ic(df: pd.DataFrame, score_col: str, ret_col: str = "fwd_ret_5",
             min_n: int = 50) -> pd.Series:
    sub = df[[ "date", score_col, ret_col]].dropna()
    def _ic(x: pd.DataFrame) -> float:
        if len(x) < min_n:
            return np.nan
        return x[score_col].rank().corr(x[ret_col].rank())
    return sub.groupby("date").apply(_ic, include_groups=False).dropna()


def portfolio_stats(df: pd.DataFrame, score_col: str,
                    ret_col: str = "fwd_ret_5") -> Dict[str, float]:
    sub = df[["date", score_col, ret_col]].dropna().copy()
    sub["pct"] = sub.groupby("date")[score_col].rank(pct=True)
    top = sub[sub["pct"] >= 1 - DECILE]
    bot = sub[sub["pct"] <= DECILE]
    ls = (top.groupby("date")[ret_col].mean() - bot.groupby("date")[ret_col].mean()).dropna()

    # 5 日标签重叠会让日频序列严重自相关，年化/IR 会被放大。
    # 这里额外给出每 5 个交易日取样一次的不重叠版本（诚实口径）。
    every5 = ls.iloc[::EMBARGO_DAYS]
    ir_ns = (every5.mean() / every5.std() * np.sqrt(244 / 5)) if every5.std() > 0 else np.nan

    return {
        "top_mean": float(top[ret_col].mean()),
        "bottom_mean": float(bot[ret_col].mean()),
        "long_short_mean": float(ls.mean()),
        "long_short_std": float(ls.std()),
        "long_short_win": float((ls > 0).mean()),
        "long_short_annualized_overlap": float(ls.mean() * PERIODS_PER_YEAR),
        "long_short_ir_overlap": float(ls.mean() / ls.std() * np.sqrt(PERIODS_PER_YEAR)) if ls.std() > 0 else np.nan,
        "n_periods_nonoverlap": int(len(every5)),
        "long_short_annualized": float(every5.mean() * PERIODS_PER_YEAR),
        "long_short_ir": float(ir_ns),
        "long_short_win_nonoverlap": float((every5 > 0).mean()),
    }


def cls_stats(df: pd.DataFrame, score_col: str) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score
    sub = df[["date", score_col, "y_cls"]].dropna().copy()
    sub["pct"] = sub.groupby("date")[score_col].rank(pct=True)
    pred = pd.cut(sub["pct"], [-np.inf, 1 / 3, 2 / 3, np.inf], labels=[0, 1, 2]).astype(int)
    y = sub["y_cls"].astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


def evaluate(df: pd.DataFrame, score_col: str, tag: str) -> Dict[str, object]:
    ic = daily_ic(df, score_col)
    out = {
        "rows": int(len(df)),
        "dates": int(df["date"].nunique()),
        "rank_ic_mean": float(ic.mean()),
        "rank_ic_std": float(ic.std()),
        "icir": float(ic.mean() / ic.std()) if ic.std() > 0 else np.nan,
        "ic_tstat": float(ic.mean() / ic.std() * np.sqrt(len(ic))) if ic.std() > 0 else np.nan,
        "ic_positive_ratio": float((ic > 0).mean()),
        "rank_ic_by_year": {str(k): round(float(v.mean()), 4)
                            for k, v in ic.groupby(ic.index.to_series().dt.year)},
    }
    out.update(portfolio_stats(df, score_col))
    out.update(cls_stats(df, score_col))
    LOG.info("[%s] RankIC=%.4f  ICIR=%.3f  t=%.2f  IC>0=%.1f%%  |  Top10%%=%.3f%%  LS=%.3f%%  acc=%.3f",
             tag, out["rank_ic_mean"], out["icir"], out["ic_tstat"],
             out["ic_positive_ratio"] * 100, out["top_mean"] * 100,
             out["long_short_mean"] * 100, out["accuracy"])
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser(description="LightGBM 基线（截面排序）")
    p.add_argument("--panel", default="./panel")
    p.add_argument("--out", default="./runs/baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=3000)
    p.add_argument("--keep-market", action="store_true",
                   help="保留 market_ret / market_breadth。这两列同一天对所有股票取值相同，"
                        "对截面排序无信息量，仅让树去拟合时间维度，默认排除。")
    p.add_argument("--groups", default="base",
                   help="使用哪些特征组，逗号分隔：base / selector / event / market。默认 base")
    args = p.parse_args()

    panel_dir = Path(args.panel)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.load((panel_dir / "meta.json").open(encoding="utf-8"))
    all_feats: List[str] = meta["feature_cols"]
    groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    if args.keep_market:
        groups.add("market")

    def group_of(f: str) -> str:
        if f in SELECTOR_FEATURES:
            return "selector"
        if f in EVENT_FEATURES:
            return "event"
        if f in MARKET_FEATURES:
            return "market"
        return "base"

    features = [f for f in all_feats if group_of(f) in groups]
    LOG.info("特征组: %s → %d 个特征", sorted(groups), len(features))
    LOG.info("  %s", features)

    df = load_panel(panel_dir, features, ["fwd_ret_5", "y_rank", "y_cls"])
    splits = build_splits(df)

    X = df[features].to_numpy("float32")
    y = df["y_rank"].to_numpy("float32")

    import lightgbm as lgb

    dtrain = lgb.Dataset(X[splits["fit"].to_numpy()], label=y[splits["fit"].to_numpy()],
                         feature_name=features, free_raw_data=False)
    des = lgb.Dataset(X[splits["es"].to_numpy()], label=y[splits["es"].to_numpy()],
                      reference=dtrain, feature_name=features, free_raw_data=False)

    params = {
        "objective": "regression",
        "metric": "l2",
        "learning_rate": 0.03,
        "num_leaves": 63,
        "min_data_in_leaf": 500,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "num_threads": 0,
        "seed": args.seed,
        "verbose": -1,
    }

    LOG.info("开始训练…")
    booster = lgb.train(
        params, dtrain, num_boost_round=args.rounds,
        valid_sets=[des], valid_names=["es"],
        callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)],
    )
    LOG.info("最佳迭代 %d", booster.best_iteration)

    df["pred"] = booster.predict(X, num_iteration=booster.best_iteration)
    df["pred"] = df["pred"].astype("float32")

    result: Dict[str, object] = {
        "best_iteration": int(booster.best_iteration),
        "features": features,
        "params": params,
        "splits": {},
    }

    # 主评估
    for name, key in [("valid(2024)", "valid"), ("test(2025+)", "test")]:
        part = df.loc[splits[key], ["date", "pred", "fwd_ret_5", "y_cls", "y_rank", "is_limit"]]
        result["splits"][key] = evaluate(part, "pred", name)

        # 剔除涨停/跌停不可成交行
        tradeable = part[part["is_limit"] == 0]
        result["splits"][key]["excl_limit"] = evaluate(tradeable, "pred", name + " 剔除涨跌停")

    # 单因子对照：用 panel 原始特征
    ref_cols = ["date", "fwd_ret_5", "std_20_r", "amp_20_r", "vr_5_r",
                "kdj_j_r", "bbi_bias_r", "rsv_21_r", "dif_norm_r"]
    ref = load_panel(panel_dir, [], ref_cols)
    ref_splits = build_splits(ref)
    for key in ("valid", "test"):
        part = ref.loc[ref_splits[key]]
        for f in ref_cols[2:]:
            ic = daily_ic(part.rename(columns={f: "s"}), "s")
            result.setdefault("single_factor_ic", {}).setdefault(key, {})[f] = round(float(ic.mean()), 4)

    imp = pd.DataFrame({
        "feature": features,
        "gain": booster.feature_importance("gain"),
    }).sort_values("gain", ascending=False)
    imp["gain_pct"] = imp["gain"] / imp["gain"].sum() * 100
    result["feature_importance"] = imp.round(4).to_dict("records")
    LOG.info("Top10 特征重要性(%%gain):\n%s", imp.head(10).to_string(index=False))

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    booster.save_model(str(out_dir / "model.txt"))
    LOG.info("已保存: %s", out_dir.resolve())


if __name__ == "__main__":
    main()
