#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
selector_events.py — 把 Selector.py 的战法触发条件转成 0/1 事件特征

为什么不用 Selector._passes_filters 直接逐日调用
----------------------------------------------
那几个 `_passes_filters` 是「给一段历史、返回 bool」的标量函数，内部有
多重循环（BBI 逐窗口搜索分位、TePu 逐日回溯突破）。对 180 万行逐行调用
需要数小时。这里把条件改写成按股票分组的滚动运算，一次性算出整段面板。

与原始实现的差异（均已用原版 Selector 抽样校验，见 validate_events.py）
------------------------------------------------------------------------
* `bbi_deriv_uptrend`：原实现检查「窗口内一阶差分序列的 q 分位 >= 0」，
  等价于「下跌日占比 <= q」。这里用「滚动 w 日内 ΔBBI<0 的比例 <= q，
  且存在某个 w ∈ [min_window, max_window] 满足」近似，逐窗口向量化。
* TePu 突破：原实现以「截至当日的前 60 日窗口」衡量放量与新高。这里以
  突破日 T 自身的前 60 日窗口衡量，避免使用 T 之后的信息（更严格，
  无前视）。
* 填坑战法依赖 scipy.find_peaks 的 prominence 判定，该判定需要用到峰值
  之后的回撤幅度，在全历史上计算会引入前视偏差。本模块不提供该事件。

输出列全部为 int8 的 0/1（或 NaN→0），可直接作为类别特征喂树模型。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_COLS = [
    "ev_j_low",        # J < j_threshold(10)
    "ev_j_quantile",   # J <= 近60日 J 的 10% 分位
    "ev_dif_pos",      # DIF > 0
    "ev_bbi_up",       # BBI 上升（允许 30% 回撤，窗口 20~60）
    "ev_vol_shrink",   # 连续 3 日成交量 < 近 20 日均量
    "ev_price_range",  # 近 60 日收盘 high/low-1 <= 100%
    "ev_bbi_kdj",      # 少妇战法：ev_bbi_up & (j_low | j_q) & dif_pos & price_range
    "ev_breakout",     # TePu：近 15 日内放量突破 + J 维持 + DIF>0
    "ev_rsv_sl",       # 补票战法：BBI 上升 + 长 RSV>=80 + 短 RSV 回落 + DIF>0
]

# 各战法参数（与 configs.json 对齐）
J_THRESHOLD = 10.0
J_Q = 0.10
J_WINDOW = 60
BBI_MIN_W, BBI_MAX_W, BBI_Q = 20, 60, 0.30
BBI_SL_MIN_W, BBI_SL_MAX_W, BBI_SL_Q = 2, 60, 0.20
VOL_MEAN_W, VOL_SHRINK_DAYS = 20, 3
PRICE_RANGE_PCT = 1.0          # high/low-1 <= 100%
BREAKOUT_UP_PCT = 3.0
BREAKOUT_VOL_THR = 2.0 / 3.0   # vol_T >= others_max / thr
BREAKOUT_OFFSET = 15
BREAKOUT_J_TOL = 10.0
RSV_LONG_N, RSV_SHORT_N, RSV_M = 21, 3, 3


def _roll(df: pd.DataFrame, col: str, n: int, how: str = "mean",
          minp: int = 1, shift: int = 0) -> pd.Series:
    """按 code 分组、按时间顺序的滚动统计，返回与原索引对齐的 Series。"""
    s = df.groupby("code", sort=False)[col].shift(shift) if shift else df[col]
    r = s.groupby(df["code"], sort=False).rolling(n, min_periods=minp)
    out = getattr(r, how)()
    return out.reset_index(level=0, drop=True).sort_index()


def _bbi_uptrend(df: pd.DataFrame, min_w: int, max_w: int,
                 q: float) -> pd.Series:
    """bbi_deriv_uptrend 的向量化等价：存在窗口 w 使下跌日占比 <= q。"""
    d = df.groupby("code", sort=False)["bbi"].diff()
    neg = (d < 0).astype("float64")
    neg = neg.where(df["bbi"].notna())
    ok = pd.Series(False, index=df.index)
    for w in range(min_w, max_w + 1):
        frac = _roll(df.assign(_neg=neg), "_neg", w, "mean", minp=w)
        ok |= frac.le(q).fillna(False)
    return ok


def add_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """df 需含 code/date/close/high/low/volume/kdj_j/dif/bbi/rsv_21/rsv_3。"""
    df = df.copy()
    J = df["kdj_j"]
    g = df.groupby("code", sort=False)

    # ---- 单条件事件 ----
    # rolling().quantile 需要额外参数，单独计算
    j_q = (J.groupby(df["code"], sort=False)
            .rolling(J_WINDOW, min_periods=20).quantile(J_Q)
            .reset_index(level=0, drop=True).sort_index())

    df["ev_j_low"] = (J < J_THRESHOLD).fillna(False)
    df["ev_j_quantile"] = (J <= j_q).fillna(False)
    df["ev_dif_pos"] = (df["dif"] > 0).fillna(False)

    df["ev_bbi_up"] = _bbi_uptrend(df, BBI_MIN_W, BBI_MAX_W, BBI_Q)

    v20 = _roll(df, "volume", VOL_MEAN_W, "mean", minp=VOL_MEAN_W // 2)
    v3max = _roll(df, "volume", VOL_SHRINK_DAYS, "max", minp=1)
    df["ev_vol_shrink"] = (v3max < v20).fillna(False)

    hi60 = _roll(df, "close", J_WINDOW, "max", minp=J_WINDOW // 2)
    lo60 = _roll(df, "close", J_WINDOW, "min", minp=J_WINDOW // 2)
    df["ev_price_range"] = ((hi60 / lo60 - 1) <= PRICE_RANGE_PCT).fillna(False)

    # ---- 少妇战法 ----
    df["ev_bbi_kdj"] = (
        df["ev_bbi_up"]
        & (df["ev_j_low"] | df["ev_j_quantile"])
        & df["ev_dif_pos"]
        & df["ev_price_range"]
    )

    # ---- TePu 放量突破 ----
    pct = g["close"].pct_change() * 100
    v_others = _roll(df, "volume", J_WINDOW - 1, "max", minp=5, shift=1)
    c_prev_max = _roll(df, "close", J_WINDOW - 1, "max", minp=5, shift=1)
    trigger = (
        pct.ge(BREAKOUT_UP_PCT)
        & df["volume"].ge(v_others / BREAKOUT_VOL_THR)
        & df["close"].gt(c_prev_max)
    ).fillna(False)

    brk = pd.Series(False, index=df.index)
    for k in range(1, BREAKOUT_OFFSET + 1):
        min_j = _roll(df, "kdj_j", k, "min", minp=1, shift=1)
        brk |= trigger.shift(k, fill_value=False) & min_j.gt(J - BREAKOUT_J_TOL)
    df["ev_breakout"] = brk & df["ev_dif_pos"] & df["ev_price_range"]

    # ---- 补票战法 ----
    sl_up = _bbi_uptrend(df, BBI_SL_MIN_W, BBI_SL_MAX_W, BBI_SL_Q)
    long_ok = _roll(df, "rsv_21", RSV_M, "min", minp=RSV_M).ge(80)
    short_first = g["rsv_3"].shift(RSV_M - 1)
    short_last = df["rsv_3"]
    short_dip = _roll(df, "rsv_3", RSV_M, "min", minp=RSV_M).lt(20)
    df["ev_rsv_sl"] = (
        sl_up & long_ok & short_first.ge(80) & short_last.ge(80)
        & short_dip & df["ev_dif_pos"]
    ).fillna(False)

    for c in EVENT_COLS:
        df[c] = df[c].astype("int8")
    return df
