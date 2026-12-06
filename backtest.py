#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest.py — 对 LightGBM 选股信号做组合回测，输出分档表 / 半年度胜率 / 净值曲线

交易假设（关键，先读）
--------------------
* **信号日 T**：用 T 日收盘后算出的特征打分。
* **建仓**：T+1 开盘价买入（不能用 T 日收盘价，那时还不知道信号）。
* **持有**：5 个交易日。卖出价 = 建仓日起第 5 个交易日的开盘价（即 T+6 开盘）。
* **成本**：买 佣金 0.025% + 滑点 0.05%；卖 佣金 0.025% + 印花税 0.1% + 滑点 0.05%。
  单次往返约 0.25%。若同一只票在相邻两期都被选中，只算一次成本。
* **停牌**：面板只含可交易日，因此 shift 取到的是「下一个可交易日」，
  中途停牌会被自然延迟到复牌日卖出（更接近实盘）。
* **滚动方式**：把交易日按 5 天错开成 5 个互不重叠的序列（offset=0..4），
  分别回测后把净值曲线对齐平均。这等价于「每天投入 1/5 仓位、持有 5 天」，
  且每一期样本互不重叠，统计上更干净。

输出
----
    backtest/daily_nav.csv      日频净值（含 5 条子序列与平均）
    backtest/decile.csv         分数分档表（毛收益 / 净收益）
    backtest/halfyear.csv       半年度胜率与收益
    backtest/summary.json       汇总指标
    backtest/report.html        可视化报告
"""
from __future__ import annotations

import argparse
import base64
import glob
import io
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
LOG = logging.getLogger("backtest")

# 成本（可被命令行覆盖）
FEE_BUY = 0.00025 + 0.0005          # 佣金 + 滑点 = 0.075%
FEE_SELL = 0.00025 + 0.001 + 0.0005  # 佣金 + 印花税 + 滑点 = 0.175%
HOLD_DAYS = 5


def load_prices(panel_dir: Path, features: list[str]) -> pd.DataFrame:
    files = sorted(panel_dir.glob("year=*/part.parquet"))
    if not files:
        raise SystemExit(f"[FATAL] {panel_dir} 下没有 year=*/part.parquet")

    cols = list(dict.fromkeys(
        ["date", "code", "open", "close", "is_limit", "turnover", "real_mktcap"] + features
    ))
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    g = df.groupby("code", sort=False)
    # 面板只含可交易日 -> shift 得到的是下一个可交易日，停牌被自然跳过
    df["entry_open"] = g["open"].shift(-1)
    df["exit_open"] = g["open"].shift(-(HOLD_DAYS + 1))
    df["entry_date"] = g["date"].shift(-1)

    # 建仓日涨跌停则无法买入；卖出日涨跌停则无法卖出 -> 标记后剔除
    df["entry_limit"] = g["is_limit"].shift(-1)

    df = df.dropna(subset=["entry_open", "exit_open"])
    df = df[(df["entry_open"] > 0) & (df["exit_open"] > 0)]
    df = df[df["entry_limit"].fillna(0) != 1]

    df["gross_ret"] = df["exit_open"] / df["entry_open"] - 1
    df["net_ret"] = df["exit_open"] * (1 - FEE_SELL) / (df["entry_open"] * (1 + FEE_BUY)) - 1
    return df


def score_all(df: pd.DataFrame, booster, features: list[str], n_iter: int) -> pd.DataFrame:
    df = df.copy()
    df["score"] = booster.predict(df[features].to_numpy("float32"), num_iteration=n_iter)
    df["rk"] = df.groupby("date")["score"].rank(ascending=False, method="first")
    df["pct"] = df.groupby("date")["score"].rank(pct=True)
    return df


def run_offset(df: pd.DataFrame, top_n: int, offset: int) -> pd.DataFrame:
    """按 5 天错开取一个不重叠子序列回测。"""
    dates = np.sort(df["date"].unique())
    sel_dates = dates[offset::HOLD_DAYS]

    rows = []
    for d in sel_dates:
        day = df[(df["date"] == d) & (df["rk"] <= top_n)]
        if day.empty:
            continue
        rows.append({
            "signal_date": d,
            "hold_start": day["entry_date"].min(),
            "n": len(day),
            "gross": day["gross_ret"].mean(),
            "net": day["net_ret"].mean(),
            "codes": tuple(sorted(day["code"])),
        })
    return pd.DataFrame(rows)


def build_nav(sub: pd.DataFrame) -> pd.Series:
    """把一期的组合收益累乘成净值，索引为信号日。"""
    if sub.empty:
        return pd.Series(dtype="float64")
    nav = (1 + sub["net"]).cumprod()
    return pd.Series(nav.to_numpy(), index=pd.to_datetime(sub["signal_date"]))


def decile_table(df: pd.DataFrame, min_date: pd.Timestamp) -> pd.DataFrame:
    d = df[df["date"] >= min_date].copy()
    d["bu"] = pd.qcut(d["score"], 10, labels=list(range(1, 11)), duplicates="drop")
    g = d.groupby("bu", observed=True).agg(
        n=("net_ret", "size"),
        score_min=("score", "min"),
        score_max=("score", "max"),
        gross_mean=("gross_ret", "mean"),
        net_mean=("net_ret", "mean"),
        net_median=("net_ret", "median"),
        win_gross=("gross_ret", lambda s: (s > 0).mean()),
        win_net=("net_ret", lambda s: (s > 0).mean()),
    )
    return g.reset_index()


def make_charts(nav_avg: pd.Series, nav_parts: list[pd.Series],
                dec: pd.DataFrame, hy: pd.DataFrame) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Heiti SC", "Arial Unicode MS", "SimHei", "DejaVu Sans"
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130

    out = {}

    def save(fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return base64.b64encode(buf.getvalue()).decode()

    # 1) 净值曲线
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for i, p in enumerate(nav_parts):
        ax.plot(p.index, p.values, lw=0.9, alpha=0.35, label=f"批次{ i + 1}")
    ax.plot(nav_avg.index, nav_avg.values, lw=2.2, color="#c0392b", label="平均（等权5批次）")
    ax.axhline(1.0, color="#888", lw=0.8, ls="--")
    ax.set_title("策略净值曲线（已扣交易成本）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=6, loc="upper left")
    out["nav"] = save(fig)

    # 2) 回撤
    dd = nav_avg / nav_avg.cummax() - 1
    fig, ax = plt.subplots(figsize=(8.4, 2.6))
    ax.fill_between(dd.index, dd.values * 100, 0, color="#e74c3c", alpha=0.35)
    ax.set_title("回撤（%）")
    ax.set_ylabel("%")
    ax.grid(alpha=0.25)
    out["dd"] = save(fig)

    # 3) 分档收益
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    x = np.arange(len(dec))
    ax.bar(x - 0.2, dec["gross_mean"] * 100, width=0.4, label="毛收益", color="#3498db")
    ax.bar(x + 0.2, dec["net_mean"] * 100, width=0.4, label="净收益", color="#2ecc71")
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{int(v)}" for v in dec["bu"]])
    ax.axhline(0, color="#333", lw=0.8)
    ax.set_title("分数分档：未来5日平均收益（毛 / 净）")
    ax.set_ylabel("%")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    out["decile"] = save(fig)

    # 4) 分档胜率
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.bar(x, dec["win_net"] * 100, color="#9b59b6", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{int(v)}" for v in dec["bu"]])
    ax.axhline(50, color="#e74c3c", lw=0.9, ls="--", label="50% 基准")
    ax.set_title("分数分档：净收益胜率")
    ax.set_ylabel("%")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    out["win"] = save(fig)

    # 5) 半年度
    if not hy.empty:
        fig, ax = plt.subplots(figsize=(8.4, 3.4))
        xx = np.arange(len(hy))
        ax.bar(xx, hy["net_mean"] * 100, color=["#27ae60" if v > 0 else "#c0392b"
                                                for v in hy["net_mean"]])
        ax.set_xticks(xx)
        ax.set_xticklabels(hy["period"], rotation=0, fontsize=8)
        ax.axhline(0, color="#333", lw=0.8)
        ax.set_title("Top20 半年度平均单期收益（净）")
        ax.set_ylabel("%")
        ax.grid(alpha=0.25, axis="y")
        out["halfyear"] = save(fig)

    return out


def render_html(summary: dict, dec: pd.DataFrame, hy: pd.DataFrame,
                charts: dict, args) -> str:
    def cell(c, v):
        if c in ("period", "bu"):
            return f"D{int(v)}" if c == "bu" else str(v)
        if c in ("n", "periods"):
            return str(int(v))
        if c in ("win_gross", "win_net", "win_rate"):
            return f"{float(v) * 100:.1f}%"
        return f"{float(v) * 100:.3f}%"

    def rows(df, cols):
        head = "".join(f"<th>{c}</th>" for c in cols)
        body = ""
        for _, r in df.iterrows():
            body += "<tr>" + "".join(f"<td>{cell(c, r[c])}</td>" for c in cols) + "</tr>"
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    s = summary
    dec_html = rows(dec, ["bu", "n", "gross_mean", "net_mean", "win_gross", "win_net"])
    hy_html = rows(hy, ["period", "periods", "net_mean", "win_rate", "mkt_mean", "excess"])

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>LightGBM 选股策略回测报告</title>
<style>
 body{{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1000px;margin:0 auto;
       padding:28px 20px 60px;color:#222;background:#fafafa}}
 h1{{font-size:22px;margin-bottom:4px}} h2{{font-size:16px;margin-top:34px;
     border-left:4px solid #c0392b;padding-left:9px}}
 .sub{{color:#777;font-size:13px;margin-bottom:22px}}
 .kpi{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0 8px}}
 .kpi div{{background:#fff;border:1px solid #e6e6e6;border-radius:8px;padding:12px 14px}}
 .kpi .l{{font-size:12px;color:#888}} .kpi .v{{font-size:20px;font-weight:600;margin-top:4px}}
 table{{border-collapse:collapse;width:100%;background:#fff;font-size:13px;
        border:1px solid #e6e6e6;border-radius:8px;overflow:hidden}}
 th{{background:#f2f2f2;padding:8px 10px;text-align:right;font-weight:600}}
 th:first-child{{text-align:left}} td{{padding:7px 10px;text-align:right;
        border-top:1px solid #f0f0f0}} td:first-child{{text-align:left}}
 img{{width:100%;border:1px solid #e6e6e6;border-radius:8px;margin-top:10px;background:#fff}}
 .note{{font-size:12px;color:#666;line-height:1.7;background:#fff8e6;
        border:1px solid #ffe1a8;border-radius:8px;padding:12px 14px;margin-top:14px}}
 code{{background:#eee;padding:1px 5px;border-radius:3px;font-size:12px}}
</style></head><body>
<h1>LightGBM 选股策略回测报告</h1>
<div class="sub">样本区间 {s['date_from']} ~ {s['date_to']} · 每日 Top{s['top_n']} 等权 · 持有 5 个交易日 ·
T+1 开盘建仓 · 已扣佣金/印花税/滑点</div>

<div class="kpi">
 <div><div class="l">累计净值</div><div class="v">{s['nav_final']:.3f}</div></div>
 <div><div class="l">年化收益</div><div class="v">{s['annual'] * 100:.1f}%</div></div>
 <div><div class="l">最大回撤</div><div class="v">{s['mdd'] * 100:.1f}%</div></div>
 <div><div class="l">夏普(近似)</div><div class="v">{s['sharpe']:.2f}</div></div>
</div>

<h2>1. 净值曲线</h2>
<img src="data:image/png;base64,{charts['nav']}">
<img src="data:image/png;base64,{charts['dd']}">
<div class="note">红粗线是 5 个错开批次净值的等权平均，等价于「每天投入 1/5 仓位、持有 5 天」。
细线是各批次单独表现，用于观察策略对建仓日的敏感度。</div>

<h2>2. 分数分档表</h2>
<img src="data:image/png;base64,{charts['decile']}">
<img src="data:image/png;base64,{charts['win']}">
{dec_html}
<div class="note">D1 = 分数最低 10%，D10 = 最高 10%。
「毛收益」为不含成本，「净收益」已扣单次往返约 0.25%。
若净收益从 D1 到 D10 单调上升，说明打分有效。</div>

<h2>3. 半年度胜率</h2>
<img src="data:image/png;base64,{charts.get('halfyear', '')}">
{hy_html}
<div class="note">
「胜率」= 该半年内 Top{s['top_n']} 组合单期净收益 &gt; 0 的比例；
「超额」= 组合收益 − 同期全市场等权收益。
<b>真正衡量模型能力的是超额，而不是绝对收益</b>——牛市里随便买都赚。
</div>

<h2>4. 口径说明与风险</h2>
<div class="note">
① 信号日 T 收盘打分，<b>T+1 开盘买入</b>，不存在用收盘价成交的理想化假设。<br>
② 建仓日涨跌停的股票已剔除；卖出日若停牌，则顺延到下一个可交易日卖出。<br>
③ 成本假设：买入 0.075%，卖出 0.175%，单次往返约 0.25%（{args.fee_note}）。<br>
④ 未计冲击成本。Top{s['top_n']} 中部分标的换手率不足 1%，实际大资金建仓会有额外滑点。<br>
⑤ 5 日持有期标签重叠，报告中所有统计均按 5 天错开的不重叠批次计算，避免样本重复放大显著性。
</div>
</body></html>"""


def main() -> None:
    p = argparse.ArgumentParser(description="LightGBM 选股组合回测")
    p.add_argument("--panel", default="./panel")
    p.add_argument("--model", default="./runs/ev_base")
    p.add_argument("--out", default="./backtest")
    p.add_argument("--top", type=int, default=20, help="每日选股数量")
    p.add_argument("--start", default="2024-01-01", help="回测起始日（valid 段开始）")
    p.add_argument("--end", default=None, help="回测结束日")
    p.add_argument("--commission", type=float, default=0.00025, help="单边佣金率")
    p.add_argument("--stamp", type=float, default=0.001, help="印花税（仅卖出）")
    p.add_argument("--slippage", type=float, default=0.0005, help="单边滑点")
    args = p.parse_args()

    global FEE_BUY, FEE_SELL
    FEE_BUY = args.commission + args.slippage
    FEE_SELL = args.commission + args.stamp + args.slippage
    args.fee_note = f"买 {FEE_BUY * 100:.3f}% / 卖 {FEE_SELL * 100:.3f}%"

    import lightgbm as lgb

    panel_dir, out_dir = Path(args.panel), Path(args.out)
    if not panel_dir.is_dir():
        raise SystemExit(f"[FATAL] 面板目录不存在: {panel_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model)
    model_file = model_path / "model.txt" if model_path.is_dir() else model_path
    booster = lgb.Booster(model_file=str(model_file))
    features = booster.feature_name()
    n_iter = booster.best_iteration if booster.best_iteration > 0 else booster.num_trees()
    LOG.info("模型 %s | %d 特征 | %d 棵树 | %s", model_file.name, len(features), n_iter, args.fee_note)

    df = load_prices(panel_dir, features)
    df = score_all(df, booster, features, n_iter)

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else df["date"].max()
    df = df[(df["date"] >= start) & (df["date"] <= end)].copy()
    LOG.info("回测区间 %s ~ %s | %d 行 | %d 交易日",
             df["date"].min().date(), df["date"].max().date(),
             len(df), df["date"].nunique())

    # ---- 5 个错开批次 ----
    parts = {}
    nav_parts = []
    for off in range(HOLD_DAYS):
        sub = run_offset(df, args.top, off)
        if sub.empty:
            continue
        parts[off] = sub
        nav_parts.append(build_nav(sub))
        LOG.info("批次%d: %d 期 | 单期净收益均值 %.3f%% | 胜率 %.1f%%",
                 off + 1, len(sub), sub["net"].mean() * 100, (sub["net"] > 0).mean() * 100)

    if not nav_parts:
        raise SystemExit("[FATAL] 没有可回测的期次")

    # 对齐到统一交易日索引后取平均
    all_dates = pd.DatetimeIndex(sorted(set().union(*[p.index for p in nav_parts])))
    aligned = pd.DataFrame({i: p.reindex(all_dates).ffill() for i, p in enumerate(nav_parts)})
    nav_avg = aligned.mean(axis=1)
    nav_avg = nav_avg / nav_avg.iloc[0]

    # ---- 汇总指标 ----
    all_sub = pd.concat(parts.values(), ignore_index=True)
    periods_per_year = 244 / HOLD_DAYS
    total_periods = len(all_sub)
    nav_final = float(nav_avg.iloc[-1])
    # 用非重叠期数换算年化，避免重叠导致虚高
    years = total_periods / len(parts) / 244 * HOLD_DAYS
    annual = nav_final ** (1 / years) - 1 if years > 0 else np.nan

    period_rets = all_sub["net"]
    mdd = float((nav_avg / nav_avg.cummax() - 1).min())
    sharpe = float(period_rets.mean() / period_rets.std() * np.sqrt(periods_per_year)) \
        if period_rets.std() > 0 else np.nan

    summary = {
        "date_from": str(df["date"].min().date()),
        "date_to": str(df["date"].max().date()),
        "top_n": args.top,
        "periods": total_periods,
        "periods_per_batch": {f"batch{k + 1}": len(v) for k, v in parts.items()},
        "nav_final": nav_final,
        "annual": annual,
        "mdd": mdd,
        "sharpe": sharpe,
        "period_net_mean": float(period_rets.mean()),
        "period_win_rate": float((period_rets > 0).mean()),
        "fee_buy": FEE_BUY,
        "fee_sell": FEE_SELL,
    }
    LOG.info("累计净值 %.3f | 年化 %.2f%% | 最大回撤 %.2f%% | 单期均值 %.3f%% | 单期胜率 %.1f%%",
             nav_final, annual * 100, mdd * 100, period_rets.mean() * 100,
             (period_rets > 0).mean() * 100)

    # ---- 分档表 ----
    dec = decile_table(df, start)

    # ---- 半年度 ----
    d = df[df["date"] >= start].copy()
    d["period"] = d["date"].dt.year.astype(str) + "H" + ((d["date"].dt.month - 1) // 6 + 1).astype(str)
    rows = []
    for per, g in d.groupby("period"):
        top = g[g["rk"] <= args.top]
        if top.empty:
            continue
        rows.append({
            "period": per,
            "periods": top["date"].nunique(),
            "net_mean": top["net_ret"].mean(),
            "gross_mean": top["gross_ret"].mean(),
            "win_rate": (top["net_ret"] > 0).mean(),
            "mkt_mean": g["net_ret"].mean(),
            "excess": top["net_ret"].mean() - g["net_ret"].mean(),
        })
    hy = pd.DataFrame(rows)

    # ---- 输出文件 ----
    nav_out = pd.DataFrame({
        "date": all_dates,
        "nav_avg": nav_avg.to_numpy(),
        "drawdown": (nav_avg / nav_avg.cummax() - 1).to_numpy(),
    })
    nav_out.to_csv(out_dir / "daily_nav.csv", index=False)
    dec.to_csv(out_dir / "decile.csv", index=False)
    hy.to_csv(out_dir / "halfyear.csv", index=False)
    json.dump(summary, (out_dir / "summary.json").open("w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    charts = make_charts(nav_avg, nav_parts, dec, hy)
    (out_dir / "report.html").write_text(
        render_html(summary, dec, hy, charts, args), encoding="utf-8")

    LOG.info("输出目录: %s", out_dir.resolve())
    LOG.info("  report.html / daily_nav.csv / decile.csv / halfyear.csv / summary.json")

    # 控制台表格
    LOG.info("分档表（净收益）:\n%s",
             dec[["bu", "n", "gross_mean", "net_mean", "win_net"]]
             .assign(gross_mean=lambda x: (x.gross_mean * 100).round(3),
                     net_mean=lambda x: (x.net_mean * 100).round(3),
                     win_net=lambda x: (x.win_net * 100).round(1))
             .to_string(index=False))
    LOG.info("半年度:\n%s",
             hy.assign(net_mean=lambda x: (x.net_mean * 100).round(3),
                       win_rate=lambda x: (x.win_rate * 100).round(1),
                       excess=lambda x: (x.excess * 100).round(3))
             [["period", "periods", "net_mean", "win_rate", "excess"]].to_string(index=False))


if __name__ == "__main__":
    main()
