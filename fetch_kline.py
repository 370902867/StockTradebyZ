from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import logging
import random
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

import akshare as ak
import pandas as pd
import requests
import tushare as ts
from mootdx.quotes import Quotes
from tqdm import tqdm

warnings.filterwarnings("ignore")

# --------------------------- 全局日志配置 --------------------------- #
LOG_FILE = Path("fetch.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(filename)s:%(lineno)d %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("fetch_mktcap")

# Baostock 使用全局连接，查询必须串行化；连接可能过期，需要定期/失败后续期
_BAOSTOCK_LOCK = threading.RLock()
_BAOSTOCK_LAST_LOGIN = 0.0
_BAOSTOCK_LOGIN_TTL = 300  # 秒，超过该时间自动重新登录

# 屏蔽第三方库多余 INFO 日志
for noisy in ("httpx", "urllib3", "_client", "akshare"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

# --------------------------- 市值快照 --------------------------- #

def _get_mktcap_ak() -> pd.DataFrame:
    """实时快照，返回列：code, mktcap（单位：元）"""
    for attempt in range(1, 4):
        try:
            df = ak.stock_zh_a_spot_em()
            break
        except Exception as e:
            logger.warning("AKShare 获取市值快照失败(%d/3): %s", attempt, e)
            time.sleep(backoff := random.uniform(1, 3) * attempt)
    else:
        raise RuntimeError("AKShare 连续三次拉取市值快照失败！")

    df = df[["代码", "总市值"]].rename(columns={"代码": "code", "总市值": "mktcap"})
    # 确保code列是字符串类型，避免后续字符串操作失败
    df["code"] = df["code"].astype(str)
    df["mktcap"] = pd.to_numeric(df["mktcap"], errors="coerce")
    return df

def _candidate_a_share_codes() -> List[str]:
    """生成当前筛选规则覆盖的 A 股代码候选集，用于批量查询行情快照。"""
    prefixes = ("600", "601", "603", "605", "000", "001", "002", "003")
    return [f"{prefix}{i:03d}" for prefix in prefixes for i in range(1000)]

def _get_mktcap_tx() -> pd.DataFrame:
    """腾讯行情快照，返回列：code, mktcap（单位：元）。

    腾讯 q= 接口第 45 位为总市值，单位：亿元。
    """
    codes = _candidate_a_share_codes()
    rows = []
    batch_size = 200
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://gu.qq.com/",
    }

    for offset in range(0, len(codes), batch_size):
        batch = codes[offset : offset + batch_size]
        symbols = [("sh" if code.startswith("6") else "sz") + code for code in batch]
        text = None
        for attempt in range(1, 4):
            try:
                resp = requests.get(
                    "https://qt.gtimg.cn/q=" + ",".join(symbols),
                    headers=headers,
                    timeout=15,
                )
                resp.raise_for_status()
                text = resp.content.decode("gbk", "replace")
                break
            except Exception as e:
                logger.warning("腾讯获取市值快照失败(%d/3): %s", attempt, e)
                time.sleep(random.uniform(0.5, 1.5) * attempt)
        if text is None:
            continue

        for line in text.strip().split(";"):
            if '="' not in line:
                continue
            fields = line.split('"')[1].split("~")
            if len(fields) <= 45 or not fields[2].isdigit():
                continue
            try:
                total_mv = float(fields[45]) * 1e8
            except (TypeError, ValueError):
                continue
            if total_mv > 0:
                rows.append((fields[2].zfill(6), total_mv))
        # 避免对免费接口请求过快
        time.sleep(0.05)

    if not rows:
        raise RuntimeError("腾讯连续未获取到有效市值快照！")

    df = pd.DataFrame(rows, columns=["code", "mktcap"]).drop_duplicates(subset="code")
    logger.info("腾讯市值快照获取 %d 只股票", len(df))
    return df

def _get_mktcap_ts() -> pd.DataFrame:
    """使用Tushare获取市值快照，返回列：code, mktcap（单位：元）"""
    for attempt in range(1, 4):
        try:
            df = ts.get_stock_basics()
            if df is not None and not df.empty:
                df = df.reset_index()
                df = df[['code', 'total_mv']].rename(columns={'total_mv': 'mktcap'})
                df['mktcap'] = df['mktcap'] * 1e4  # 转换为元
                df['code'] = df['code'].apply(lambda x: x.zfill(6))
                return df
        except Exception as e:
            logger.warning("Tushare 获取市值快照失败(%d/3): %s", attempt, e)
            time.sleep(backoff := random.uniform(1, 3) * attempt)
    logger.warning("Tushare 获取市值失败，使用备选方案")
    return pd.DataFrame(columns=['code', 'mktcap'])

def _get_mktcap_mootdx() -> pd.DataFrame:
    """Mootdx数据源的市值获取备选方案"""
    logger.warning("使用Mootdx数据源时，市值筛选功能可能受限")
    return pd.DataFrame(columns=['code', 'mktcap'])

# --------------------------- 股票池筛选 --------------------------- #

def get_constituents(
    min_cap: float,
    max_cap: float,
    small_player: bool,
    mktcap_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    df = mktcap_df if mktcap_df is not None else _get_mktcap_ak()

    # 只保留正常的A股股票代码（以60、00、30开头）
    cond = (df["mktcap"] >= min_cap) & (df["mktcap"] <= max_cap)
    # 只允许A股代码格式：600xxx, 601xxx, 603xxx, 605xxx, 000xxx-003xxx, 300xxx, 301xxx
    cond &= df["code"].str.match(r'^(60[0135]|00[0-3]|30[01])\d{3}$')
    if small_player:
        # 排除创业板、科创板等（根据需要调整）
        cond &= ~df["code"].str.startswith(("300", "301", "688", "8", "4"))

    codes = df.loc[cond, "code"].str.zfill(6).tolist()

    # 附加股票池 appendix.json
    try:
        with open("appendix.json", "r", encoding="utf-8") as f:
            appendix_codes = json.load(f)["data"]
    except FileNotFoundError:
        appendix_codes = []
    codes = list(dict.fromkeys(appendix_codes + codes))  # 去重保持顺序

    logger.info("筛选得到 %d 只股票", len(codes))
    return codes

# --------------------------- 历史 K 线抓取 --------------------------- #
COLUMN_MAP_HIST_AK = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "换手率": "turnover",
}

# 统一输出列：成交额单位元，换手率单位 %
OUTPUT_COLUMNS = ["date", "open", "close", "high", "low", "volume", "amount", "turnover"]


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    """统一列顺序、类型与缺失列，保证各数据源输出格式一致。"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for col in OUTPUT_COLUMNS[1:]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = float("nan")
    return df[OUTPUT_COLUMNS].sort_values("date").reset_index(drop=True)

_FREQ_MAP = {
    0: "5m",
    1: "15m",
    2: "30m",
    3: "1h",
    4: "day",
    5: "week",
    6: "mon",
    7: "1m",
    8: "1m",
    9: "day",
    10: "3mon",
    11: "year",
}

# ---------- Tushare 工具函数 ---------- #

def _to_ts_code(code: str) -> str:
    return f"{code.zfill(6)}.SH" if code.startswith(("60", "68", "9")) else f"{code.zfill(6)}.SZ"


def _get_kline_tushare(code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    ts_code = _to_ts_code(code)
    adj_flag = None if adjust == "" else adjust
    for attempt in range(1, 4):
        try:
            df = ts.pro_bar(
                ts_code=ts_code,
                adj=adj_flag,
                start_date=start,
                end_date=end,
                freq="D",
                factors=["tor"],
            )
            break
        except Exception as e:
            logger.warning("Tushare 拉取 %s 失败(%d/3): %s", code, attempt, e)
            time.sleep(random.uniform(1, 2) * attempt)
    else:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.rename(
        columns={"trade_date": "date", "vol": "volume", "turnover_rate": "turnover"}
    ).copy()
    df["date"] = pd.to_datetime(df["date"])
    if "amount" in df.columns:
        # Tushare 成交额单位为千元，统一换算为元
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce") * 1000
    return _finalize(df)

# ---------- AKShare 工具函数 ---------- #

def _get_kline_akshare(code: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    for attempt in range(1, 4):
        try:
            df = ak.stock_zh_a_hist_em(
                symbol=code,
                period="daily",
                start_date=start,
                end_date=end,
                adjust=adjust,
            )
            break
        except Exception as e:
            logger.warning("AKShare 拉取 %s 失败(%d/3): %s", code, attempt, e)
            time.sleep(random.uniform(1, 2) * attempt)
    else:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = (
        df[list(COLUMN_MAP_HIST_AK)]
        .rename(columns=COLUMN_MAP_HIST_AK)
        .assign(date=lambda x: pd.to_datetime(x["date"]))
    )
    # 东财换手率已是百分比，成交额已是元
    return _finalize(df)

# ---------- 新浪日线工具函数 ---------- #

def _get_kline_sina(code: str, start: str, end: str, adjust: str, freq_code: int) -> pd.DataFrame:
    """使用新浪日线接口（经 akshare 封装）抓取前复权/后复权/不复权日线。"""
    if freq_code not in (4, 9):
        raise ValueError("sina 数据源仅支持日线，请使用 --frequency 4")

    symbol = ("sh" if code.startswith("6") else "sz") + code.zfill(6)
    for attempt in range(1, 4):
        try:
            df = ak.stock_zh_a_hist_sina(
                symbol=symbol,
                start_date=start,
                end_date=end,
                adjust=adjust,
            )
            break
        except Exception as e:
            logger.warning("新浪拉取 %s 失败(%d/3): %s", code, attempt, e)
            time.sleep(random.uniform(1, 2) * attempt)
    else:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    # 新浪成交量单位为股，转换为手，与东财/mootdx 历史数据保持一致
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100
    # 新浪换手率为小数，转换为百分比
    if "turnover" in df.columns:
        df["turnover"] = pd.to_numeric(df["turnover"], errors="coerce") * 100
    return _finalize(df)

# ---------- 腾讯日线工具函数 ---------- #

def _get_kline_tx(code: str, start: str, end: str, adjust: str, freq_code: int) -> pd.DataFrame:
    """腾讯日线接口（经 akshare 封装）；速度快且不依赖 JS 引擎，适合多线程。"""
    if freq_code not in (4, 9):
        raise ValueError("tx 数据源仅支持日线，请使用 --frequency 4")

    symbol = ("sh" if code.startswith("6") else "sz") + code.zfill(6)
    for attempt in range(1, 4):
        try:
            # 腾讯接口内部使用 tqdm 打印进度，多线程下会污染输出，这里临时屏蔽
            with contextlib.redirect_stderr(io.StringIO()):
                df = ak.stock_zh_a_hist_tx(
                    symbol=symbol,
                    start_date=start,
                    end_date=end,
                    adjust=adjust,
                )
            break
        except Exception as e:
            logger.warning("腾讯拉取 %s 失败(%d/3): %s", code, attempt, e)
            time.sleep(random.uniform(1, 2) * attempt)
    else:
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    # 腾讯成交量单位为股，转换为手
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100
    # 腾讯换手率为小数，转换为百分比
    if "turnover" in df.columns:
        df["turnover"] = pd.to_numeric(df["turnover"], errors="coerce") * 100
    return _finalize(df)

# ---------- Baostock / efinance 工具函数 ---------- #

_BS_FREQ_MAP = {
    0: "5", 1: "15", 2: "30", 3: "60",
    4: "d", 5: "w", 6: "m", 9: "d",
}
_BS_ADJUST_MAP = {"qfq": "2", "hfq": "1", "": "3"}

_EF_FREQ_MAP = {
    0: 5, 1: 15, 2: 30, 3: 60,
    4: 101, 5: 102, 6: 103, 9: 101,
}
_EF_ADJUST_MAP = {"qfq": 1, "hfq": 2, "": 0}


def _baostock_login(force: bool = False) -> None:
    """登录/续期 Baostock；默认 5 分钟内复用连接。"""
    global _BAOSTOCK_LAST_LOGIN
    import baostock as bs

    with _BAOSTOCK_LOCK:
        now = time.time()
        if not force and _BAOSTOCK_LAST_LOGIN and now - _BAOSTOCK_LAST_LOGIN < _BAOSTOCK_LOGIN_TTL:
            return
        result = bs.login()
        if str(result.error_code) != "0":
            raise RuntimeError(f"baostock 登录失败: {result.error_msg}")
        _BAOSTOCK_LAST_LOGIN = time.time()
        logger.info("baostock 登录成功")


def _get_kline_baostock(code: str, start: str, end: str, adjust: str, freq_code: int) -> pd.DataFrame:
    """Baostock 历史 K 线；连接过期时自动重新登录并重试。"""
    import baostock as bs

    if freq_code not in _BS_FREQ_MAP:
        raise ValueError("baostock 数据源仅支持 5m/15m/30m/1h/day/week/month")

    symbol = ("sh." if code.startswith("6") else "sz.") + code.zfill(6)
    start_fmt = f"{start[:4]}-{start[4:6]}-{start[6:8]}"
    end_fmt = f"{end[:4]}-{end[4:6]}-{end[6:8]}"
    # turn（换手率）仅日/周/月线提供，分钟线含该字段会查询失败
    if freq_code in (4, 5, 6, 9):
        fields = "date,code,open,high,low,close,volume,amount,turn"
    else:
        fields = "date,code,open,high,low,close,volume,amount"

    last_error = "未知错误"
    with _BAOSTOCK_LOCK:
        for attempt in range(1, 4):
            # 首次复用现有连接；失败后强制重新登录再试
            _baostock_login(force=attempt > 1)
            try:
                rs = bs.query_history_k_data_plus(
                    symbol,
                    fields,
                    start_date=start_fmt,
                    end_date=end_fmt,
                    frequency=_BS_FREQ_MAP[freq_code],
                    adjustflag=_BS_ADJUST_MAP[adjust],
                )
                if str(rs.error_code) == "0":
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    break
                last_error = rs.error_msg
                logger.warning(
                    "baostock 查询 %s 失败(%d/3): %s，重新登录后重试",
                    code, attempt, rs.error_msg,
                )
            except Exception as e:
                last_error = str(e)
                logger.warning(
                    "baostock 查询 %s 异常(%d/3): %s，重新登录后重试",
                    code, attempt, e,
                )
            if attempt < 3:
                time.sleep(attempt)
        else:
            raise RuntimeError(f"baostock 查询 {code} 连续三次失败: {last_error}")

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=fields.split(","))
    df = df.rename(columns={"turn": "turnover"})
    # Baostock 成交量单位为股，转换为手
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce") / 100
    # turn 单位已是百分比，无需换算
    return _finalize(df)


def _get_kline_efinance(code: str, start: str, end: str, adjust: str, freq_code: int) -> pd.DataFrame:
    """efinance 历史 K 线；底层同样来自东方财富公开接口。"""
    import efinance as ef

    if freq_code not in _EF_FREQ_MAP:
        raise ValueError("efinance 数据源仅支持 5m/15m/30m/1h/day/week/month")

    stock_code = code.zfill(6)
    df = ef.stock.get_quote_history(
        stock_codes=stock_code,
        beg=start,
        end=end,
        klt=_EF_FREQ_MAP[freq_code],
        fqt=_EF_ADJUST_MAP[adjust],
    )
    if isinstance(df, dict):
        df = df.get(stock_code)
    if df is None:
        raise RuntimeError(f"efinance 拉取 {code} 返回空结果")
    if df.empty:
        return pd.DataFrame()

    df = df.rename(
        columns={
            **COLUMN_MAP_HIST_AK,
            "date": "date", "open": "open", "close": "close",
            "high": "high", "low": "low", "volume": "volume",
        }
    )
    df = df.loc[:, ~df.columns.duplicated()]
    # efinance 换手率已是百分比，成交额已是元
    return _finalize(df)

# ---------- Mootdx 工具函数 ---------- #

def _get_kline_mootdx(code: str, start: str, end: str, adjust: str, freq_code: int) -> pd.DataFrame:    
    symbol = code.zfill(6)
    freq = _FREQ_MAP.get(freq_code, "day")
    
    for attempt in range(1, 4):
        try:
            client = Quotes.factory(market="std")
            # 设置超时时间为10秒
            import socket
            socket.setdefaulttimeout(10)
            
            df = client.bars(symbol=symbol, frequency=freq, adjust=adjust or None)
            break
        except Exception as e:
            logger.warning("Mootdx 拉取 %s 失败(%d/3): %s", code, attempt, e)
            time.sleep(random.uniform(1, 2) * attempt)
    else:
        return pd.DataFrame()
    
    if df is None or df.empty:
        return pd.DataFrame()
    
    df = df.rename(
        columns={"datetime": "date", "open": "open", "high": "high", "low": "low", "close": "close", "vol": "volume"}
    )
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    start_ts = pd.to_datetime(start, format="%Y%m%d")
    end_ts = pd.to_datetime(end, format="%Y%m%d")
    df = df[(df["date"].dt.date >= start_ts.date()) & (df["date"].dt.date <= end_ts.date())].copy()
    # Mootdx 不提供换手率，_finalize 会补空值
    return _finalize(df)

# ---------- 通用接口 ---------- #

def get_kline(
    code: str,
    start: str,
    end: str,
    adjust: str,
    datasource: str,
    freq_code: int = 4,
) -> pd.DataFrame:
    if datasource == "tushare":
        return _get_kline_tushare(code, start, end, adjust)
    elif datasource == "akshare":
        return _get_kline_akshare(code, start, end, adjust)
    elif datasource == "sina":
        return _get_kline_sina(code, start, end, adjust, freq_code)
    elif datasource == "tx":
        return _get_kline_tx(code, start, end, adjust, freq_code)
    elif datasource == "baostock":
        return _get_kline_baostock(code, start, end, adjust, freq_code)
    elif datasource == "efinance":
        return _get_kline_efinance(code, start, end, adjust, freq_code)
    elif datasource == "mootdx":        
        return _get_kline_mootdx(code, start, end, adjust, freq_code)
    else:
        raise ValueError("datasource 仅支持 'tushare', 'akshare', 'sina', 'tx', 'baostock', 'efinance' 或 'mootdx'")

# ---------- 数据校验 ---------- #

def validate(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)
    if df["date"].isna().any():
        raise ValueError("存在缺失日期！")
    if (df["date"] > pd.Timestamp.today()).any():
        raise ValueError("数据包含未来日期，可能抓取错误！")
    return df

def drop_dup_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[:, ~df.columns.duplicated()]
# ---------- 单只股票抓取 ---------- #
def fetch_one(
    code: str,
    start: str,
    end: str,
    out_dir: Path,
    incremental: bool,
    datasource: str,
    freq_code: int,
):    
    csv_path = out_dir / f"{code}.csv"

    # 增量更新：若本地已有数据则从最后一天开始
    if incremental and csv_path.exists():
        try:
            existing = pd.read_csv(csv_path, parse_dates=["date"])
            last_date = existing["date"].max()
            if last_date.date() > pd.to_datetime(end, format="%Y%m%d").date():
                logger.debug("%s 已是最新，无需更新", code)
                return
            start = last_date.strftime("%Y%m%d")
        except Exception:
            logger.exception("读取 %s 失败，将重新下载", csv_path)

    for attempt in range(1, 4):
        try:            
            new_df = get_kline(code, start, end, "qfq", datasource, freq_code)
            if new_df.empty:
                logger.debug("%s 无新数据", code)
                break
            new_df = validate(new_df)
            if csv_path.exists() and incremental:
                old_df = pd.read_csv(
                    csv_path,
                    parse_dates=["date"],
                    index_col=False
                )
                old_df = drop_dup_columns(old_df)
                new_df = drop_dup_columns(new_df)
                new_df = (
                    pd.concat([old_df, new_df], ignore_index=True)
                    .drop_duplicates(subset="date")
                    .sort_values("date")
                )
            new_df.to_csv(csv_path, index=False)
            break
        except Exception:
            logger.exception("%s 第 %d 次抓取失败", code, attempt)
            time.sleep(random.uniform(1, 3) * attempt)  # 指数退避
    else:
        logger.error("%s 三次抓取均失败，已跳过！", code)


# ---------- 主入口 ---------- #

def main():
    parser = argparse.ArgumentParser(description="按市值筛选 A 股并抓取历史 K 线")
    parser.add_argument("--datasource", choices=["tushare", "akshare", "sina", "tx", "baostock", "efinance", "mootdx"], default="tushare", help="历史 K 线数据源")
    parser.add_argument("--mktcap-source", choices=["auto", "tencent", "akshare", "tushare"], default="auto", help="市值快照数据源")
    parser.add_argument("--frequency", type=int, choices=list(_FREQ_MAP.keys()), default=4, help="K线频率编码，参见说明")
    parser.add_argument("--exclude-gem", default=True, help="True则排除创业板/科创板/北交所")
    parser.add_argument("--min-mktcap", type=float, default=5e9, help="最小总市值（含），单位：元")
    parser.add_argument("--max-mktcap", type=float, default=float("+inf"), help="最大总市值（含），单位：元，默认无限制")
    parser.add_argument("--start", default="20190101", help="起始日期 YYYYMMDD 或 'today'")
    parser.add_argument("--end", default="today", help="结束日期 YYYYMMDD 或 'today'")
    parser.add_argument("--out", default="./data", help="输出目录")
    parser.add_argument("--workers", type=int, default=3, help="并发线程数")
    args = parser.parse_args()

    # ---------- Token / 连接处理 ---------- #
    bs = None
    if args.datasource == "tushare":
        ts_token = "fa3d47f17ddea7d890b38511d28ff0e5e91b8675881af6ff3b611358"  # 在这里补充token
        ts.set_token(ts_token)
        global pro
        pro = ts.pro_api()
    elif args.datasource == "baostock":
        import baostock as bs
        _baostock_login(force=True)

    # ---------- 日期解析 ---------- #
    start = dt.date.today().strftime("%Y%m%d") if args.start.lower() == "today" else args.start
    end = dt.date.today().strftime("%Y%m%d") if args.end.lower() == "today" else args.end

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 市值快照 & 股票池 ---------- #
    # 根据数据源选择市值获取方法
    if args.mktcap_source == "tencent":
        mktcap_df = _get_mktcap_tx()
    elif args.mktcap_source == "akshare":
        mktcap_df = _get_mktcap_ak()
    elif args.mktcap_source == "tushare":
        mktcap_df = _get_mktcap_ts()
    elif args.datasource == "mootdx":
        mktcap_df = _get_mktcap_mootdx()
    elif args.datasource == "tushare":
        mktcap_df = _get_mktcap_ts()
    elif args.datasource in ("sina", "tx", "baostock", "efinance"):
        mktcap_df = _get_mktcap_tx()
    else:
        # 自动模式：AKShare -> Tushare -> 腾讯行情
        try:
            mktcap_df = _get_mktcap_ak()
        except RuntimeError:
            logger.warning("尝试使用Tushare作为备选市值数据源")
            mktcap_df = _get_mktcap_ts()
        if mktcap_df.empty:
            logger.warning("尝试使用腾讯行情作为备选市值数据源")
            mktcap_df = _get_mktcap_tx()

    codes_from_filter = get_constituents(
        args.min_mktcap,
        args.max_mktcap,
        args.exclude_gem,
        mktcap_df=mktcap_df,
    )    
    # 加上本地已有的股票，确保旧数据也能更新
    local_codes = [p.stem for p in out_dir.glob("*.csv")]
    # 合并并去重
    all_codes = sorted(set(codes_from_filter) | set(local_codes))
    # 再次筛选，只保留符合A股代码格式的股票
    import re
    codes = [code for code in all_codes if re.match(r'^(60[0135]|00[0-3]|30[01])\d{3}$', code)]

    if not codes:
        logger.error("筛选结果为空，请调整参数！")
        sys.exit(1)

    logger.info(
        "开始抓取 %d 支股票 | 数据源:%s | 频率:%s | 日期:%s → %s",
        len(codes),
        args.datasource,
        _FREQ_MAP[args.frequency],
        start,
        end,
    )

    # ---------- 多线程抓取 ---------- #
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                fetch_one,
                code,
                start,
                end,
                out_dir,
                True,
                args.datasource,
                args.frequency,
            )
            for code in codes
        ]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="下载进度"):
            pass

    if bs is not None:
        bs.logout()

    logger.info("全部任务完成，数据已保存至 %s", out_dir.resolve())


if __name__ == "__main__":
    main()
