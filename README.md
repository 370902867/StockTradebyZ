# Z哥战法的Python实现

> **更新时间：2026-12-05** – 新增**腾讯（tx）数据源**（支持高并发，全量约 1~2 分钟）、新浪 / Baostock / efinance 数据源、腾讯市值快照与 `--mktcap-source` 参数。

---

## 目录

* [项目简介](#项目简介)
* [快速上手](#快速上手)

  * [安装依赖](#安装依赖)
  * [Tushare Token（可选）](#tushare-token可选)
  * [Mootdx 运行前置步骤](#mootdx-运行前置步骤)
  * [数据源选择与推荐](#数据源选择与推荐)
  * [下载历史行情](#下载历史行情)
  * [运行选股](#运行选股)
* [参数说明](#参数说明)

  * [`fetch_kline.py`](#fetch_klinepy)

    * [K 线频率编码](#k-线频率编码)
  * [`select_stock.py`](#select_stockpy)
  * [内置策略参数](#内置策略参数)

    * [1. BBIKDJSelector（少妇战法）](#1-bbikdjselector少妇战法)
    * [2. PeakKDJSelector（填坑战法）](#2-peakkdjselector填坑战法)
    * [3. BBIShortLongSelector（补票战法）](#3-bbishortlongselector补票战法)
    * [4. BreakoutVolumeKDJSelector（TePu 战法）](#4-breakoutvolumekdjselectortepu-战法)
* [**机器学习选股（ML 流水线）**](#机器学习选股ml-流水线)

  * [整体流程](#整体流程)
  * [1. `features.py` — 特征工程](#1-featurespy--特征工程)
  * [2. `train_baseline.py` — 训练模型](#2-train_baselinepy--训练模型)
  * [3. `predict.py` — 每日选股](#3-predictpy--每日选股)
  * [4. `backtest.py` — 组合回测](#4-backtestpy--组合回测)
  * [模型原理](#模型原理)
  * [实测效果与风险](#实测效果与风险)
* [项目结构](#项目结构)
* [免责声明](#免责声明)

---

## 项目简介

| 名称                    | 功能简介                                                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **`fetch_kline.py`**  | *按市值筛选* A 股股票，并抓取其**历史 K 线**保存为 CSV。支持 **腾讯（tx）/ Sina / Baostock / AkShare / Tushare / efinance / Mootdx** 七大数据源，自动增量更新、多线程下载。其中 **腾讯源实测速度最快且支持高并发**（15 线程下全量主板约 1~2 分钟）。市值快照可通过 `--mktcap-source` 选择，每次运行实时拉取。 |
| **`select_stock.py`** | 读取本地 CSV 行情，依据 `configs.json` 中的 **Selector** 定义批量选股，结果输出到 `select_results.log` 与控制台。                            |
| **`features.py`** | *(ML)* 把 `data/*.csv` 汇总成训练面板：数据清洗、70 列衍生特征、截面分位、标签与切分。**对 `data/` 只读。** |
| **`train_baseline.py`** | *(ML)* 用 LightGBM 训练截面排序模型，输出 `model.txt` 与完整评估指标（RankIC / ICIR / 分组收益）。 |
| **`predict.py`** | *(ML)* 加载模型对最新交易日打分，输出全量打分表与 Top N 选股清单。 |
| **`backtest.py`** | *(ML)* 组合回测：T+1 开盘建仓、扣佣金/印花税/滑点，生成净值曲线与 HTML 报告。 |

内置战法（见 `Selector.py`）：

* **BBIKDJSelector**（少妇战法）
* **PeakKDJSelector**（填坑战法）
* **BBIShortLongSelector**（补票战法）
* **BreakoutVolumeKDJSelector**（TePu 战法）

> 另有一条独立的**机器学习选股流水线**（`features.py` → `train_baseline.py` → `predict.py` / `backtest.py`），与战法选股互不影响，详见 [机器学习选股（ML 流水线）](#机器学习选股ml-流水线)。

---

## 快速上手

### 安装依赖

```bash
# 创建并激活 Python 3.12 虚拟环境（推荐）
conda create -n stock python=3.12
conda activate stock

# 进入项目目录（将以下路径替换为你的实际路径）
cd "你的路径"

# 安装依赖
pip install -r requirements.txt

# 若遇到 cffi 安装报错，可先升级后重试
pip install --upgrade cffi  
```

> 主要依赖：`akshare`、`tushare`、`mootdx`、`baostock`、`efinance`、`pandas`、`tqdm`、`requests` 等。
>
> **机器学习流水线额外需要**：`lightgbm`、`pyarrow`、`matplotlib`。安装：
>
> ```bash
> pip install lightgbm pyarrow matplotlib
> ```
>
> `pyarrow` 用于 parquet 读写（缺失时 `features.py` 会自动回退为 `csv.gz`）；`matplotlib` 用于生成回测图表（缺失时 `backtest.py` 只输出 csv/json）。

### Tushare Token（可选）

若选择 **Tushare** 作为数据源，请按以下步骤操作：

1. **注册账号**
   点击专属注册链接 [https://tushare.pro/register?reg=820660](https://tushare.pro/register?reg=820660) 完成注册。*通过该链接注册，我将获得 50 积分 – 感谢支持！*
2. **开通基础权限**
   登录后进入「**平台介绍 → 社区捐助**」，按提示捐赠 **200 元/年** 可解锁 Tushare 基础接口。
3. **获取 Token**
   打开个人主页，点击 **「接口 Token」**，复制生成的 Token。
4. **填入代码**
   在 `fetch_kline.py` 中搜索 `ts_token`，替换为你的 Token：

   ```python
   ts_token = "***"  # ← 替换为你的 Token
   ```

### Mootdx 运行前置步骤

**注意：Mootdx 下载的是未复权数据，会使选股结果存在偏差；当前环境实测 Mootdx 行情服务不可用，建议优先使用 Sina 或 Baostock。**

如仍需使用 Mootdx，需先探测最快行情服务器一次：

```bash
python -m mootdx bestip -vv
```

脚本将保存最佳 IP，后续抓取更稳定。

### 数据源选择与推荐

> **当前推荐使用腾讯（`tx`）数据源。** 实测它是所有免费源里最快的：单只约 0.065 秒，15 线程稳定运行不崩溃，主板 1872 只全量下载约 **1~2 分钟**（Baostock 串行需要数小时，新浪多线程会崩溃）。它与 Baostock 的数据口径一致（收盘价完全相同、成交额差 < 50 元、换手率差 < 0.01%），两者数据可以混用。

| `--datasource` | 数据来源 | 当前状态 | 说明 |
| :--- | :--- | :--- | :--- |
| `tx` | 腾讯日线（经 AkShare 的 `stock_zh_a_hist_tx`） | ✅ **推荐** | **速度最快、支持高并发**：单只约 0.065 秒，15 线程稳定；仅支持日线（编码 4/9）；数据精度略低于 Baostock（金额差 <50 元）。 |
| `sina` | 新浪日线（经 AkShare 的 `stock_zh_a_hist_sina`） | ⚠️ 可用但不建议多线程 | 单只最快，但底层用 `py_mini_racer` 解密，非线程安全，8 线程以上会崩溃；仅支持日线（编码 4/9）。 |
| `baostock` | Baostock 证券宝 | ✅ 可用 | 免费、稳定，支持日/周/月及分钟线；查询串行，单只约 3 秒；连接过期会自动重登并重试。 |
| `akshare` | 东方财富公开接口 | ⚠️ 当前环境常失败 | 易受代理/网络影响，报 `RemoteDisconnected`。 |
| `efinance` | 东方财富公开接口 | ⚠️ 当前环境不可用 | 与 AkShare 同源，同样受代理阻断；网络正常时可用。 |
| `tushare` | Tushare Pro | ⚠️ 需 Token | 需要注册并填入 Token；当前环境曾出现 DNS 解析失败。 |
| `mootdx` | Mootdx | ❌ 当前环境不可用 | 未复权，且实测行情服务不可用。 |

`--mktcap-source` **只决定市值快照来源，不决定 K 线来源**。可选值：

| `--mktcap-source` | 说明 |
| :--- | :--- |
| `auto` | 默认：AkShare → Tushare → 腾讯行情，依次兜底。 |
| `tencent` | 当前推荐：腾讯批量行情快照，绕开东方财富接口。 |
| `akshare` | 东方财富实时快照，当前环境常失败。 |
| `tushare` | Tushare 快照，需要 Token。 |

> 注意：`--datasource sina / baostock / efinance` 时，若未显式指定 `--mktcap-source`，脚本会自动使用腾讯行情作为市值快照来源。

### 下载历史行情

推荐命令（腾讯日线 + 腾讯市值快照，速度最快）：

```bash
python fetch_kline.py \
  --datasource tx          # tx / baostock / sina / akshare / efinance / tushare / mootdx
  --mktcap-source tencent  # tencent / auto / akshare / tushare
  --frequency 4            # K 线频率编码（4 = 日线）
  --exclude-gem true       # 排除创业板 / 科创板 / 北交所
  --min-mktcap 5e9         # 最小总市值（元）
  --max-mktcap +inf        # 最大总市值（元）
  --start 20190101         # 起始日期（YYYYMMDD 或 today）
  --end today              # 结束日期
  --out ./data             # 输出目录
  --workers 15             # 并发线程数（tx 支持高并发，10~15 最佳）
```

> 实测参考：`--datasource tx --workers 15` 增量补齐 697 只股票仅用 **79 秒**；全量 1872 只首次下载约 1~2 分钟。作为对比，同样任务用 `baostock` 需数小时，且 `--workers` 必须设为 1~2。

Baostock 备用命令：

```bash
python fetch_kline.py \
  --datasource baostock \
  --mktcap-source tencent \
  --frequency 4 \
  --exclude-gem true \
  --min-mktcap 5e9 \
  --max-mktcap +inf \
  --start 20190101 \
  --end today \
  --out ./data \
  --workers 2
```

*首跑* 下载完整历史；之后脚本会 **增量更新**。

### 运行选股

```bash
python select_stock.py \
  --data-dir ./data        # CSV 行情目录
  --config ./configs.json  # Selector 配置
  --date 2025-07-02        # 交易日（缺省 = 最新）
```

示例输出：

```
============== 选股结果 [填坑战法] ===============
交易日: 2025-07-02
符合条件股票数: 2
600690, 000333
```

---

## 参数说明

### `fetch_kline.py`

| 参数                  | 默认值        | 说明                                                       |
| ------------------- | ---------- | -------------------------------------------------------- |
| `--datasource`      | `tushare`  | K 线数据源：`tushare` / `akshare` / `sina` / `tx` / `baostock` / `efinance` / `mootdx` |
| `--mktcap-source`   | `auto`     | 市值快照源：`auto` / `tencent` / `akshare` / `tushare`           |
| `--frequency`       | `4`        | K 线频率编码（下表）                                              |
| `--exclude-gem`     | `true`     | 排除创业板/科创板/北交所                                           |
| `--min-mktcap`      | `5e9`      | 最小总市值（元）                                               |
| `--max-mktcap`      | `+inf`     | 最大总市值（元）                                               |
| `--start` / `--end` | `20190101` / `today` | 日期范围，`YYYYMMDD` 或 `today`                     |
| `--out`             | `./data`   | 输出目录                                                   |
| `--workers`         | `3`        | 并发线程数；tx 建议 `10~15`，baostock 内部串行建议 `1~2`          |

#### K 线频率编码

|  编码 |  周期  | Mootdx 关键字 | 用途   |
| :-: | :--: | :--------: | ---- |
|  0  |  5 分 |    `5m`    | 高频   |
|  1  | 15 分 |    `15m`   | 高频   |
|  2  | 30 分 |    `30m`   | 高频   |
|  3  | 60 分 |    `1h`    | 波段   |
|  4  |  日线  |    `day`   | ★ 常用 |
|  5  |  周线  |   `week`   | 中长线  |
|  6  |  月线  |    `mon`   | 中长线  |
|  7  |  1 分 |    `1m`    | Tick |
|  8  |  1 分 |    `1m`    | Tick |
|  9  |  日线  |    `day`   | 备用   |
|  10 |  季线  |   `3mon`   | 长周期  |
|  11 |  年线  |   `year`   | 长周期  |

各数据源对频率编码的支持范围：

| 数据源 | 支持编码 | 说明 |
| :--- | :--- | :--- |
| `sina` | `4`、`9` | 仅日线，其他编码会明确报错；受 JS 引擎限制不能多线程。 |
| `tx` | `4`、`9` | 仅日线，其他编码会明确报错；支持多线程，速度快。 |
| `baostock` | `0~6`、`9` | 5m/15m/30m/1h/日/周/月，成交量自动从股换算为手。 |
| `efinance` | `0~6`、`9` | 5m/15m/30m/1h/日/周/月，底层为东方财富接口。 |
| `akshare` / `tushare` | `4`、`9` | 实际按日线抓取；其他编码会被忽略。 |
| `mootdx` | `0~11` | 支持全部编码，但未复权且当前环境实测不可用。 |

> `7`、`8`（1 分）与 `10`、`11`（季线/年线）仅 Mootdx 支持；如需使用这些周期，请先确认 Mootdx 行情服务可用。

#### 输出 CSV 字段

每个 CSV 固定 8 列，列顺序与单位如下：

| 列 | 含义 | 单位 | 备注 |
| :--- | :--- | :--- | :--- |
| `date` | 交易日 | — | `YYYY-MM-DD` |
| `open` | 开盘价 | 元 | 前复权（`qfq`） |
| `close` | 收盘价 | 元 | 前复权 |
| `high` | 最高价 | 元 | 前复权 |
| `low` | 最低价 | 元 | 前复权 |
| `volume` | 成交量 | 手 | 1 手 = 100 股；新浪/Baostock 原始为股，已除以 100 |
| `amount` | 成交额 | 元 | Tushare 原始为千元，已乘以 1000 |
| `turnover` | 换手率 | % | 新浪 / 腾讯原始为小数，已乘以 100 |

各数据源字段支持情况：

| 数据源 | `amount` | `turnover` | 说明 |
| :--- | :--- | :--- | :--- |
| `sina` | ✅ | ✅ | 换手率由新浪直接提供（成交量/流通股本） |
| `tx` | ✅ | ✅ | 腾讯原生字段；精度略低，金额与 Baostock 差 <50 元 |
| `baostock` | ✅ | ✅ 日/周/月线 | 分钟线无 `turn` 字段，`turnover` 为空 |
| `akshare` / `efinance` | ✅ | ✅ | 东财原生字段 |
| `tushare` | ✅ | ⚠️ 需权限 | 依赖 `daily_basic` 接口，无权限时该列为空 |
| `mootdx` | ❌ | ❌ | 通达信协议仅提供 OHLCV，两列均为空 |

> 若用旧版本脚本生成过 6 列 CSV，新增列不会自动回补，需要删除旧文件后重新下载。

### `select_stock.py`

| 参数           | 默认值              | 说明            |
| ------------ | ---------------- | ------------- |
| `--data-dir` | `./data`         | CSV 行情目录      |
| `--config`   | `./configs.json` | Selector 配置文件 |
| `--date`     | 最新交易日            | 选股日期          |
| `--tickers`  | `all`            | 股票池（逗号分隔列表）   |
| `--json-out` | 无                | 将选股结果写入指定 JSON 文件，供下游脚本消费 |

执行 `python select_stock.py --help` 获取更多高级参数与解释。

### 每日定时流水线（`daily_pipeline.py`）

把「抓行情 → 选股 → LLM 分析 → 推送」串成一条每日自动任务，默认工作日 16:30 由 macOS launchd 触发：

```bash
# 完整执行（抓取增量行情 + 选股 + 调 daily_stock_analysis 做 LLM 分析并推送）
python daily_pipeline.py

# 只跑到选股为止，不调用 LLM
python daily_pipeline.py --skip-fetch --dry-run

# 非交易日强制执行一次
python daily_pipeline.py --force

# 透传 daily_stock_analysis 的参数（不推送 / 跳过大盘复盘 / 绕过其交易日检查）
python daily_pipeline.py --dsa-args "--no-notify --no-market-review --force-run"
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--limit` | `25` | 多战法命中去重后，送去 LLM 分析的标的数量上限 |
| `--skip-fetch` | 关闭 | 跳过行情抓取，直接用现有 CSV 选股 |
| `--dry-run` | 关闭 | 只跑到选股为止，不调用 LLM |
| `--force` | 关闭 | 非交易日也强制执行 |
| `--date` | 数据最新日 | 选股基准日 `YYYY-MM-DD` |
| `--datasource` | `tx` | 传给 `fetch_kline.py` 的数据源 |
| `--workers` | `15` | `fetch_kline.py` 并发线程数 |
| `--dsa-root` | `$DSA_ROOT` 或默认路径 | `daily_stock_analysis` 仓库路径 |
| `--dsa-args` | 空 | 透传给 `daily_stock_analysis/main.py` 的附加参数 |

脚本使用两个独立 conda 环境的解释器：`StockTradebyZ` 用 `stock` 环境、`daily_stock_analysis` 用 `dsa` 环境，可通过 `STOCK_PYTHON` / `DSA_PYTHON` 环境变量覆盖。多战法命中按命中数降序排序，同分按代码升序，保证结果稳定可复现。

**安装 launchd 定时任务（macOS）**

```bash
cp com.stocktradebyz.daily-pipeline.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.stocktradebyz.daily-pipeline.plist
launchctl print gui/$(id -u)/com.stocktradebyz.daily-pipeline   # 查看状态
launchctl bootout gui/$(id -u)/com.stocktradebyz.daily-pipeline # 卸载
```

运行日志见 `daily_pipeline.log` 与 `logs/daily_pipeline.launchd.log`。

### 内置策略参数

以下参数均来自 **`configs.json`**，可根据个人喜好自由调整。

#### 1. BBIKDJSelector（少妇战法）

| 参数                | 预设值    | 说明                                                  |
| ----------------- | ------ | --------------------------------------------------- |
| `j_threshold`     | `1`    | 当日 **J** 值必须 *小于* 该阈值                               |
| `bbi_min_window`  | `20`   | 检测 BBI 上升的最短窗口（交易日）                                 |
| `max_window`      | `60`   | 参与检测的最大窗口（交易日）                                      |
| `price_range_pct` | `0.5`  | 最近 *max\_window* 根 K 线内，收盘价最大波动（`high/low−1`）不得超过此值 |
| `bbi_q_threshold` | `0.1`  | 允许 BBI 一阶差分为负的分位阈值（回撤容忍度）                           |
| `j_q_threshold`   | `0.10` | 当日 **J** 值需 *不高于* 最近窗口内该分位数                         |
| `vol_mean_window` | `20`   | 计算成交量均值的窗口（交易日）                                      |
| `vol_less_days`   | `3`    | 要求连续多少天成交量小于均值                                         |
| `enable_vol_filter` | `true` | 是否开启成交量过滤条件                                          |

#### 2. PeakKDJSelector（填坑战法）

| 参数               | 预设值    | 说明                                                          |
| ---------------- | ------ | ----------------------------------------------------------- |
| `j_threshold`    | `10`   | 当日 **J** 值必须 *小于* 该阈值                                       |
| `max_window`     | `100`  | 参与检测的最大窗口（交易日）                                              |
| `fluc_threshold` | `0.03` | 当日收盘价与坑口的最大允许波动率                                            |
| `gap_threshold`  | `0.2`  | 要求坑口高于区间最低收盘价的幅度（`oc_prev > min_close × (1+gap_threshold)`） |
| `j_q_threshold`  | `0.10` | 当日 **J** 值需 *不高于* 最近窗口内该分位数                                 |

#### 3. BBIShortLongSelector（补票战法）

| 参数                | 预设值   | 说明                      |
| ----------------- | ----- | ----------------------- |
| `n_short`         | `3`   | 计算短周期 **RSV** 的窗口（交易日）  |
| `n_long`          | `21`  | 计算长周期 **RSV** 的窗口（交易日）  |
| `m`               | `3`   | 最近 *m* 天满足短 RSV 条件的判别窗口 |
| `bbi_min_window`  | `2`   | 检测 BBI 上升的最短窗口（交易日）     |
| `max_window`      | `60`  | 参与检测的最大窗口（交易日）          |
| `bbi_q_threshold` | `0.2` | 允许 BBI 一阶差分为负的分位阈值      |

#### 4. BreakoutVolumeKDJSelector（TePu 战法）

| 参数                 | 预设值      | 说明                                                  |
| ------------------ | -------- | --------------------------------------------------- |
| `j_threshold`      | `1`      | 当日 **J** 值必须 *小于* 该阈值                               |
| `j_q_threshold`    | `0.10`   | 当日 **J** 值需 *不高于* 最近窗口内该分位数                         |
| `up_threshold`     | `3.0`    | 单日涨幅不低于该百分比，视为“突破”                                  |
| `volume_threshold` | `0.6667` | 放量日成交量需 **≥ 1/(1−volume\_threshold)** 倍于窗口内其他任意日    |
| `offset`           | `15`     | 向前回溯的突破判定窗口（交易日）                                    |
| `max_window`       | `60`     | 参与检测的最大窗口（交易日）                                      |
| `price_range_pct`  | `0.5`    | 最近 *max\_window* 根 K 线内，收盘价最大波动不得超过此值（`high/low−1`） |

---

## 机器学习选股（ML 流水线）

> **这是一条与「战法选股」并列的独立思路。** 前面的 `select_stock.py` 是基于人工规则的硬条件筛选（J 值小于多少、BBI 是否上升……），本节的 ML 流水线则是让模型自己从历史数据里学习「什么样的量价形态在 5 天后更容易跑赢市场」。
>
> 两条线互不影响：战法选股照常跑，ML 选股是额外的一路信号。

### 整体流程

```
data/*.csv  (8列原始行情)
     │
     ▼  features.py        构建特征面板（清洗 + 70 列衍生特征 + 截面上分位）
panel/year=YYYY/part.parquet
     │
     ▼  train_baseline.py  LightGBM 训练（截面排序回归）
runs/<name>/model.txt + metrics.json
     │
     ├──▶ predict.py       对最新一日截面打分 → pred/pred_YYYYMMDD.csv
     │
     └──▶ backtest.py      历史组合回测 → backtest/report.html
```

四个脚本的分工：

| 脚本 | 作用 | 输入 | 输出 | 是否需要重跑 |
| :--- | :--- | :--- | :--- | :--- |
| `features.py` | 特征工程 | `data/*.csv` | `panel/` 分区 parquet + `meta.json` | 每日更新数据后跑一次 |
| `train_baseline.py` | 训练模型 | `panel/` | `runs/<name>/model.txt`、`metrics.json` | 低频（季度/半年） |
| `predict.py` | 每日打分选股 | `panel/`、`model.txt` | `pred/pred_*.csv`、`top_*.csv` | **每天跑** |
| `backtest.py` | 组合回测验证 | `panel/`、`model.txt` | `backtest/` 报告与净值 | 换模型或改成本假设时跑 |

---

### 1. `features.py` — 特征工程

**作用**：把 1834 个 CSV 汇总成一张「长表」（每行 = 一只股票一个交易日），并计算模型可用的特征。

**它对 `data/` 目录是只读的**：启动时记录所有 CSV 的 `mtime`，结束时复核；若发现任何源文件被改动会直接报错退出。同时校验输出目录不能与 `data/` 重叠。

```bash
python features.py --data-dir ./data --out ./panel
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--data-dir` | `./data` | CSV 行情目录（只读） |
| `--out` | `./panel` | 输出目录，不能与 `data-dir` 重叠 |
| `--start` / `--end` | 无 | 日期范围 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--min-rows` | `250` | 单只股票有效 bar 少于该值则剔除（次新股） |
| `--max-gap-days` | `10` | 相邻有效 bar 跨度超此天数视为长期停牌，剔除该行 |
| `--train-end` / `--valid-end` | `2024-01-01` / `2025-01-01` | train / valid / test 切分点 |
| `--format` | `parquet` | `parquet` 或 `csv`（无 pyarrow 时自动回退 `csv.gz`） |

**输出**：

- `panel/year=2019/part.parquet` … `panel/year=2026/part.parquet`：按年分区的训练面板（实测 3,146,856 行 × 70 列，2019-04-02 ~ 2026-11-27，1804 只股票）
- `panel/latest.parquet`：**最新一个交易日的推理输入**（无标签列；实测 2026-12-04，1778 只股票）
- `panel/meta.json`：字段清单、特征列表、切分统计、缺失率等元信息

**内置的数据清洗**（全部在内存中完成，不写回源文件）：

| 处理 | 原因 |
| :--- | :--- |
| 剔除前复权价为负的股票（9 只：600809、601088、601126、601225、601666、601699、601717、601919、605117） | 601225 的 `close` 在 2019 年是 **−1.32**，用 `pct_change` 会算出 **800%** 的假收益 |
| 停牌行标记 `bar_ok=0`，`ret_*` 置 NaN | 停牌日 `ret=0` 是假信号，会污染标签 |
| `gap_days > 10` 的行剔除 | 停牌复牌跳空（如 000670 停牌 589 天后复牌 +488%） |
| `log_mktcap = log(amount*100/turnover)` | **不用** `float_shares*close`：后者受前复权影响，2019 年市值被低估 14.75%，会形成单调时间趋势 |
| `cv_dt = close/vwap-1` 再减去 60 日滚动中位数 | `close` 是前复权价、`vwap` 是原始均价，两者不同源；原始 `close/vwap` 有 47% 样本偏离超 5% |

**特征分四组**（`train_baseline.py --groups` 可选）：

| 组名 | 数量 | 特征 | 说明 |
| :--- | :-: | :--- | :--- |
| `base` | 12 | `ret_5_r` `std_20_r` `amp_20_r` `vr_5_r` `turnover_ma20_r` `bias_20_r` `pos_in_range_60_r` `cv_dt_r` `log_mktcap_r` `close_pos` `ret_20` `vr_20` | **默认只用这一组**，实测效果最好 |
| `selector` | 6 | `kdj_k_r` `kdj_j_r` `bbi_bias_r` `bbi_slope_5_r` `rsv_21_r` `dif_norm_r` | 复用 `Selector.py` 的 KDJ/BBI/RSV/MACD，做截面 rank |
| `event` | 9 | `ev_j_low` `ev_j_quantile` `ev_dif_pos` `ev_bbi_up` `ev_vol_shrink` `ev_price_range` `ev_bbi_kdj` `ev_breakout` `ev_rsv_sl` | 把战法触发条件转成 0/1 事件，见 `selector_events.py` |
| `market` | 2 | `market_ret` `market_breadth` | **默认排除**：同一天对所有股票取值相同，对截面排序无信息量 |

> 所有 `*_r` 特征都是 `groupby(date).rank(pct=True)`，即「当日全市场分位（0~1）」。这一步必须在全截面上做，不能在单只股票上算。

---

### 2. `train_baseline.py` — 训练模型

**作用**：用 LightGBM 训练一个「预测未来 5 日收益截面排名」的回归模型。

```bash
# 默认（推荐）：12 个基础量价特征
python train_baseline.py --panel ./panel --out ./runs/ev_base

# 加入技术指标 / 战法事件做对比实验
python train_baseline.py --out ./runs/base_selector --groups base,selector
python train_baseline.py --out ./runs/base_event   --groups base,event
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--panel` | `./panel` | 特征工程输出目录 |
| `--out` | `./runs/baseline` | 模型与指标输出目录 |
| `--groups` | `base` | 特征组：`base` / `selector` / `event` / `market`，逗号分隔 |
| `--keep-market` | 关闭 | 保留两个日内恒定特征（默认排除） |
| `--seed` | `42` | 随机种子 |
| `--rounds` | `3000` | 最大迭代轮数（早停 150 轮） |

**数据切分**（严格按时间，禁止随机 shuffle）：

| 段 | 区间 | 用途 | 实测行数 |
| :--- | :--- | :--- | :-: |
| `fit` | 2019-04 ~ 2022-12 | 训练 | 1,479,202 |
| `es` | 2023 全年 | 早停验证 | 411,869 |
| `valid` | 2024 全年 | 验证 | 423,746 |
| `test` | 2025-01 ~ 2026-11 | 测试（只评估一次） | 814,694 |

`fit` 和 `es` 各砍掉最后 5 个交易日（`fwd_ret_5` 需要未来 5 天，否则会与后一段重叠造成泄漏）。

**输出**：

- `runs/<name>/model.txt`：LightGBM 模型文件
- `runs/<name>/metrics.json`：完整指标，包含 `features` 列表、`best_iteration`、各段 RankIC / ICIR / 分组收益、特征重要性、单因子对照

**LightGBM 参数**：

```python
objective="regression", metric="l2"
learning_rate=0.03, num_leaves=63, min_data_in_leaf=500
feature_fraction=0.8, bagging_fraction=0.8, lambda_l2=1.0
```

---

### 3. `predict.py` — 每日选股

**作用**：加载模型，对最新交易日做打分排序，输出选股表。**这是每天要跑的脚本。**

```bash
# 标准流程：先更新数据 → 重建面板 → 预测
python fetch_kline.py --datasource tx --frequency 4 --end today --out ./data
python features.py --data-dir ./data --out ./panel
python predict.py

# 指定历史日期回看 / 加流动性过滤
python predict.py --date 20261127 --top 20
python predict.py --min-turnover 1 --min-mktcap 20
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--panel` | `./panel` | 特征面板目录 |
| `--model` | `./runs/ev_base` | `model.txt` 或其所在目录 |
| `--out` | `./pred` | 输出目录 |
| `--date` | 面板最新日 | 特征基准日 `YYYYMMDD` |
| `--top` | `20` | 额外输出 Top N 清单 |
| `--min-turnover` | `0` | 最小换手率（%）过滤 |
| `--min-mktcap` | `0` | 最小流通市值（亿元）过滤 |
| `--keep-limit` | 关闭 | 保留涨跌停股票（默认剔除，因其次日难以按收盘价成交） |

**输出**：

- `pred/pred_YYYYMMDD.csv`：全量打分表（实测 1724 行 × 34 列）
- `pred/top_YYYYMMDD.csv`：Top N 选股清单

主要列：

| 列 | 含义 |
| :--- | :--- |
| `date` / `code` | 基准日 / 股票代码 |
| `score` | **模型分数**（预测的未来 5 日收益截面分位，0~1，越大越好） |
| `rank` / `pct` | 当日排名 / 分位 |
| `close` / `turnover` / `real_mktcap` / `amount` | 下单参考 |
| `ret_5` `ret_20` `amp_20` `vr_5` `bias_20` | 风格暴露，用于判断是否过度集中 |
| `ev_bbi_kdj` / `ev_breakout` | 战法是否同时命中（仅注释，不参与打分） |

**注意两个实现细节**：

1. **不能直接取每个 CSV 的最后一行。** 不同股票的最后交易日不同（17 只已退市/长期停牌），且 `_r` 特征必须全截面计算。脚本统一取一个 `target_date`。
2. **默认日期取 `part.parquet` 与 `latest.parquet` 的最大值。** 年度分区只保留有标签的行，最近 5 个交易日（`fwd_ret_5` 未落地）只在 `latest.parquet` 中；若只读分区会退回 5 天前。

---

### 4. `backtest.py` — 组合回测

**作用**：把打分信号变成真实的持仓组合，计算净值曲线、分档收益、半年度胜率，并生成 HTML 报告。

```bash
python backtest.py --top 20 --start 2024-01-01
python backtest.py --top 20 --commission 0.0003 --slippage 0.001   # 自定义成本
```

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--top` | `20` | 每日持仓数量 |
| `--start` | `2024-01-01` | 回测起始日 |
| `--commission` | `0.00025` | 单边佣金率 |
| `--stamp` | `0.001` | 印花税（仅卖出） |
| `--slippage` | `0.0005` | 单边滑点 |

**交易假设**（比通常的回测更严格）：

| 项 | 假设 |
| :--- | :--- |
| 信号时点 | T 日收盘后打分 |
| 建仓 | **T+1 开盘价买入**（不用 T 日收盘价，那时还不知道信号） |
| 卖出 | 建仓后第 5 个交易日的开盘价 |
| 成本 | 买 0.075%（佣金 0.025% + 滑点 0.05%）；卖 0.175%（佣金 + 印花税 0.1% + 滑点） |
| 停牌 | 面板只含可交易日，`shift` 自动跳到下一个可交易日，卖出顺延 |
| 涨跌停 | 建仓日涨跌停的股票剔除（无法成交） |
| 滚动 | 交易日按 5 天错开成 5 个不重叠批次，净值对齐后取平均 = 「每天投 1/5 仓位、持有 5 天」 |

**输出**：

| 文件 | 内容 |
| :--- | :--- |
| `backtest/report.html` | 可视化报告（净值曲线、回撤、分档表、半年度胜率），自包含可直接打开 |
| `backtest/daily_nav.csv` | 日频净值与回撤 |
| `backtest/decile.csv` | 分数 10 分档的毛收益 / 净收益 / 胜率 |
| `backtest/halfyear.csv` | 半年度收益、胜率、超额 |
| `backtest/summary.json` | 汇总指标 |

---

### 模型原理

**一句话**：模型学的是「哪只股票未来 5 天会跑赢市场」，而不是「明天涨还是跌」。

**1. 标签（y）**

训练标签 `y_rank` = 每只股票当天在全市场中的**未来 5 日收益排名分位**（0~1）。这样做的原因：

- A 股日频预测本质是**截面排序问题**，比预测绝对涨跌幅更稳定
- 分位数天然消除牛熊市整体涨跌的影响

**2. 特征（X）**

12 个基础量价因子，全部做过截面 rank。按 gain 的重要性排序：

| 特征 | 含义 | gain 占比 |
| :--- | :--- | :-: |
| `turnover_ma20_r` | 20 日平均换手率分位 | 19.3% |
| `vr_20` | 20 日量比 | 11.7% |
| `ret_20` | 20 日涨跌幅 | 11.0% |
| `log_mktcap_r` | 流通市值分位 | 10.0% |
| `amp_20_r` | 20 日振幅分位 | 7.9% |

**3. 算法（LightGBM 回归树）**

151 棵决策树（早停得到），学习率 0.03：

```
score = 基准分 + 0.03 × (151 棵树的叶子值之和)
```

每棵树就是一串 if-else 判断。例如 603376 在第 0 棵树里的真实路径：

```
turnover_ma20_r = 0.6873  >  0.8073  → 走左
  turnover_ma20_r = 0.6873  >  0.9691  → 走左
    vr_20         = 0.8313  >  0.6322  → 走右
      ...
        到达叶子 → 输出 0.494472
```

树模型擅长捕捉「换手率低 + 振幅小 + 近期跌得多」这类交互组合，不需要人工设计规则。

---

### 实测效果与风险

以下全部是在本仓库数据上跑出的真实结果，不是示例数字。

**验证集与测试集指标**（默认 12 特征模型）：

| 指标 | valid (2024) | test (2025-01 ~ 2026-11) |
| :--- | :-: | :-: |
| RankIC 均值 | 0.0744 | **0.0906** |
| ICIR | 0.507 | 0.562 |
| IC t 值 | 7.87 | 12.05 |
| IC > 0 占比 | 72.6% | 70.9% |
| Top 10% 未来 5 日收益 | +0.44% | +0.67% |

**分数分档**（test 段，扣费后）—— 严格单调，说明打分有效：

| 档 | 分数区间 | 净收益均值 | 净胜率 |
| :-: | :--- | :-: | :-: |
| D1（最差） | 0.2766~0.4678 | −0.718% | 40.7% |
| D5 | 0.4993~0.5046 | −0.064% | 45.1% |
| D10（最好） | 0.5323~0.6172 | **+0.444%** | **49.1%** |

**组合回测**（Top20，2024-01 ~ 2026-11，已扣成本）：

| 指标 | 数值 |
| :--- | :-: |
| 累计净值 | 1.920 |
| 年化收益 | 25.7% |
| 最大回撤 | **−21.8%** |
| 单期（5日）净收益均值 | +0.529% |
| 单期胜率 | 57.8% |

**⚠ 必须知道的四个风险**：

1. **信号主要来自尾部。** D2~D9 扣费后收益全部接近 0 或为负，只有 D10 明显为正。所以必须取 **Top 少数**，取「中上游」没有意义。
2. **模型有强小市值偏好。** Top20 中位流通市值 50 亿，全样本 116 亿；预测分与 `log_mktcap_r` 的相关系数为 −0.366。2024 年初小盘股流动性危机中这类策略集体失效。
3. **胜率随时间极不稳定。** 半年度组合胜率在 45.3% ~ 60.0% 之间波动；2024H1 与 2026H1 都接近 50%（等于抛硬币）。真正衡量模型能力的是**超额胜率 59.9%**，不是绝对胜率。
4. **未计冲击成本。** Top20 中部分标的日换手率不足 1%（如 002102 仅 0.41%），大资金实际建仓会有额外滑点。

**推荐用法**：每日取 Top20 等权、持有 5 个交易日、分 5 批滚动建仓。**不要只买 1~2 只** —— 单票上涨概率 56.4%，接近随机；分散到 20 只才有 66% 的组合胜率。

**关于技术指标与战法事件的实验结果**：

| 特征组 | 特征数 | valid IC | test IC | 结论 |
| :--- | :-: | :-: | :-: | :--- |
| `base` | 12 | 0.0744 | 0.0906 | **推荐** |
| `base,selector` | 18 | 0.0700 | 0.0937 | IC 变化不显著（配对检验 p>0.05） |
| `base,event` | 21 | 0.0753 | 0.0909 | ΔIC 仅 +0.0009/+0.0002，不显著 |
| `event`（仅事件） | 9 | 0.0273 | 0.0344 | 单独使用效果很弱 |

技术指标（KDJ/BBI/RSV/MACD）与战法触发条件（`ev_*`）**都没有带来可信的增量 IC**。原因：树的输入已经包含 `kdj_j_r`、`bbi_bias_r` 等连续值，把连续特征离散成 0/1 等于主动损失信息。这两组特征保留在代码里，主要用于与战法口径对齐和做对照实验。



```
.
├── appendix.json            # 附加股票池
├── configs.json             # Selector 配置
├── daily_pipeline.py        # 每日流水线编排（抓取 → 选股 → LLM 分析推送）
├── com.stocktradebyz.daily-pipeline.plist  # launchd 定时任务配置
├── fetch_kline.py           # 行情抓取脚本
├── select_stock.py          # 批量选股脚本（战法）
├── Selector.py              # 战法策略实现
├── VolumeBreakoutSelector.py # 放量突破选股器
├── data/                    # CSV 数据输出目录（特征工程只读）
│
│   ── 以下为机器学习选股流水线 ──
├── features.py              # ① 特征工程：data/*.csv → panel/
├── selector_events.py       #    战法条件向量化（被 features.py 调用）
├── validate_events.py       #    校验事件特征与原版 Selector 的一致率
├── train_baseline.py        # ② 训练 LightGBM 模型 → runs/
├── predict.py               # ③ 每日打分选股 → pred/
├── backtest.py              # ④ 组合回测 → backtest/
├── panel/                   # 特征面板（year=YYYY/part.parquet + latest.parquet）
├── runs/                    # 训练产物（model.txt + metrics.json）
├── pred/                    # 预测结果（pred_*.csv / top_*.csv）
├── backtest/                # 回测报告（report.html + 净值/分档/半年度）
│
├── fetch.log                # 抓取日志
├── daily_pipeline.log       # 流水线日志
└── select_results.log       # 选股日志
```

---

## 免责声明

* 本仓库仅供学习与技术研究之用，**不构成任何投资建议**。股市有风险，入市需审慎。
* 致谢 **@Zettaranc** 在 Bilibili 的无私分享：[https://b23.tv/JxIOaNE](https://b23.tv/JxIOaNE)
