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
* [项目结构](#项目结构)
* [免责声明](#免责声明)

---

## 项目简介

| 名称                    | 功能简介                                                                                                             |
| --------------------- | ---------------------------------------------------------------------------------------------------------------- |
| **`fetch_kline.py`**  | *按市值筛选* A 股股票，并抓取其**历史 K 线**保存为 CSV。支持 **腾讯（tx）/ Sina / Baostock / AkShare / Tushare / efinance / Mootdx** 七大数据源，自动增量更新、多线程下载。其中 **腾讯源实测速度最快且支持高并发**（15 线程下全量主板约 1~2 分钟）。市值快照可通过 `--mktcap-source` 选择，每次运行实时拉取。 |
| **`select_stock.py`** | 读取本地 CSV 行情，依据 `configs.json` 中的 **Selector** 定义批量选股，结果输出到 `select_results.log` 与控制台。                            |

内置策略（见 `Selector.py`）：

* **BBIKDJSelector**（少妇战法）
* **PeakKDJSelector**（填坑战法）
* **BBIShortLongSelector**（补票战法）
* **BreakoutVolumeKDJSelector**（TePu 战法）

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

执行 `python select_stock.py --help` 获取更多高级参数与解释。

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

## 项目结构

```
.
├── appendix.json            # 附加股票池
├── configs.json             # Selector 配置
├── fetch_kline.py           # 行情抓取脚本
├── select_stock.py          # 批量选股脚本
├── Selector.py              # 策略实现
├── data/                    # CSV 数据输出目录
├── fetch.log                # 抓取日志
└── select_results.log       # 选股日志
```

---

## 免责声明

* 本仓库仅供学习与技术研究之用，**不构成任何投资建议**。股市有风险，入市需审慎。
* 致谢 **@Zettaranc** 在 Bilibili 的无私分享：[https://b23.tv/JxIOaNE](https://b23.tv/JxIOaNE)
