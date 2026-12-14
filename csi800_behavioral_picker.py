# -*- coding: utf-8 -*-
# ============================================================================
# csi800_behavioral_picker.py
# 基于行为金融学的 AI 量化选股方法 -- 中证800 多因子日频 Top10 策略
# 方法论依据: 陆蓉《行为金融学》"异象因子四步检验与构建法"
# 工程流水线(漏斗式两段法):
#   第一段 粗筛(全池800只, 轻因子): 取数->过滤->算因子->预处理->加权->Top10   (快/不封IP)
#   第二段 精筛(仅Top10只, 重数据): 财务三表算ACC + 朴素盈利惊喜 + 行业定位分位 (数据量小/封IP风险低)
#   -> 进出指令 -> 推送与落库
# 本脚本仅供研究/教学参考, 不构成任何投资建议, 严禁对接券商自动下单。
# ============================================================================

import os
import time
import random
import json
from datetime import datetime

import numpy as np
import pandas as pd
import akshare as ak
import requests

# ============================ 全局配置 ============================
WECHAT_WEBHOOK_URL = os.environ.get("WECHAT_WEBHOOK_URL")

TOP_N = 10            # 选出前 N 只
SLEEP_MIN, SLEEP_MAX = 1.0, 2.5   # 第一段每只股票抓取后的随机休眠秒数(防封)
RETRY_TIMES = 3       # 单只股票失败重试次数
HIST_MIN_BARS = 120   # 历史数据最少交易日(过滤上市不满120交易日的次新)

# ---- 第一段(全池打分)数据源能力开关: 重数据不参与800只排序, 默认关闭 ----
# (ACC/SUE/行业中性化改到第二段只对Top10做质检, 见下方 ENABLE_DEEP_CHECK)
USE_FINANCIAL = False         # True=在全池打分里抓ACC(不建议, 会触发东财限流)
USE_SURPRISE = False          # True=在全池打分里抓SUE(不建议)
USE_INDUSTRY_NEUTRAL = False  # True=在全池做行业哑变量中性化(不建议)

# ---- 第二段(仅Top10精筛)开关: 默认开启, 只抓10只, 数据量小且稳 ----
ENABLE_DEEP_CHECK = True           # True=对入围Top10做"财务体检"(ACC/盈利惊喜/行业分位)
DEEP_SLEEP_MIN, DEEP_SLEEP_MAX = 1.5, 3.0   # 第二段每只抓取后随机休眠(防封)
ACC_WARN_TH = 0.08               # 应计占资产比>此值判"盈余质量弱"预警(经验阈值,可调)

# ============================ 因子权重(方法文档第四节先验)============================
# 综合得分 Score = sum(w_i * Z_i)。缺失/关闭的因子不进入, 剩余权重自动归一化。
WEIGHTS = {
    "VP":   0.20,   # 价值: BP=1/PB, 做多低PB
    "LR":   0.18,   # 长期反转: 过去约18个月收益取相反数, 做多输家
    "MOM":  0.14,   # 短期动量: 过去6个月收益, 做多赢家
    "ACC":  0.16,   # 应计异象: 应计越低越好(全池打分默认关, 改第二段质检)
    "SUE":  0.16,   # 盈余公告后漂移: 未预期利好越大越好(全池默认关)
    "TURN": 0.12,   # 换手率: 区间换手率均值, 越低越好
    "SIZE": 0.00,   # 规模: 默认中性化置零
    "LIM":  0.00,   # 涨停敢死队: 仅作辅助观察信号, 不持仓
}

# ============================ 工具函数 ============================
def safe_sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))

def with_retry(fn, desc, *args, **kwargs):
    """通用重试包装: 失败重试 RETRY_TIMES 次, 每次间隔递增, 全失败返回 None。"""
    last_err = None
    for attempt in range(RETRY_TIMES):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            if attempt < RETRY_TIMES - 1:
                time.sleep(3 + attempt * 3)
    print("  [WARN] %s 连续%d次失败: %s" % (desc, RETRY_TIMES, last_err))
    return None

# -------------------- 第4步预处理: MAD去极值 / 方向统一 / zscore / 中性化 --------------------
def mad_clip(s, n_sig=3.0):
    """中位数 +/- n_sig*1.4826*MAD 之外截断(文档: MAD法去极值)。"""
    s = pd.to_numeric(s, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return s
    scale = 1.4826 * mad
    lo, hi = med - n_sig * scale, med + n_sig * scale
    return s.clip(lo, hi)

def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    mu, sd = s.mean(), s.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sd

def neutralize(factor, ln_cap, industry=None):
    """对 ln(市值) 做横截面 OLS 取残差; 可选叠加行业哑变量(文档: 行业与市值中性化)。"""
    y = pd.to_numeric(factor, errors="coerce")
    mask = np.isfinite(y) & np.isfinite(ln_cap)
    if mask.sum() < 20:
        return pd.Series(np.nan, index=factor.index)
    X = [np.ones(mask.sum()), ln_cap[mask].values]
    if USE_INDUSTRY_NEUTRAL and industry is not None:
        ind = pd.Series(industry)[mask]
        dummies = pd.get_dummies(ind, drop_first=True)
        if dummies.shape[1] > 0:
            X.extend([dummies[c].values.astype(float) for c in dummies.columns])
    X = np.vstack(X).T
    beta, *_ = np.linalg.lstsq(X, y[mask].values, rcond=None)
    resid = y.copy().astype(float)
    resid[:] = np.nan
    resid[mask] = y[mask].values - X @ beta
    return resid

# ============================ 第1步: 取数 ============================
def get_csi800_constituents():
    """获取中证800(000906)最新成分股 [代码,名称]。"""
    print("[1/8] 获取中证800成分股列表...")
    df = with_retry(ak.index_stock_cons_csindex, "成分股", symbol="000906")
    if df is None or "成分券代码" not in df.columns:
        return []
    df = df[["成分券代码", "成分券名称"]].dropna()
    df["成分券代码"] = df["成分券代码"].astype(str).str.zfill(6)
    out = df.values.tolist()
    print("      -> 成分股 %d 只" % len(out))
    return out

def get_market_snapshot():
    """一次性拉全市场快照(东财), 提供 PB/PE/换手率/总市值/流通市值/涨跌幅/最高最低。
    返回 (snap, has_quote)。has_quote=True 表示含最新价/高低, 可做停牌与一字板过滤。
    取不到时返回 (None, True), 由调用方降级乐咕。"""
    print("[1/8] 获取全市场实时快照(东财)...")
    df = with_retry(ak.stock_zh_a_spot_em, "全市场快照")
    if df is None or len(df) == 0:
        return None, True
    keep = {}
    colmap = {
        "代码": "code", "名称": "name", "最新价": "last",
        "涨跌幅": "pct_chg", "最高": "high", "最低": "low",
        "市净率": "pb", "市盈率-动态": "pe_dyn",
        "换手率": "turnover_d", "总市值": "total_mv", "流通市值": "float_mv",
    }
    for src, dst in colmap.items():
        keep[dst] = df[src] if src in df.columns else pd.Series([np.nan] * len(df))
    snap = pd.DataFrame(keep)
    snap["code"] = snap["code"].astype(str).str.zfill(6)
    snap = snap.drop_duplicates("code").set_index("code")
    print("      -> 东财快照覆盖 %d 只" % len(snap))
    return snap, True


def get_snapshot_by_indicator(cons):
    """东财快照被限流时的兜底: 逐只取乐咕(stock_a_indicator_lg)估值+市值。
    乐咕为独立域名, 限流远比东财 push2 宽松。不含最新价/涨跌停(无法判停牌/一字板)。
    换手率因子仍从新浪 daily 取, 不受影响。返回 (snap, False) 或 (None, False)。"""
    print("[1/8] 东财快照失败, 降级乐咕逐只取估值(较慢但稳)...")
    recs = []
    total = len(cons)
    for i, (code, name) in enumerate(cons):
        df = with_retry(ak.stock_a_indicator_lg, "乐咕估值" + code, symbol=code)
        if df is not None and len(df) > 0 and "pb" in df.columns:
            r = df.iloc[-1]
            pe = pd.to_numeric(r.get("pe_ttm"), errors="coerce")
            if not np.isfinite(pe):
                pe = pd.to_numeric(r.get("pe"), errors="coerce")
            tmv = pd.to_numeric(r.get("total_mv"), errors="coerce")  # 单位:万元,仅用于中性化,不影响打分排序
            recs.append({
                "code": code, "name": name,
                "last": np.nan, "pct_chg": np.nan, "high": np.nan, "low": np.nan,
                "pb": pd.to_numeric(r.get("pb"), errors="coerce"),
                "pe_dyn": pe, "turnover_d": np.nan,
                "total_mv": tmv, "float_mv": tmv,   # 无流通市值,用总市值替代(仅中性化用,影响极小)
            })
        if (i + 1) % 50 == 0:
            print("      乐咕进度 %d/%d" % (i + 1, total))
        time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))
    if len(recs) < 50:
        return None, False
    snap = pd.DataFrame(recs).drop_duplicates("code").set_index("code")
    print("      -> 乐咕估值覆盖 %d 只" % len(snap))
    return snap, False

# ============================ 第2步: 过滤 ============================
def filter_pool(constituents, snap, has_quote=True):
    """文档过滤: 停牌 / ST / 一字涨跌停受限 / 关键数据缺失 (次新在算因子处判定)。
    has_quote=False(乐咕兜底快照, 无最新价列)时, 跳过停牌与一字板判定, 仅做 ST 与估值缺失过滤。"""
    print("[2/8] 过滤停牌/ST/一字涨跌停/数据缺失...")
    valid = []
    for code, name in constituents:
        if code not in snap.index:
            continue
        row = snap.loc[code]
        nm = str(row["name"])
        if "ST" in nm.upper() or "退" in nm:           # ST / 退市风险警示
            continue
        if has_quote:
            last = pd.to_numeric(row["last"], errors="coerce")
            if not np.isfinite(last):                       # 停牌(无最新价)
                continue
            hi, lo = pd.to_numeric(row["high"], errors="coerce"), pd.to_numeric(row["low"], errors="coerce")
            # 一字涨停(无法买入)近似: 最高=最低=最新价 且 涨幅接近涨停
            if (np.isfinite(hi) and np.isfinite(lo) and hi == lo == last
                    and pd.to_numeric(row["pct_chg"], errors="coerce") >= 9.8):
                continue
        if not np.isfinite(pd.to_numeric(row["pb"], errors="coerce")) or \
           not np.isfinite(pd.to_numeric(row["float_mv"], errors="coerce")):
            continue
        valid.append((code, name))
    print("      -> 有效股票池 %d 只" % len(valid))
    return valid

# ============================ 第3步: 算因子 ============================
def _sina_symbol(code):
    if code.startswith(("6", "9")):
        return "sh" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    return "sz" + code

def compute_factor_row(code, snap_row):
    """抓取单只股票历史日线, 返回因子原始值 dict; 历史不足返回 None(过滤次新)。"""
    df = with_retry(ak.stock_zh_a_daily, "历史日线" + code, symbol=_sina_symbol(code), adjust="qfq")
    if df is None or "close" not in df.columns or len(df) < HIST_MIN_BARS:
        return None

    close = pd.to_numeric(df["close"], errors="coerce").dropna().values
    n = len(close)
    if n < HIST_MIN_BARS:
        return None

    # 长期反转 LR: 过去约18个月(约378交易日)累计收益, 剔除最近1个月(约21交易日)
    skip = min(21, n - 1)
    back_18 = min(n - 1 - skip, 378)
    lr_start = n - 1 - skip - back_18
    r_18m = close[n - 1 - skip] / close[lr_start] - 1.0 if lr_start >= 0 else np.nan

    # 短期动量 MOM: 过去6个月(约126交易日)累计收益, 剔除最近1个月
    back_6 = min(n - 1 - skip, 126)
    mom_start = n - 1 - skip - back_6
    r_6m = (close[n - 1 - skip] / close[mom_start] - 1.0
            if mom_start >= 0 and close[mom_start] > 0 else np.nan)

    # 换手率 TURN: 近20日换手率均值(优先用 daily 自带 turnover 列, 否则用快照当日换手率)
    turn_val = np.nan
    if "turnover" in df.columns:
        tv = pd.to_numeric(df["turnover"], errors="coerce").dropna().values
        if len(tv) >= 5:
            turn_val = float(np.mean(tv[-20:]))
    if not np.isfinite(turn_val):
        turn_val = pd.to_numeric(snap_row.get("turnover_d"), errors="coerce")

    # 价值 VP: BP = 1/PB(做多低PB); 辅助 EP=1/PE 仅作展示
    pb = pd.to_numeric(snap_row["pb"], errors="coerce")
    pe = pd.to_numeric(snap_row["pe_dyn"], errors="coerce")
    bp = 1.0 / pb if np.isfinite(pb) and pb > 0 else np.nan
    ep = 1.0 / pe if np.isfinite(pe) and pe > 0 else np.nan

    tmv = pd.to_numeric(snap_row["total_mv"], errors="coerce")
    fmv = pd.to_numeric(snap_row["float_mv"], errors="coerce")

    res = {
        "VP": bp, "EP_disp": ep, "PB_disp": pb, "PE_disp": pe,
        "LR": r_18m, "MOM": r_6m, "TURN": turn_val,
        "SIZE": (np.log(tmv) if np.isfinite(tmv) else np.nan),
        "ln_cap": (np.log(fmv) if np.isfinite(fmv) else np.nan),
        "ACC": np.nan, "SUE": np.nan, "industry": np.nan,
    }

    if USE_FINANCIAL:
        acc = _deep_acc(code)
        if acc is not None:
            res["ACC"] = acc
    if USE_SURPRISE:
        sue = _deep_surprise(code)
        if sue is not None:
            res["SUE"] = sue / 100.0   # 朴素惊喜以小数入打分
    return res

# ============================ 第4~6步: 预处理 / 合成 / 排序 ============================
def build_scores(factor_df):
    """方向统一 -> MAD去极值 -> 中性化 -> zscore -> 加权求和 -> 降序Top10。"""
    print("[4/8] 预处理与中性化...")
    ln_cap = factor_df["ln_cap"]
    industry = factor_df["industry"] if USE_INDUSTRY_NEUTRAL else None

    # 方向统一: 使"分值越高=越应买入"
    aligned = pd.DataFrame(index=factor_df.index)
    aligned["VP"] = factor_df["VP"]          # BP越高越好
    aligned["LR"] = -factor_df["LR"]         # 过去跌越多 -> 取相反数 -> 越高越好
    aligned["MOM"] = factor_df["MOM"]        # 过去涨越多越好
    aligned["TURN"] = -factor_df["TURN"]     # 换手越低越好 -> 取相反数
    aligned["SIZE"] = -factor_df["SIZE"]     # 做多小盘则取负
    aligned["ACC"] = -factor_df["ACC"]       # 应计越低越好 -> 取相反数
    aligned["SUE"] = factor_df["SUE"]        # 未预期利好越大越好

    # 仅保留有有效权重且样本充足的因子
    active = [f for f in aligned.columns if WEIGHTS.get(f, 0) > 0 and aligned[f].notna().sum() >= 30]

    Z = pd.DataFrame(index=factor_df.index)
    for f in active:
        s = mad_clip(aligned[f])
        if f != "SIZE":                       # 规模本身即市值, 跳过对市值的中性化
            s = neutralize(s, ln_cap, industry)
        Z[f] = zscore(s)

    # 权重归一化(缺失/关闭因子不占权重)
    wsum = sum(WEIGHTS[f] for f in active)
    if wsum <= 0:
        raise RuntimeError("无可用因子, 检查数据或权重配置")
    score = pd.Series(0.0, index=factor_df.index)
    for f in active:
        score = score + (WEIGHTS[f] / wsum) * Z[f].fillna(Z[f].mean())

    print("      -> 启用因子: %s" % active)
    print("      -> 归一化权重: " + ", ".join("%s:%.3f" % (f, WEIGHTS[f] / wsum) for f in active))

    print("[6/8] 排序取Top10...")
    top = score.sort_values(ascending=False).head(TOP_N)
    return top, score, active

# ============================ 第二段: Top10 财务体检(漏斗精筛) ============================
# 设计动机: 把重数据(财务三表/行业)从"全池800打分"挪到"仅10只质检"。
#   - 好处: 数据量从800骤降到10, 封IP风险几乎归零, 十几秒~1分钟抓完。
#   - 代价: ACC/盈利惊喜/行业 在这里是"二次体检/否决参考", 不再决定谁能进前十。
#           (一只"不便宜但应计异常干净"的票, 第一段就会被刷掉——这是漏斗取舍, 已知并接受。)
def _fin_abstract(code):
    """取财务摘要原始表(供ACC与盈利惊喜复用), 失败返回None。"""
    return with_retry(ak.stock_financial_abstract, "财务摘要" + code, symbol=code)

def _pick_latest(fin, keyword):
    """从财务摘要按指标关键词取最新一期有效数值(列一般按报告期由新到旧排列)。取不到返回None。"""
    if fin is None or getattr(fin, "empty", True):
        return None
    try:
        m = fin[fin["指标"].astype(str).str.contains(keyword, na=False)]
        if m.empty:
            return None
        date_cols = [c for c in fin.columns if c not in ("选项", "指标")]
        row = m.iloc[0]
        for c in date_cols:                       # 从左往右取第一个有效值(=最新一期)
            v = pd.to_numeric(row[c], errors="coerce")
            if np.isfinite(v):
                return float(v)
    except Exception:
        return None
    return None

def _deep_acc(code):
    """应计异象(资产负债表法近似): (净利润 - 经营活动现金流净额) / 总资产。返回None或float(可正可负)。"""
    fin = _fin_abstract(code)
    ni = _pick_latest(fin, "归母净利润")
    if ni is None:
        ni = _pick_latest(fin, "净利润")
    ocf = _pick_latest(fin, "经营活动")
    ta = _pick_latest(fin, "资产总计")
    if ta is None:
        ta = _pick_latest(fin, "总资产")
    if ni is not None and ocf is not None and ta not in (None, 0):
        try:
            return float((ni - ocf) / ta)
        except Exception:
            return None
    return None

def _deep_surprise(code):
    """朴素盈利惊喜(近似, 非标准一致预期SUE): 最近一期归母净利润同比增速(%)。取不到返回None。"""
    fin = _fin_abstract(code)
    for kw in ("归母净利润同比增长", "净利润同比", "归母净利.*同比", "净利润.*同比"):
        yoy = _pick_latest(fin, kw)
        if yoy is not None:
            return float(yoy)
    return None

def _deep_industry(code):
    """个股所属行业名(东财口径), 取不到返回None。"""
    try:
        info = with_retry(ak.stock_individual_info_em, "个股信息" + code, symbol=code)
        if info is None or getattr(info, "empty", True):
            return None
        m = info[info["item"].astype(str) == "行业"]
        if not m.empty:
            return str(m.iloc[0]["value"])
    except Exception:
        return None
    return None

def _industry_percentile(code, industry, metric):
    """该股在所属行业板块成分内该指标的分位(0~1, 越低=在该行业内越便宜)。失败返回None。"""
    if not industry:
        return None
    cons = with_retry(ak.stock_board_industry_cons_em, "行业成分" + industry, symbol=industry)
    if cons is None or getattr(cons, "empty", True) or metric not in cons.columns:
        return None
    try:
        cons = cons.copy()
        cons["code"] = cons["代码"].astype(str).str.zfill(6)
        vals = pd.to_numeric(cons[metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) < 5:
            return None
        mine = pd.to_numeric(cons.loc[cons["code"] == code, metric], errors="coerce").dropna()
        if mine.empty:
            return None
        return float((vals < float(mine.iloc[0])).mean())
    except Exception:
        return None

def second_stage_check(factor_df, top_codes):
    """仅对Top10逐只抓财务+行业做体检, 返回 list[dict]。"""
    print("[7.5/8] 第二段财务体检(仅Top10, 数据量小, 封IP风险低)...")
    out = []
    for code in top_codes:
        name = str(factor_df.loc[code, "name"])
        acc = _deep_acc(code)
        time.sleep(random.uniform(DEEP_SLEEP_MIN, DEEP_SLEEP_MAX))
        surprise = _deep_surprise(code)
        time.sleep(random.uniform(DEEP_SLEEP_MIN, DEEP_SLEEP_MAX))
        industry = _deep_industry(code)
        time.sleep(random.uniform(DEEP_SLEEP_MIN, DEEP_SLEEP_MAX))
        pb_pct = _industry_percentile(code, industry, "市净率") if industry else None
        pe_pct = _industry_percentile(code, industry, "市盈率-动态") if industry else None
        out.append({"code": code, "name": name, "acc": acc, "surprise": surprise,
                    "industry": industry, "pb_pct": pb_pct, "pe_pct": pe_pct})
        print("      体检 %s(%s) acc=%s yoy=%s 行业=%s" % (name, code, acc, surprise, industry))
        time.sleep(random.uniform(DEEP_SLEEP_MIN, DEEP_SLEEP_MAX))
    return out

def format_deep_check(checks):
    """把体检结果拼成推送文本段。"""
    lines = ["===== Top10 财务体检(仅对入围10只精筛) ====="]
    lines.append("说明: ACC越低=盈余质量越好; >%.2f标记预警。" % ACC_WARN_TH)
    lines.append("     净利同比为朴素盈利惊喜(近似), 非券商一致预期SUE。")
    lines.append("     行业分位=该股本指标在同行业内百分位, 越低越便宜(定位参考, 非中性化)。")
    for i, c in enumerate(checks, 1):
        head = "%d. %s(%s)" % (i, c["name"], c["code"])
        if c["industry"]:
            head += " [%s]" % c["industry"]
        lines.append(head)
        # ACC
        if c["acc"] is None:
            acc_txt = "应计ACC:无数据"
        else:
            warn = " ⚠盈余质量弱" if c["acc"] > ACC_WARN_TH else ""
            acc_txt = "应计ACC:%.3f%s" % (c["acc"], warn)
        # 盈利惊喜
        if c["surprise"] is None:
            sur_txt = "净利同比:无数据(近似SUE缺)"
        else:
            sur_txt = "净利同比:%.1f%%(近似惊喜)" % c["surprise"]
        lines.append("   " + acc_txt + " | " + sur_txt)
        # 行业分位
        if c["pb_pct"] is not None:
            pct_txt = "行业内PB分位%.0f%%" % (c["pb_pct"] * 100)
            if c["pe_pct"] is not None:
                pct_txt += " / PE分位%.0f%%" % (c["pe_pct"] * 100)
            pct_txt += "(越低越便宜)"
        else:
            pct_txt = "行业内分位:无数据(行业成分接口未命中)"
        lines.append("   " + pct_txt)
    return lines

# ============================ 第7步: 进出指令 ============================
def diff_orders(today_top):
    """与上一交易日持仓(holdings.json)比对, 仅对进/出Top10生成指令(文档换手控制)。"""
    prev = []
    if os.path.exists("holdings.json"):
        try:
            with open("holdings.json", "r", encoding="utf-8") as fp:
                prev = json.load(fp)
        except Exception:
            prev = []
    prev_codes = [h[0] if isinstance(h, list) else h for h in prev]
    cur_codes = [c for c, _ in today_top]
    buy = [c for c in cur_codes if c not in prev_codes]
    sell = [c for c in prev_codes if c not in cur_codes]
    # 落库当日持仓供次日对比(需在 yml 里把 holdings.json commit 回仓库才生效)
    with open("holdings.json", "w", encoding="utf-8") as fp:
        json.dump(today_top, fp, ensure_ascii=False)
    return buy, sell, prev_codes

# ============================ 第8步: 推送与落库 ============================
def split_bytes(text, limit=1800):
    """按行切分, 保证每段 UTF-8 字节数不超 limit(企业微信 text 上限 2048 字节)。"""
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len((cur + line + "\n").encode("utf-8")) > limit:
            chunks.append(cur)
            cur = line + "\n"
        else:
            cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks

def send_wechat(content):
    if not WECHAT_WEBHOOK_URL:
        print("[8/8] 未配置 WECHAT_WEBHOOK_URL, 跳过推送")
        return
    for i, seg in enumerate(split_bytes(content)):
        try:
            r = requests.post(WECHAT_WEBHOOK_URL,
                              json={"msgtype": "text", "text": {"content": seg}}, timeout=15)
            print("      -> 推送第%d段: %s" % (i + 1, r.text[:80]))
        except Exception as e:
            print("      -> 推送第%d段失败: %s" % (i + 1, e))
        time.sleep(0.5)

# ============================ 主程序 ============================
def main():
    t0 = datetime.now()
    print("=== 中证800 行为金融学多因子选股(漏斗两段法) 启动 @ %s ===" % t0.strftime("%Y-%m-%d %H:%M"))

    cons = get_csi800_constituents()
    if not cons:
        send_wechat("[中证800选股] 运行失败: 无法获取成分股列表, 请检查 akshare 接口或重试。")
        return

    snap, has_quote = get_market_snapshot()
    if snap is None:
        snap, has_quote = get_snapshot_by_indicator(cons)   # 东财被限流 -> 降级乐咕逐只取估值
    if snap is None:
        send_wechat("[中证800选股] 运行失败: 东财与乐咕两个数据源均暂时取不到估值, 可能被限流。请稍后重试, 或把运行时间改到东财低峰(北京时间早7点或晚9点后)。")
        return

    pool = filter_pool(cons, snap, has_quote)

    print("[3/8] 第一段粗筛: 逐只计算轻因子(共%d只, 含随机延迟, 预计10~40分钟)..." % len(pool))
    rows = []
    for i, (code, name) in enumerate(pool):
        try:
            fr = compute_factor_row(code, snap.loc[code])
        except Exception:
            fr = None
        if fr:
            fr["code"], fr["name"] = code, name
            rows.append(fr)
        if (i + 1) % 50 == 0:
            print("      进度 %d/%d" % (i + 1, len(pool)))
        safe_sleep()

    if len(rows) < 30:
        send_wechat("[中证800选股] 有效样本仅%d只, 疑似数据源大面积限流, 请稍后重试。" % len(rows))
        return

    factor_df = pd.DataFrame(rows).set_index("code")

    top, score, active = build_scores(factor_df)

    # 组装第一段报告
    lines = []
    lines.append("[中证800 行为金融学多因子选股] %s" % datetime.now().strftime("%Y-%m-%d"))
    lines.append("有效池 %d 只 | 启用因子: %s" % (len(factor_df), "/".join(active)))
    lines.append("逻辑: 价值+长期反转+动量+低换手 合成得分取Top10(等权)")
    lines.append("----------------------------")
    today_top = []
    for rank, (code, sc) in enumerate(top.items(), 1):
        row = factor_df.loc[code]
        today_top.append((code, row["name"]))
        lines.append("%d. %s(%s) 得分%.2f" % (rank, row["name"], code, sc))
        detail = ("   PB%.2f PE%.1f | 18月%.1f%% 6月%.1f%% | 换手%.2f" % (
            row["PB_disp"], row["PE_disp"], row["LR"] * 100, row["MOM"] * 100, row["TURN"]))
        lines.append(detail)

    # 第二段: Top10 财务体检
    if ENABLE_DEEP_CHECK:
        try:
            checks = second_stage_check(factor_df, list(top.index))
            lines.append("----------------------------")
            lines.extend(format_deep_check(checks))
        except Exception as e:
            print("      [WARN] 第二段体检异常(不影响Top10主推送): %s" % e)

    buy, sell, prev = diff_orders(today_top)
    if prev:
        names = dict((r["code"], r["name"]) for _, r in factor_df.iterrows())
        lines.append("----------------------------")
        if buy:
            lines.append("新入: " + " ".join("%s(%s)" % (names.get(c, c), c) for c in buy))
        if sell:
            lines.append("跌出: " + " ".join(sell))

    lines.append("----------------------------")
    miss = []
    if not USE_FINANCIAL:
        miss.append("全池ACC打分")
    if not USE_SURPRISE:
        miss.append("全池SUE打分")
    if not USE_INDUSTRY_NEUTRAL:
        miss.append("全池行业中性化")
    if miss:
        note = "注: " + "/".join(miss) + " 已移入Top10体检段(全池抓会限流), 权重已归一化"
        if not ENABLE_DEEP_CHECK:
            note = "注: " + "/".join(miss) + " 未启用, 且Top10体检段已关闭"
        lines.append(note)
    lines.append("提示: 这是纠错观察池, 非明日涨跌预测; 等权每只约10%%, 单一行业不超3只")
    lines.append("免责: 仅供复盘参考, 不构成投资建议, 严禁自动下单")

    report = "\n".join(lines)
    print("\n" + report + "\n")

    # 落库当日因子快照(便于后续回测/IC监控, 对应文档步骤8)
    try:
        snapfile = "factors_%s.csv" % datetime.now().strftime("%Y%m%d")
        factor_df.assign(score=score).to_csv(snapfile, encoding="utf-8-sig")
        print("[8/8] 因子快照已落库: %s" % snapfile)
    except Exception as e:
        print("[8/8] 因子落库失败(不影响推送): %s" % e)

    send_wechat(report)
    print("=== 完成, 用时 %ds ===" % int((datetime.now() - t0).total_seconds()))

if __name__ == "__main__":
    main()
