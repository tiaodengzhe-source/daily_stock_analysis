# -*- coding: utf-8 -*-
"""
中证800 行为金融学多因子选股（漏斗两段法）
第一段：全池800只，用轻因子(价值/反转/动量/低换手)粗筛 -> Top10
第二段：仅对Top10，抓财务+行业，做ACC/朴素盈利惊喜/行业定位
数据源：东财(主) -> 乐咕(兜底) -> 新浪(日线)，全部带自动降级
方案A：所有 akshare 接口调用均先探测存在性，单个接口缺失/改名不会崩溃
"""

import os
import time
import random
import datetime

import requests
import numpy as np
import pandas as pd
import akshare as ak

# ==================== 配置 ====================
WECHAT_WEBHOOK_URL = os.environ.get("WECHAT_WEBHOOK_URL", "")

INDEX_CODE = "000906"          # 中证800
TOP_N = 10
SLEEP_MIN, SLEEP_MAX = 1.0, 2.5
RETRY_TIMES = 3
MIN_HIST_DAYS = 120            # 次新股/数据不足过滤
ACC_WARN = 0.08                # 应计异象预警阈值

# 因子权重（缺失因子自动归一化）
WEIGHTS = {
    "VP":   0.20,   # 价值：PE/PB 越低越好
    "LR":   0.18,   # 长期反转：18个月跌幅越大越好（剔除最近1个月）
    "MOM":  0.14,   # 中期动量：6个月涨幅（剔除最近1个月）
    "TURN": 0.12,   # 换手率：越低越好（冷门）
    # 以下两项免费源拿不到，第一段自动归一化剔除
    "ACC":  0.16,
    "SUE":  0.16,
}

ENABLE_DEEP_CHECK = True       # 第二段财务体检开关
USE_FINANCIAL = True           # 尝试算 ACC
USE_SURPRISE = True            # 尝试算 朴素盈利惊喜
USE_INDUSTRY = True            # 尝试查行业定位


# ==================== 工具函数 ====================

def log(msg):
    print(msg, flush=True)


def safe_sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def with_retry(func, tag, *args, **kwargs):
    """通用重试包装：失败重试 RETRY_TIMES 次，最终失败返回 None（不抛异常）"""
    last_err = None
    for i in range(RETRY_TIMES):
        try:
            df = func(*args, **kwargs)
            if df is not None and len(df) > 0:
                return df
            last_err = "返回空数据"
        except Exception as e:
            last_err = str(e)[:120]
        if i < RETRY_TIMES - 1:
            log(f"  ⚠️ {tag} 第{i+1}次失败({last_err})，{3*(i+1)}s后重试...")
            time.sleep(3 * (i + 1))
    log(f"  ❌ {tag} 彻底失败: {last_err}")
    return None


def get_ak_func(*names):
    """
    【方案A核心】按顺序探测 akshare 里存在哪个接口名，返回函数对象。
    全部不存在则返回 None —— 绝不因单个接口改名而崩溃。
    """
    for n in names:
        if hasattr(ak, n):
            return getattr(ak, n)
    return None


def call_lg_indicator(f, code):
    """
    【方案A核心】兼容乐咕接口新旧参数名：
      新版 stock_a_indicator_lg(symbol=...)
      旧版 stock_a_lg_indicator(stock=...)
    """
    try:
        return f(symbol=code)
    except TypeError:
        return f(stock=code)


def mad_clip(s, n=3):
    """MAD 去极值"""
    s = pd.to_numeric(s, errors="coerce")
    med = s.median()
    mad = (s - med).abs().median()
    if not mad or np.isnan(mad):
        return s.clip(s.quantile(0.01), s.quantile(0.99))
    return s.clip(med - n * 1.4826 * mad, med + n * 1.4826 * mad)


def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std()
    if not sd or np.isnan(sd):
        return s * 0.0
    return (s - s.mean()) / sd


def to_num(v):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        f = float(v)
        return f if f != 0 else np.nan
    except Exception:
        return np.nan


# ==================== 第一段：数据获取 ====================

def get_index_constocks():
    """获取中证800成分股列表（多接口自动降级）"""
    log("[1/8] 获取中证800成分股列表...")

    # 优先：中证指数官网（最权威）
    f = get_ak_func("index_stock_cons_csindex")
    if f is not None:
        df = with_retry(f, "中证成分股", symbol=INDEX_CODE)
        if df is not None:
            code_col = next((c for c in df.columns if "代码" in str(c)), None)
            name_col = next((c for c in df.columns if "名称" in str(c)), None)
            if code_col and name_col:
                out = [(str(r[code_col]).zfill(6), str(r[name_col]))
                       for _, r in df.iterrows()]
                out = [(c, n) for c, n in out if c.isdigit()]
                if out:
                    log(f"  -> 成分股 {len(out)} 只")
                    return out

    # 兜底1：新浪
    f2 = get_ak_func("index_stock_cons_sina")
    if f2 is not None:
        df = with_retry(f2, "新浪成分股", symbol="000906")
        if df is not None:
            code_col = next((c for c in df.columns
                             if "代码" in str(c) or "symbol" in str(c).lower()), None)
            name_col = next((c for c in df.columns
                             if "名称" in str(c) or "name" in str(c).lower()), None)
            if code_col:
                out = []
                for _, r in df.iterrows():
                    c = str(r[code_col])[-6:].zfill(6)
                    n = str(r[name_col]) if name_col else ""
                    if c.isdigit():
                        out.append((c, n))
                if out:
                    log(f"  -> 成分股(新浪) {len(out)} 只")
                    return out

    # 兜底2：老接口
    f3 = get_ak_func("index_stock_cons")
    if f3 is not None:
        df = with_retry(f3, "老接口成分股", symbol=INDEX_CODE)
        if df is not None:
            code_col = next((c for c in df.columns if "代码" in str(c)), None)
            name_col = next((c for c in df.columns if "名称" in str(c)), None)
            if code_col:
                out = []
                for _, r in df.iterrows():
                    c = str(r[code_col]).zfill(6)
                    n = str(r[name_col]) if name_col else ""
                    if c.isdigit():
                        out.append((c, n))
                if out:
                    log(f"  -> 成分股(老接口) {len(out)} 只")
                    return out

    log("  ❌ 所有成分股接口均不可用")
    return []


def get_snapshot_em():
    """东财全市场快照（一次请求拿估值+市值+换手）"""
    f = get_ak_func("stock_zh_a_spot_em")
    if f is None:
        log("  ⚠️ 当前 akshare 无 stock_zh_a_spot_em 接口")
        return None
    return with_retry(f, "东财全市场快照")


def get_snapshot_by_indicator(codes):
    """
    【方案A核心】乐咕逐只取估值兜底。
    自动兼容新旧接口名 + 新旧参数名。
    返回列：代码 / pe_ttm / pb / total_mv（统一成东财风格的中文列名）
    """
    f = get_ak_func("stock_a_indicator_lg", "stock_a_lg_indicator")
    if f is None:
        log("  ❌ 当前 akshare 无乐咕估值接口"
            "（已探测 stock_a_indicator_lg / stock_a_lg_indicator）")
        return None

    rows = []
    for i, code in enumerate(codes):
        df = with_retry(call_lg_indicator, f"乐咕估值{code}", f, code)
        if df is not None:
            last = df.tail(1).copy()
            last["代码"] = code
            rows.append(last)
        safe_sleep()
        if (i + 1) % 50 == 0:
            log(f"  --- 乐咕估值进度 {i+1}/{len(codes)} ---")

    if not rows:
        return None

    out = pd.concat(rows, ignore_index=True)
    # 统一列名：乐咕返回 pe_ttm/pb/total_mv，映射为东财风格
    rename = {
        "pe_ttm": "市盈率-动态",
        "pe": "市盈率-动态",
        "pb": "市净率",
        "total_mv": "总市值",
    }
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})
    return out


def get_hist(code):
    """新浪/腾讯日线（限流比东财宽松）"""
    f = get_ak_func("stock_zh_a_daily", "stock_zh_a_hist_tx")
    if f is None:
        return None
    name = f.__name__
    try:
        if name == "stock_zh_a_daily":
            prefix = "sh" if code.startswith("6") else "sz"
            return with_retry(f, f"日线{code}",
                              symbol=f"{prefix}{code}", adjust="qfq")
        else:  # stock_zh_a_hist_tx
            prefix = "sh" if code.startswith("6") else "sz"
            return with_retry(f, f"日线{code}",
                              symbol=f"{prefix}{code}", adjust="qfq")
    except Exception as e:
        log(f"  ⚠️ 日线{code} 异常: {str(e)[:80]}")
        return None


# ==================== 第一段：因子计算 ====================

def build_snapshot_dict(snap):
    """把快照 DataFrame 转成 {代码: Series} 便于查"""
    d = {}
    if snap is None:
        return d
    code_col = next((c for c in snap.columns if str(c) == "代码"), None)
    if code_col is None:
        return d
    for _, r in snap.iterrows():
        d[str(r[code_col]).zfill(6)] = r
    return d


def compute_factor_row(code, name, snap_row, hist):
    """计算单只股票的因子原始值；返回 None 表示剔除"""
    out = {"code": code, "name": name}

    pe = pb = mv = turn = np.nan
    if snap_row is not None:
        def pick(keys):
            for k in keys:
                if k in snap_row.index:
                    v = to_num(snap_row[k])
                    if not np.isnan(v):
                        return v
            return np.nan
        pe = pick(["市盈率-动态", "pe", "pe_ttm"])
        pb = pick(["市净率", "pb"])
        mv = pick(["总市值", "total_mv"])
        turn = pick(["换手率", "turnover_ratio"])

    # 估值缺失或为负 -> 剔除（亏损/净资产为负/无数据）
    if np.isnan(pe) or np.isnan(pb) or np.isnan(mv):
        return None
    if pe <= 0 or pb <= 0:
        return None

    out.update(pe=pe, pb=pb, mv=mv, turn=turn)

    # 日线：算长期反转 / 中期动量
    if hist is None or len(hist) < MIN_HIST_DAYS:
        return None

    close_col = next((c for c in hist.columns if str(c).lower() == "close"), None)
    if close_col is None:
        return None
    close = pd.to_numeric(hist[close_col], errors="coerce").dropna().values
    n = len(close)
    if n < MIN_HIST_DAYS:
        return None
    cur = close[-1]

    # 18个月(约380交易日)反转，剔除最近1个月(21日)
    if n >= 380:
        base = close[-380]
        end = close[-21] if n > 21 else cur
        out["lr"] = (end - base) / base * 100 if base else np.nan
    else:
        out["lr"] = np.nan

    # 6个月(约126日)动量，剔除最近1个月
    if n >= 126:
        base6 = close[-126]
        end6 = close[-21] if n > 21 else cur
        out["mom"] = (end6 - base6) / base6 * 100 if base6 else np.nan
    else:
        out["mom"] = np.nan

    out["acc"] = np.nan
    out["sue"] = np.nan
    return out


def build_scores(rows):
    """横截面：去极值 -> 方向统一 -> zscore -> 加权求和"""
    df = pd.DataFrame(rows)

    df["f_vp"] = -(0.6 * zscore(mad_clip(df["pe"])) +
                   0.4 * zscore(mad_clip(df["pb"])))
    df["f_lr"] = -zscore(mad_clip(df["lr"]))
    df["f_mom"] = zscore(mad_clip(df["mom"]))
    df["f_turn"] = -zscore(mad_clip(df["turn"]))

    factor_cols = {"VP": "f_vp", "LR": "f_lr",
                   "MOM": "f_mom", "TURN": "f_turn"}

    wsum = sum(WEIGHTS.get(k, 0) for k in factor_cols)
    if wsum <= 0:
        df["score"] = 0.0
        return df

    df["score"] = 0.0
    for k, col in factor_cols.items():
        if WEIGHTS.get(k, 0) > 0:
            df["score"] += WEIGHTS[k] / wsum * df[col].fillna(0)

    return df


# ==================== 第二段：Top10 财务体检 ====================

def compute_acc(code):
    """应计异象 ACC = (净利润 - 经营现金流净额) / 总资产"""
    f = get_ak_func("stock_financial_analysis_indicator",
                    "stock_financial_abstract")
    if f is None:
        return np.nan

    df = None
    try:
        if f.__name__ == "stock_financial_analysis_indicator":
            now = datetime.date.today()
            start = f"{now.year - 2}1231"
            df = with_retry(f, f"财务指标{code}", symbol=code, start_date=start)
        else:
            df = with_retry(f, f"财务摘要{code}", symbol=code)
    except Exception as e:
        log(f"  ⚠️ ACC{code} 取数异常: {str(e)[:80]}")
        return np.nan

    if df is None:
        return np.nan

    def find_col(keys):
        for k in keys:
            for c in df.columns:
                if k in str(c):
                    return c
        return None

    c_np = find_col(["净利润", "归属于母公司的净利润"])
    c_cf = find_col(["经营现金流", "经营活动产生的现金流量净额"])
    c_ta = find_col(["总资产", "资产总计", "资产合计"])
    if not (c_np and c_cf and c_ta):
        return np.nan

    try:
        row = df.iloc[0]
        np_v = to_num(row[c_np])
        cf = to_num(row[c_cf])
        ta = to_num(row[c_ta])
        if np.isnan(np_v) or np.isnan(cf) or np.isnan(ta) or ta == 0:
            return np.nan
        return (np_v - cf) / ta
    except Exception:
        return np.nan


def compute_naive_surprise(code):
    """朴素盈利惊喜：近一季净利润同比增速（近似，非券商一致预期SUE）"""
    f = get_ak_func("stock_yjbb_em")
    if f is None:
        return np.nan
    try:
        now = datetime.date.today()
        # 取最近一个已披露报告期（简化：取最近季度末）
        q_ends = ["0331", "0630", "0930", "1231"]
        df = None
        for y in (now.year, now.year - 1):
            for q in reversed(q_ends):
                if y == now.year and q > f"{now.month:02d}31":
                    continue
                df = with_retry(f, f"业绩报表{code}", date=f"{y}{q}")
                if df is not None:
                    break
            if df is not None:
                break
    except Exception as e:
        log(f"  ⚠️ SUE{code} 取数异常: {str(e)[:80]}")
        return np.nan

    if df is None:
        return np.nan

    # 找到该股票那一行
    code_col = next((c for c in df.columns if "代码" in str(c)), None)
    row = None
    if code_col is not None:
        hit = df[df[code_col].astype(str).str.zfill(6) == code]
        if len(hit) > 0:
            row = hit.iloc[0]
    if row is None:
        row = df.iloc[0]

    for c in df.columns:
        if "同比" in str(c) and ("净利润" in str(c) or "增长" in str(c)):
            v = to_num(row[c])
            if not np.isnan(v):
                return v
    return np.nan


def get_industry(code):
    """查所属行业（东财行业板块，逐板块找成分；仅对Top10调用）"""
    f_board = get_ak_func("stock_board_industry_name_em")
    f_cons = get_ak_func("stock_board_industry_cons_em")
    if f_board is None or f_cons is None:
        return ""

    try:
        boards = with_retry(f_board, "行业板块")
        if boards is None:
            return ""
        name_col = next((c for c in boards.columns
                         if "板块" in str(c) or "名称" in str(c)), None)
        if name_col is None:
            return ""

        for bname in boards[name_col].astype(str).tolist():
            cons = with_retry(f_cons, f"板块成分{bname}", symbol=bname)
            if cons is not None:
                code_col = next((c for c in cons.columns if "代码" in str(c)), None)
                if code_col is not None:
                    codes = cons[code_col].astype(str).str.zfill(6).tolist()
                    if code in codes:
                        return bname
            safe_sleep()
    except Exception as e:
        log(f"  ⚠️ 行业{code} 查询异常: {str(e)[:80]}")
    return ""


def deep_check(top10):
    """对 Top10 做财务体检，返回增强后的列表"""
    log("[6/8] 第二段：Top10 财务体检（仅10只，请求量小）...")
    enriched = []
    for i, s in enumerate(top10):
        code, name = s["code"], s["name"]
        log(f"  [{i+1}/10] 体检 {code} {name}")

        acc = compute_acc(code) if USE_FINANCIAL else np.nan
        sue = compute_naive_surprise(code) if USE_SURPRISE else np.nan
        ind = get_industry(code) if USE_INDUSTRY else ""

        enriched.append({**s, "acc": acc, "sue": sue, "industry": ind})
        safe_sleep()
    return enriched

def send_wechat(content):
    if not WECHAT_WEBHOOK_URL:
        log("⚠️ 未配置 WECHAT_WEBHOOK_URL，跳过推送")
        return
    try:
        # 企业微信单条上限 4096 字节，超长自动分段
        if len(content) > 3800:
            parts, buf = [], ""
            for line in content.split("\n"):
                if len(buf) + len(line) > 3800:
                    parts.append(buf)
                    buf = line + "\n"
                else:
                    buf += line + "\n"
            if buf:
                parts.append(buf)
            for idx, p in enumerate(parts):
                requests.post(WECHAT_WEBHOOK_URL, json={
                    "msgtype": "markdown",
                    "markdown": {"content": p}
                }, timeout=10)
                time.sleep(1)
            log(f"✅ 已分 {len(parts)} 段推送")
        else:
            requests.post(WECHAT_WEBHOOK_URL, json={
                "msgtype": "markdown",
                "markdown": {"content": content}
            }, timeout=10)
            log("✅ 推送成功")
    except Exception as e:
        log(f"❌ 推送失败: {e}")


# ==================== 主流程 ====================

def main():
    log("=" * 60)
    log(f"中证800 行为金融多因子选股  启动  {datetime.datetime.now()}")
    log("=" * 60)

    # 1. 成分股
    stocks = get_index_constocks()
    if not stocks:
        log("❌ 成分股获取失败，退出")
        return

    codes = [c for c, _ in stocks]
    name_map = {c: n for c, n in stocks}

    # 2. 快照（东财主，乐咕兜底）
    log("[2/8] 获取全市场估值快照...")
    snap = get_snapshot_em()
    snap_source = "东财"
    if snap is None:
        log("[3/8] 东财快照不可用，切换乐咕逐只兜底（较慢）...")
        snap = get_snapshot_by_indicator(codes)
        snap_source = "乐咕"
    else:
        log("[3/8] 乐咕兜底跳过（东财可用）")

    snap_dict = build_snapshot_dict(snap)
    log(f"  -> 快照来源：{snap_source}，命中 {len(snap_dict)} 只")

    # 3. 逐只取日线 + 算轻因子
    log("[4/8] 第一段粗筛：逐只计算轻因子（价值/反转/动量/换手）...")
    rows = []
    skip = {"no_snap": 0, "no_hist": 0, "bad_val": 0}
    for i, code in enumerate(codes):
        snap_row = snap_dict.get(code)
        if snap_row is None:
            skip["no_snap"] += 1
            continue

        hist = get_hist(code)
        if hist is None or len(hist) < MIN_HIST_DAYS:
            skip["no_hist"] += 1
            continue

        row = compute_factor_row(code, name_map.get(code, ""), snap_row, hist)
        if row is None:
            skip["bad_val"] += 1
            continue
        rows.append(row)
        safe_sleep()

        if (i + 1) % 50 == 0:
            log(f"  --- 进度 {i+1}/{len(codes)}，有效 {len(rows)} 只 ---")

    log(f"  -> 有效样本 {len(rows)} 只，剔除：无快照{skip['no_snap']} / "
        f"日线不足{skip['no_hist']} / 估值异常{skip['bad_val']}")

    if len(rows) < 30:
        log("❌ 有效样本过少，退出")
        return

    # 4. 打分排序
    log("[5/8] 横截面去极值 + zscore + 加权打分...")
    df = build_scores(rows)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    top10 = df.head(TOP_N).to_dict("records")

    # 5. 第二段财务体检
    if ENABLE_DEEP_CHECK:
        top10 = deep_check(top10)
    else:
        log("[6/8] 财务体检已关闭")

    # 6. 生成报告
    log("[7/8] 生成报告...")
    today = datetime.date.today().strftime("%Y-%m-%d")
    lines = [
        f"## 📊 中证800 行为金融选股日报（{today}）",
        "",
        f"> 全池 {len(rows)} 只 → 粗筛 Top{TOP_N}",
        f"> 因子：价值20% / 长期反转18% / 中期动量14% / 低换手12%",
        f"> 估值源：{snap_source}",
        "",
    ]

    for i, s in enumerate(top10, 1):
        acc = s.get("acc", np.nan)
        sue = s.get("sue", np.nan)
        ind = s.get("industry", "") or "未知"

        warn = ""
        if not np.isnan(acc) and acc > ACC_WARN:
            warn = " ⚠️应计偏高"

        lines.append(f"**{i}. {s['name']}（{s['code']}）**  综合分 {s['score']:.3f}")
        lines.append(f"- 行业：{ind}")
        lines.append(f"- PE {s['pe']:.1f} / PB {s['pb']:.2f} / 换手 {s['turn']:.2f}%")
        if not np.isnan(s.get('lr', np.nan)):
            lines.append(f"- 18月反转 {s['lr']:.1f}% / 6月动量 {s['mom']:.1f}%")
        if not np.isnan(acc):
            lines.append(f"- ACC {acc:.3f}{warn}")
        if not np.isnan(sue):
            lines.append(f"- 净利同比 {sue:.1f}%")
        lines.append("")

    lines.append("---")
    lines.append("*数据源：AKShare（东财/乐咕/新浪自动降级）*")
    lines.append("*仅供研究，不构成投资建议*")

    report = "\n".join(lines)

    # 7. 推送 + 本地保存
    log("[8/8] 推送结果...")
    send_wechat(report)

    out_file = f"csi800_pick_{today}.md"
    with open(out_file, "w", encoding="utf-8") as fp:
        fp.write(report)
    log(f"✅ 报告已保存：{out_file}")
    log("=" * 60)
    print("\n" + report)


if __name__ == "__main__":
    main()

