# -*- coding: utf-8 -*-
"""
中证800 行为金融学多因子选股（漏斗两段法）· 云端稳健版
- 估值主源：腾讯行情批量接口（风控极弱，GitHub Actions 上最稳）
- 估值降级：东方财富全市场快照 -> 乐咕逐只
- 日线源：新浪/腾讯（限流比东财宽松）
- 方案A：所有 akshare 接口先探测存在性，单个接口缺失/改名绝不崩溃
- 失败必推送：主流程异常、数据源全挂、样本不足，都会推企微告警，不再静默退出

第一段：全池800只，轻因子(价值/反转/动量/低换手)粗筛 -> Top10
第二段：仅对Top10，抓财务+行业，做 ACC / 朴素盈利惊喜(近似) / 行业定位标签
"""

import os
import time
import random
import datetime

import requests
import numpy as np
import pandas as pd

try:
    import akshare as ak
except Exception as _e:
    ak = None
    print("WARN akshare import failed: %s" % _e, flush=True)

# ==================== 配置 ====================
WECHAT_WEBHOOK_URL = os.environ.get("WECHAT_WEBHOOK_URL", "").strip()

INDEX_CODE = "000906"
TOP_N = 10
SLEEP_MIN, SLEEP_MAX = 1.0, 2.5
RETRY_TIMES = 3
MIN_HIST_DAYS = 120
ACC_WARN = 0.08
TX_BATCH = 60

WEIGHTS = {
    "VP":   0.20,
    "LR":   0.18,
    "MOM":  0.14,
    "TURN": 0.12,
    "ACC":  0.16,
    "SUE":  0.16,
}

ENABLE_DEEP_CHECK = True
USE_FINANCIAL = True
USE_SURPRISE = True
USE_INDUSTRY = True

TX_URL = "http://qt.gtimg.cn/q="

# ==================== 工具函数 ====================

def log(msg):
    print(msg, flush=True)


def safe_sleep():
    time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))


def with_retry(func, tag, *args, **kwargs):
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
            log("  ! %s 第%d次失败(%s)，%ds后重试..." % (tag, i + 1, last_err, 3 * (i + 1)))
            time.sleep(3 * (i + 1))
    log("  x %s 彻底失败: %s" % (tag, last_err))
    return None


def get_ak_func(*names):
    if ak is None:
        return None
    for n in names:
        if hasattr(ak, n):
            return getattr(ak, n)
    return None


def call_lg_indicator(f, code):
    try:
        return f(symbol=code)
    except TypeError:
        return f(stock=code)


def mad_clip(s, n=3):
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
        if v is None:
            return np.nan
        if isinstance(v, float) and np.isnan(v):
            return np.nan
        f = float(v)
        return f if f != 0 else np.nan
    except Exception:
        return np.nan


# ==================== 估值主源：腾讯行情批量接口 ====================

def get_tencent_quote(codes, batch=TX_BATCH):
    rows = []
    total_batch = (len(codes) + batch - 1) // batch
    for bi in range(total_batch):
        chunk = codes[bi * batch:(bi + 1) * batch]
        symbols = ",".join(("sh" if c.startswith("6") else "sz") + c for c in chunk)
        try:
            r = requests.get(TX_URL + symbols, timeout=15)
            r.encoding = "gbk"
            for line in r.text.strip().split(";"):
                line = line.strip()
                if not line or "=" not in line:
                    continue
                data = line.split("=", 1)[1].strip('"').split("~")
                if len(data) < 47:
                    continue
                price = to_num(data[3])
                if np.isnan(price):
                    continue
                mv_raw = to_num(data[45])
                rows.append({
                    "代码": data[2],
                    "名称": data[1],
                    "最新价": price,
                    "市盈率-动态": to_num(data[39]),
                    "市净率": to_num(data[46]),
                    "总市值": mv_raw * 1e8 if not np.isnan(mv_raw) else np.nan,
                    "换手率": to_num(data[38]),
                })
        except Exception as e:
            log("  ! 腾讯批次%d/%d失败: %s" % (bi + 1, total_batch, str(e)[:80]))
        time.sleep(0.4)
    if not rows:
        return None
    return pd.DataFrame(rows)


# ==================== 估值降级：东财 / 乐咕 ====================

def get_snapshot_em():
    f = get_ak_func("stock_zh_a_spot_em")
    if f is None:
        log("  ! 当前 akshare 无 stock_zh_a_spot_em 接口")
        return None
    return with_retry(f, "东财全市场快照")


def get_snapshot_by_indicator(codes):
    f = get_ak_func("stock_a_indicator_lg", "stock_a_lg_indicator")
    if f is None:
        log("  ! 当前 akshare 无乐咕估值接口（已探测两个名字）")
        return None
    rows = []
    for i, code in enumerate(codes):
        df = with_retry(call_lg_indicator, "乐咕估值%s" % code, f, code)
        if df is not None:
            last = df.tail(1).copy()
            last["代码"] = code
            rows.append(last)
        safe_sleep()
        if (i + 1) % 100 == 0:
            log("  --- 乐咕估值进度 %d/%d ---" % (i + 1, len(codes)))
    if not rows:
        return None
    out = pd.concat(rows, ignore_index=True)
    rename = {"pe_ttm": "市盈率-动态", "pe": "市盈率-动态",
              "pb": "市净率", "total_mv": "总市值"}
    out = out.rename(columns={k: v for k, v in rename.items() if k in out.columns})
    return out


def get_hist(code):
    f = get_ak_func("stock_zh_a_daily", "stock_zh_a_hist_tx")
    if f is None:
        return None
    prefix = "sh" if code.startswith("6") else "sz"
    try:
        return with_retry(f, "日线%s" % code, symbol=prefix + code, adjust="qfq")
    except Exception as e:
        log("  ! 日线%s异常: %s" % (code, str(e)[:80]))
        return None


# ==================== 第一段：成分股 + 因子计算 ====================

def get_index_constocks():
    log("[1/8] 获取中证800成分股列表...")
    f = get_ak_func("index_stock_cons_csindex")
    if f is not None:
        df = with_retry(f, "中证成分股", symbol=INDEX_CODE)
        if df is not None:
            code_col = next((c for c in df.columns if "代码" in str(c)), None)
            name_col = next((c for c in df.columns if "名称" in str(c)), None)
            if code_col and name_col:
                out = [(str(r[code_col]).zfill(6), str(r[name_col])) for _, r in df.iterrows()]
                out = [(c, n) for c, n in out if c.isdigit()]
                if out:
                    log("  -> 成分股 %d 只" % len(out))
                    return out
    f2 = get_ak_func("index_stock_cons_sina")
    if f2 is not None:
        df = with_retry(f2, "新浪成分股", symbol="000906")
        if df is not None:
            code_col = next((c for c in df.columns if "代码" in str(c) or "symbol" in str(c).lower()), None)
            name_col = next((c for c in df.columns if "名称" in str(c) or "name" in str(c).lower()), None)
            if code_col:
                out = [(str(r[code_col])[-6:].zfill(6), str(r[name_col]) if name_col else "")
                       for _, r in df.iterrows()]
                out = [(c, n) for c, n in out if c.isdigit()]
                if out:
                    log("  -> 成分股(新浪) %d 只" % len(out))
                    return out
    log("  x 所有成分股接口均不可用")
    return []


def build_snapshot_dict(snap):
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

    if np.isnan(pe) or np.isnan(pb) or np.isnan(mv):
        return None
    if pe <= 0 or pb <= 0:
        return None
    out.update(pe=pe, pb=pb, mv=mv, turn=turn)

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
    if n >= 380:
        base = close[-380]
        end = close[-21] if n > 21 else cur
        out["lr"] = (end - base) / base * 100 if base else np.nan
    else:
        out["lr"] = np.nan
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
    df = pd.DataFrame(rows)
    df["f_vp"] = -(0.6 * zscore(mad_clip(df["pe"])) + 0.4 * zscore(mad_clip(df["pb"])))
    df["f_lr"] = -zscore(mad_clip(df["lr"]))
    df["f_mom"] = zscore(mad_clip(df["mom"]))
    df["f_turn"] = -zscore(mad_clip(df["turn"]))
    factor_cols = {"VP": "f_vp", "LR": "f_lr", "MOM": "f_mom", "TURN": "f_turn"}
    wsum = sum(WEIGHTS.get(k, 0) for k in factor_cols)
    df["score"] = 0.0
    if wsum > 0:
        for k, col in factor_cols.items():
            if WEIGHTS.get(k, 0) > 0:
                df["score"] += WEIGHTS[k] / wsum * df[col].fillna(0)
    return df


# ==================== 第二段：Top10 财务体检 ====================

def compute_acc(code):
    f = get_ak_func("stock_financial_analysis_indicator", "stock_financial_abstract")
    if f is None:
        return np.nan
    df = None
    try:
        if f.__name__ == "stock_financial_analysis_indicator":
            start = "%d1231" % (datetime.date.today().year - 2)
            df = with_retry(f, "财务指标%s" % code, symbol=code, start_date=start)
        else:
            df = with_retry(f, "财务摘要%s" % code, symbol=code)
    except Exception as e:
        log("  ! ACC%s取数异常: %s" % (code, str(e)[:80]))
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
        np_v, cf, ta = to_num(row[c_np]), to_num(row[c_cf]), to_num(row[c_ta])
        if np.isnan(np_v) or np.isnan(cf) or np.isnan(ta) or ta == 0:
            return np.nan
        return (np_v - cf) / ta
    except Exception:
        return np.nan


def compute_naive_surprise(code):
    f = get_ak_func("stock_yjbb_em")
    if f is None:
        return np.nan
    try:
        now = datetime.date.today()
        df = None
        for y in (now.year, now.year - 1):
            for q in reversed(["0331", "0630", "0930", "1231"]):
                df = with_retry(f, "业绩报表%s" % code, date="%d%s" % (y, q))
                if df is not None:
                    break
            if df is not None:
                break
    except Exception as e:
        log("  ! SUE%s取数异常: %s" % (code, str(e)[:80]))
        return np.nan
    if df is None:
        return np.nan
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
    f_board = get_ak_func("stock_board_industry_name_em")
    f_cons = get_ak_func("stock_board_industry_cons_em")
    if f_board is None or f_cons is None:
        return ""
    try:
        boards = with_retry(f_board, "行业板块")
        if boards is None:
            return ""
        name_col = next((c for c in boards.columns if "板块" in str(c) or "名称" in str(c)), None)
        if name_col is None:
            return ""
        for bname in boards[name_col].astype(str).tolist():
            cons = with_retry(f_cons, "板块成分%s" % bname, symbol=bname)
            if cons is not None:
                code_col = next((c for c in cons.columns if "代码" in str(c)), None)
                if code_col is not None:
                    if code in cons[code_col].astype(str).str.zfill(6).tolist():
                        return bname
            safe_sleep()
    except Exception as e:
        log("  ! 行业%s查询异常: %s" % (code, str(e)[:80]))
    return ""


def deep_check(top10):
    log("[6/8] 第二段：Top10 财务体检（仅10只，请求量小）...")
    enriched = []
    for i, s in enumerate(top10):
        code, name = s["code"], s["name"]
        log("  [%d/10] 体检 %s %s" % (i + 1, code, name))
        acc = compute_acc(code) if USE_FINANCIAL else np.nan
        sue = compute_naive_surprise(code) if USE_SURPRISE else np.nan
        ind = get_industry(code) if USE_INDUSTRY else ""
        enriched.append({**s, "acc": acc, "sue": sue, "industry": ind})
        safe_sleep()
    return enriched


# ==================== 推送 ====================

def send_wechat(content):
    url = (WECHAT_WEBHOOK_URL or "").strip()
    if not url:
        log("!! 未配置 WECHAT_WEBHOOK_URL，跳过推送")
        return False
    log("[push] URL长度=%d 内容长度=%d" % (len(url), len(content)))
    parts, buf = [], ""
    for line in content.split("\n"):
        if len(buf) + len(line) > 1800:
            parts.append(buf)
            buf = line + "\n"
        else:
            buf += line + "\n"
    if buf.strip():
        parts.append(buf)
    ok = True
    for idx, p in enumerate(parts, 1):
        payload = {"msgtype": "markdown", "markdown": {"content": p}}
        try:
            resp = requests.post(url, json=payload, timeout=15)
            log("  [段%d/%d] HTTP %d | %s" % (idx, len(parts), resp.status_code, resp.text[:200]))
            try:
                ret = resp.json()
                if ret.get("errcode") != 0:
                    log("  x 企微拒绝 errcode=%s errmsg=%s" % (ret.get("errcode"), ret.get("errmsg")))
                    ok = False
            except Exception:
                log("  ! 返回非JSON")
                ok = False
        except Exception as e:
            log("  x 段%d请求异常: %s: %s" % (idx, type(e).__name__, e))
            ok = False
        time.sleep(1.5)
    log("== 推送完成 ==" if ok else "== 推送存在失败项 ==")
    return ok


def build_report(top10, total, snap_source):
    d = datetime.date.today().strftime("%Y-%m-%d")
    r = ["## 中证800 行为金融选股日报（%s）" % d, "",
         "> 有效样本 %d 只 -> 粗筛 Top%d" % (total, TOP_N),
         "> 因子：价值20% / 长期反转18% / 中期动量14% / 低换手12%",
         "> 估值源：%s" % snap_source, ""]
    if not top10:
        r.append("今日无符合条件的标的。")
        return "\n".join(r)
    for i, s in enumerate(top10, 1):
        ind = s.get("industry", "") or "未知"
        r.append("**%d. %s（%s）** 综合分 %.3f" % (i, s["name"], s["code"], s["score"]))
        r.append("- 行业：%s" % ind)
        r.append("- PE %.1f / PB %.2f / 换手 %.2f%%" % (s["pe"], s["pb"], s.get("turn", float("nan"))))
        if not np.isnan(s.get("lr", float("nan"))):
            r.append("- 18月反转 %.1f%% / 6月动量 %.1f%%" % (s["lr"], s.get("mom", float("nan"))))
        acc = s.get("acc", float("nan"))
        if not np.isnan(acc):
            warn = " 注意应计偏高" if acc > ACC_WARN else ""
            r.append("- ACC %.3f%s" % (acc, warn))
        sue = s.get("sue", float("nan"))
        if not np.isnan(sue):
            r.append("- 净利同比 %.1f%%（近似惊喜，非券商一致预期SUE）" % sue)
        r.append("")
    r.append("---")
    r.append("纪律：等权买入，单只<=12%，单一行业<=3只；仅对进/出Top10调仓。")
    r.append("风险提示：纠错观察池，非涨跌预测；严禁对接券商自动下单。")
    return "\n".join(r)


# ==================== 主流程 ====================

def _main():
    log("=" * 60)
    log("中证800 行为金融多因子选股 启动 %s" % datetime.datetime.now())
    log("akshare版本: %s" % getattr(ak, "__version__", "未知/未装"))
    log("=" * 60)

    stocks = get_index_constocks()
    if not stocks:
        send_wechat("## 中证800选股失败\n成分股获取失败，所有接口均不可用")
        return
    codes = [c for c, _ in stocks]
    name_map = {c: n for c, n in stocks}

    log("[2/8] 获取估值快照（腾讯批量为主）...")
    snap = get_tencent_quote(codes)
    snap_source = "腾讯"
    if snap is None or len(snap) < 50:
        log("[2/8] 腾讯不足，降级东财全市场快照...")
        snap = get_snapshot_em()
        snap_source = "东财"
    snap_dict = build_snapshot_dict(snap)
    if not snap_dict:
        log("[2/8] 东财也失败，降级乐咕逐只（慢）...")
        snap = get_snapshot_by_indicator(codes)
        snap_source = "乐咕"
        snap_dict = build_snapshot_dict(snap)
    log("  -> 快照来源：%s，命中 %d 只" % (snap_source, len(snap_dict)))

    if len(snap_dict) < 30:
        send_wechat("## 中证800选股失败\n**估值快照获取失败**\n"
                    "- 腾讯/东财/乐咕 均不可用，仅命中 %d 只\n"
                    "请稍后重跑或更换时段" % len(snap_dict))
        return

    log("[4/8] 第一段粗筛：逐只计算轻因子...")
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
            log("  --- 进度 %d/%d，有效 %d 只 ---" % (i + 1, len(codes), len(rows)))
    log("  -> 有效 %d 只，剔除 无快照%d/日线不足%d/估值异常%d"
        % (len(rows), skip["no_snap"], skip["no_hist"], skip["bad_val"]))

    if len(rows) < 30:
        send_wechat("## 中证800选股样本不足\n有效样本仅 %d 只（需>=30）\n"
                    "剔除：无快照%d/日线不足%d" % (len(rows), skip["no_snap"], skip["no_hist"]))
        return

    log("[5/8] 横截面去极值 + zscore + 加权打分...")
    df = build_scores(rows)
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    top10 = df.head(TOP_N).to_dict("records")

    if ENABLE_DEEP_CHECK:
        top10 = deep_check(top10)
    else:
        log("[6/8] 财务体检已关闭")

    log("[7/8] 生成报告并推送...")
    report = build_report(top10, len(rows), snap_source)
    send_wechat(report)

    today = datetime.date.today().strftime("%Y-%m-%d")
    try:
        with open("csi800_pick_%s.md" % today, "w", encoding="utf-8") as fp:
            fp.write(report)
    except Exception:
        pass
    print("\n" + report)


def main():
    try:
        _main()
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        log("x 主流程异常:\n%s" % err)
        send_wechat("## 中证800选股异常\n```\n%s\n```" % err[-1200:])


if __name__ == "__main__":
    main()
