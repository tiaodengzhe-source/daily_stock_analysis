# -*- coding: utf-8 -*-
"""
中证800 行为金融学多因子选股（漏斗两段法）—— 云端稳健版
数据源（均经云端IP实测可用，全部独立降级、任一挂都不崩）：
  估值+换手：腾讯行情批量(qt.gtimg.cn) -> 东财datacenter -> 乐咕
  历史K线 ：新浪日线(akshare stock_zh_a_daily) -> QuantDash(可选加速)
  第二段体检：东财业绩报表 stock_yjbb_em(datacenter域名，push2被封仍可用) 一次缓存取全市场
方案：腾讯批量一次拿 PE/PB/市值/换手；日K走新浪；财务三项(净利同比/行业/应计代理)一次缓存
QuantDash：仅在配置有效 key 时作为 K 线可选加速，任何异常自动忽略，不影响主流程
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
WECHAT_WEBHOOK_URL = os.environ.get("WECHAT_WEBHOOK_URL", "").strip()
QUANTDASH_API_KEY = os.environ.get("QUANTDASH_API_KEY", "").strip()

INDEX_CODE = "000906"
TOP_N = 10
SLEEP_MIN, SLEEP_MAX = 0.3, 0.9
RETRY_TIMES = 3
MIN_HIST_DAYS = 120
ACC_WARN = 0.08            # 应计代理预警阈值(每股口径)

WEIGHTS = {"VP": 0.20, "LR": 0.18, "MOM": 0.14, "TURN": 0.12,
           "ACC": 0.16, "SUE": 0.16}   # ACC/SUE 第一段缺失自动归一化

ENABLE_DEEP_CHECK = True
USE_QUANTDASH_KLINE = bool(QUANTDASH_API_KEY)   # 有key才尝试

# 腾讯字段索引（实测）：3最新价 38换手 39市盈率 45总市值(亿) 46市净率
TX_PRICE, TX_TURN, TX_PE, TX_MV, TX_PB = 3, 38, 39, 45, 46

# ==================== 工具 ====================
def log(m): print(m, flush=True)
def safe_sleep(): time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))

def with_retry(fn, tag, *a, **k):
    last = None
    for i in range(RETRY_TIMES):
        try:
            r = fn(*a, **k)
            if r is not None and (len(r) if hasattr(r, "__len__") else True):
                return r
            last = "返回空"
        except Exception as e:
            last = repr(e)[:120]
        if i < RETRY_TIMES - 1:
            log(f"  [WARN]{tag} 第{i+1}次失败({last}) {2*(i+1)}s后重试")
            time.sleep(2 * (i + 1))
    log(f"  [FAIL]{tag} 彻底失败: {last}")
    return None

def get_ak_func(*names):
    for n in names:
        if hasattr(ak, n): return getattr(ak, n)
    return None

def mad_clip(s, n=3):
    s = pd.to_numeric(s, errors="coerce")
    med = s.median(); mad = (s - med).abs().median()
    if not mad or np.isnan(mad): return s.clip(s.quantile(0.01), s.quantile(0.99))
    return s.clip(med - n*1.4826*mad, med + n*1.4826*mad)

def zscore(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std()
    return s*0.0 if (not sd or np.isnan(sd)) else (s - s.mean())/sd

def to_num(v):
    try:
        f = float(v); return f if f != 0 else np.nan
    except Exception: return np.nan

# ==================== 成分股 ====================
def get_index_constocks():
    log("[1/7] 获取中证800成分股...")
    for fn_name, sym in [("index_stock_cons_csindex", INDEX_CODE),
                         ("index_stock_cons", INDEX_CODE)]:
        f = get_ak_func(fn_name)
        if f is None: continue
        df = with_retry(f, fn_name, symbol=sym)
        if df is None: continue
        cc = next((c for c in df.columns if ("成分" in str(c) or "成份" in str(c)) and "代码" in str(c)), None)              or next((c for c in df.columns if "代码" in str(c) and "指数" not in str(c)), None)
        nc = next((c for c in df.columns if ("成分" in str(c) or "成份" in str(c)) and "名称" in str(c)), None)              or next((c for c in df.columns if "名称" in str(c) and "指数" not in str(c) and "英文" not in str(c)), None)
        if cc and nc:
            out = [(str(r[cc]).zfill(6), str(r[nc])) for _, r in df.iterrows()]
            out = [(c, n) for c, n in out if c.isdigit()]
            if out:
                log(f"  -> {len(out)} 只"); return out
    f2 = get_ak_func("index_stock_cons_sina")
    if f2 is not None:
        df = with_retry(f2, "新浪成分股", symbol="000906")
        if df is not None:
            cc = next((c for c in df.columns if "symbol" in str(c).lower() or "代码" in str(c)), None)
            nc = next((c for c in df.columns if "name" in str(c).lower() or "名称" in str(c)), None)
            if cc:
                out = [(str(r[cc])[-6:].zfill(6), str(r[nc]) if nc else "") for _, r in df.iterrows()]
                out = [(c, n) for c, n in out if c.isdigit()]
                if out:
                    log(f"  -> 新浪 {len(out)} 只"); return out
    return []

# ==================== 估值(腾讯批量) ====================
def tencent_batch_quote(codes, batch=60):
    rows = {}
    for i in range(0, len(codes), batch):
        chunk = codes[i:i+batch]
        syms = ",".join(("sh" if c.startswith("6") else "sz")+c for c in chunk)
        def call():
            r = requests.get("http://qt.gtimg.cn/q=" + syms, timeout=15)
            r.encoding = "gbk"
            if "=" not in r.text: raise RuntimeError("空响应")
            return r.text
        txt = with_retry(call, f"腾讯批{i//batch+1}")
        if txt:
            for line in txt.strip().split(";"):
                if "=" not in line: continue
                d = line.split("=", 1)[1].strip('"').split("~")
                if len(d) > TX_PB and d[2]:
                    price = to_num(d[TX_PRICE])
                    if np.isnan(price): continue      # 停牌无价
                    rows[d[2].zfill(6)] = {
                        "name": d[1], "price": price,
                        "pe": to_num(d[TX_PE]), "pb": to_num(d[TX_PB]),
                        "mv": to_num(d[TX_MV]), "turn": to_num(d[TX_TURN])}
        time.sleep(0.4)
        if (i//batch+1) % 5 == 0:
            log(f"  腾讯估值进度 {i+len(chunk)}/{len(codes)}，命中 {len(rows)}")
    return rows if rows else None

def sina_snapshot_fallback(codes):
    f = get_ak_func("stock_zh_a_spot")   # 新浪全市场
    if f is None: return None
    df = with_retry(f, "新浪快照")
    if df is None: return None
    rows = {}
    cc = next((c for c in df.columns if "代码" in str(c) or "symbol" in str(c).lower()), None)
    def col(keys):
        return next((c for c in df.columns if any(k in str(c) for k in keys)), None)
    cpe = col(["市盈率", "pe"]); cpb = col(["市净率", "pb"]); cmv = col(["市值"]); cto = col(["换手"])
    for _, r in df.iterrows():
        c = str(r[cc])[-6:].zfill(6)
        rows[c] = {"name": "", "price": np.nan,
                   "pe": to_num(r[cpe]) if cpe else np.nan,
                   "pb": to_num(r[cpb]) if cpb else np.nan,
                   "mv": to_num(r[cmv]) if cmv else np.nan,
                   "turn": to_num(r[cto]) if cto else np.nan}
    return rows or None

# ==================== K线(新浪) ====================
def sina_daily(code):
    f = get_ak_func("stock_zh_a_daily")
    if f is None: return None
    pref = "sh" if code.startswith("6") else "sz"
    try:
        return with_retry(f, f"日线{code}", symbol=pref+code, adjust="qfq")
    except Exception as e:
        log(f"  [WARN]日线{code}异常 {str(e)[:80]}"); return None

_QD = None
def quantdash_klines(codes):
    """可选加速：成功返回 {code: DataFrame}，任何异常返回 None（不影响主流程）"""
    global _QD
    if not USE_QUANTDASH_KLINE: return None
    try:
        import quantdash as qd
        if _QD is None: _QD = qd.QuantDash(api_key=QUANTDASH_API_KEY)
        syms = ["CN_Stock:" + c for c in codes]
        res = _QD.klines.batch(syms, period=getattr(qd.Period, "DAY", "day"),
                               count=400, adjust="qfq", to_dataframe=True,
                               max_workers=5, batch_size=100, show_progress=False)
        if isinstance(res, dict):
            return {k.split(":")[-1]: v for k, v in res.items()}
    except Exception as e:
        log(f"  [info] QuantDash 不可用，改用新浪K线: {str(e)[:90]}")
    return None

# ==================== 因子计算 ====================
def compute_row(code, name, snap, hist):
    if snap is None: return None
    pe, pb, mv, turn = snap["pe"], snap["pb"], snap["mv"], snap["turn"]
    if np.isnan(pe) or np.isnan(pb) or np.isnan(mv) or pe <= 0 or pb <= 0: return None
    if hist is None or len(hist) < MIN_HIST_DAYS: return None
    cc = next((c for c in hist.columns if str(c).lower() == "close"), None)
    if cc is None: return None
    close = pd.to_numeric(hist[cc], errors="coerce").dropna().values
    n = len(close)
    if n < MIN_HIST_DAYS: return None
    cur = close[-1]
    lr = ((close[-21] - close[-380]) / close[-380] * 100) if n >= 380 else np.nan
    mom = ((close[-21] - close[-126]) / close[-126] * 100) if n >= 126 else np.nan
    return {"code": code, "name": name, "pe": pe, "pb": pb, "mv": mv,
            "turn": turn, "lr": lr, "mom": mom, "acc": np.nan, "sue": np.nan}

def build_scores(rows):
    df = pd.DataFrame(rows)
    df["f_vp"] = -(0.6*zscore(mad_clip(df["pe"])) + 0.4*zscore(mad_clip(df["pb"])))
    df["f_lr"] = -zscore(mad_clip(df["lr"]))
    df["f_mom"] = zscore(mad_clip(df["mom"]))
    df["f_turn"] = -zscore(mad_clip(df["turn"]))
    fc = {"VP": "f_vp", "LR": "f_lr", "MOM": "f_mom", "TURN": "f_turn"}
    ws = sum(WEIGHTS.get(k, 0) for k in fc)
    df["score"] = 0.0
    if ws > 0:
        for k, col in fc.items():
            if WEIGHTS.get(k, 0) > 0:
                df["score"] += WEIGHTS[k]/ws * df[col].fillna(0)
    return df

# ==================== 第二段：业绩报表缓存 ====================
_YJBB = None
def yjbb_cache():
    """一次(或几次)拉取业绩报表并缓存：含 净利润同比/所处行业/每股净资产/每股经营现金流/每股收益"""
    global _YJBB
    if _YJBB is not None: return _YJBB
    f = get_ak_func("stock_yjbb_em")
    if f is None: return None
    now = datetime.date.today()
    frames = []
    for y in (now.year, now.year - 1):
        for q in ("0331", "0630", "0930", "1231"):
            try:
                df = f(date=f"{y}{q}")
                if df is not None and len(df) > 0:
                    df = df.copy(); df["_report"] = f"{y}{q}"; frames.append(df)
            except Exception: pass
        if frames: break            # 拿到一个年度的数据即够(取最新报告期)
    if not frames: return None
    allf = pd.concat(frames, ignore_index=True)
    cc = next((c for c in allf.columns if "代码" in str(c)), None)
    if cc is None: return None
    allf[cc] = allf[cc].astype(str).str.zfill(6)
    allf = allf.sort_values("_report").drop_duplicates(cc, keep="last").set_index(cc)
    _YJBB = allf
    log(f"  业绩报表缓存 {len(_YJBB)} 只")
    return _YJBB

def deep_check(top10):
    log("[6/7] 第二段 Top10 财务体检(业绩报表缓存，请求量极小)...")
    tbl = yjbb_cache()
    out = []
    for s in top10:
        code = s["code"]; acc = np.nan; sue = np.nan; ind = s.get("industry", "")
        if tbl is not None and code in tbl.index:
            r = tbl.loc[code]
            def gv(keys):
                c = next((c for c in tbl.columns if all(k in str(c) for k in keys)), None)
                return r[c] if c else np.nan
            eps = to_num(gv(["每股收益"]))
            cfps = to_num(gv(["每股经营现金流量"]))
            bvps = to_num(gv(["每股净资产"]))
            if not any(np.isnan([eps, cfps, bvps])) and bvps:
                acc = (eps - cfps) / bvps      # 每股口径应计代理
            sue = to_num(gv(["净利润", "同比增长"]))
            cind = next((c for c in tbl.columns if "行业" in str(c)), None)
            if cind and not ind: ind = str(r[cind])
        out.append({**s, "acc": acc, "sue": sue, "industry": ind or "未知"})
    return out

# ==================== 推送 ====================
def send_wechat(content):
    if not WECHAT_WEBHOOK_URL:
        log("[WARN] 未配置 WECHAT_WEBHOOK_URL，跳过推送"); return False
    parts, buf = [], ""
    for line in content.split("\n"):
        if len((buf+line).encode("utf-8")) > 1800:
            parts.append(buf); buf = line + "\n"
        else: buf += line + "\n"
    if buf.strip(): parts.append(buf)
    ok = True
    for i, p in enumerate(parts, 1):
        try:
            resp = requests.post(WECHAT_WEBHOOK_URL, timeout=15,
                                 json={"msgtype": "text", "text": {"content": p}})
            ret = {}
            try: ret = resp.json()
            except Exception: pass
            if ret.get("errcode") == 0: log(f"  [OK]推送段{i}/{len(parts)}")
            else:
                log(f"  [FAIL]企微拒收段{i}: HTTP{resp.status_code} {resp.text[:160]}"); ok = False
        except Exception as e:
            log(f"  [FAIL]推送异常段{i}: {str(e)[:120]}"); ok = False
        time.sleep(1.5)
    return ok

def build_report(top10, nvalid, src):
    d = datetime.date.today().strftime("%Y-%m-%d")
    r = [f"中证800 行为金融选股 {d}",
         f"有效样本 {nvalid} 只 | 估值源:{src}",
         "因子: 价值20 反转18 动量14 冷门12 (ACC/SUE第一段缺失已归一化)",
         "-"*16]
    if not top10:
        r.append("今日无符合条件标的。"); return "\n".join(r)
    for i, s in enumerate(top10, 1):
        r.append(f"{i}. {s['name']}({s['code']}) 分{s['score']:.2f}")
        lr = s.get("lr", np.nan); mom = s.get("mom", np.nan)
        r.append(f"   PE{s['pe']:.1f} PB{s['pb']:.2f} 换手{s['turn'] if not np.isnan(s.get('turn',np.nan)) else float('nan'):.2f}% "
                 f"反转{lr:.0f}% 动量{mom:.0f}%" if not np.isnan(lr) else
                 f"   PE{s['pe']:.1f} PB{s['pb']:.2f}")
    if any(("acc" in s) for s in top10):
        r.append("-"*16); r.append("【Top10 财务体检】")
        r.append("应计代理(每股口径,越低越优,>0.08预警); 净利同比=朴素惊喜非券商SUE; 行业为定位参考非中性化")
        for i, s in enumerate(top10, 1):
            acc = s.get("acc", np.nan); sue = s.get("sue", np.nan)
            accs = "无" if np.isnan(acc) else (f"{acc:.3f}" + ("!弱" if acc > ACC_WARN else ""))
            sues = "无" if np.isnan(sue) else f"{sue:+.1f}%"
            r.append(f"{i}. {s['name']}[{s.get('industry','未知')}] 应计{accs} 同比{sues}")
    r.append("-"*16)
    r.append("纪律:等权买入,单只<=12%,单一行业<=3只")
    r.append("[!]纠错观察池非涨跌预测;严禁对接券商自动下单")
    return "\n".join(r)

# ==================== 主流程 ====================
def _main():
    log(f"=== 中证800 多因子选股 启动 {datetime.datetime.now()} | akshare {getattr(ak,'__version__','?')} ===")
    stocks = get_index_constocks()
    if not stocks:
        send_wechat("[中证800选股] 失败：成分股获取失败，所有接口不可用"); return
    codes = [c for c, _ in stocks]
    name_map = {c: n for c, n in stocks}

    log("[2/7] 估值快照(腾讯批量主源)...")
    snap = tencent_batch_quote(codes); src = "腾讯"
    if not snap or len(snap) < 30:
        log("[2/7] 腾讯不足，降级新浪快照...")
        snap2 = sina_snapshot_fallback(codes); 
        if snap2 and len(snap2) > (len(snap) if snap else 0): snap = snap2; src = "新浪"
    snap = snap or {}
    if len([v for v in snap.values() if not np.isnan(v.get('pe', np.nan))]) < 30:
        send_wechat(f"[中证800选股] 失败：估值快照不足，仅命中{len(snap)}只(腾讯/新浪均不可用)。请稍后重跑或换时段。")
        return

    log("[3/7] K线(新浪; QuantDash可选加速)...")
    qd_k = quantdash_klines(codes)
    hist_map = qd_k or {}
    need = [c for c in codes if c in snap and c not in hist_map]
    miss = 0
    for i, c in enumerate(need):
        h = sina_daily(c)
        if h is not None and len(h) >= MIN_HIST_DAYS: hist_map[c] = h
        else: miss += 1
        safe_sleep()
        if (i+1) % 100 == 0: log(f"  日线进度 {i+1}/{len(need)}，有效 {len(hist_map)}")
    log(f"  有效日线 {len(hist_map)} 只")

    log("[4/7] 第一段粗筛打分...")
    rows = []
    for c in codes:
        row = compute_row(c, name_map.get(c, snap.get(c, {}).get("name","")), snap.get(c), hist_map.get(c))
        if row: rows.append(row)
    if len(rows) < 30:
        send_wechat(f"[中证800选股] 样本不足：有效{len(rows)}只(需>=30)。请换时段重跑。")
        return
    df = build_scores(rows).sort_values("score", ascending=False).reset_index(drop=True)
    top10 = df.head(TOP_N).to_dict("records")

    if ENABLE_DEEP_CHECK: top10 = deep_check(top10)

    log("[7/7] 生成并推送...")
    rep = build_report(top10, len(rows), src)
    send_wechat(rep)
    print("\n" + rep)

def main():
    try:
        _main()
    except Exception as e:
        import traceback
        err = traceback.format_exc()
        log("[FATAL]\n" + err)
        send_wechat(f"[中证800选股] 运行异常\n{err[-800:]}")

if __name__ == "__main__":
    main()
