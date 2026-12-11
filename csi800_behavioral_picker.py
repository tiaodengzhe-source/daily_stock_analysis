# -*- coding: utf-8 -*-
"""
中证800 行为金融学选股器 (零成本 / GitHub Actions 友好)
逻辑来源: 《行为金融学交易策略与看盘方法学》
选股方向 = 冷门 + 便宜 + 跌透 + 无爆雷 (即"别人犯的错", 非热门牛股)

每日流程: 拉中证800成分 -> 取因子 -> 打分 -> 取前10 -> 推企业微信
依赖: pip install akshare pandas requests
Secrets 仅需: WECHAT_WEBHOOK_URL (必需), GEMINI_API_KEY (可选, 给前10补一句人话点评)
"""

import os
import json
import datetime
import requests
import pandas as pd

# ============ 可调权重 (书第十章: 策略会衰减, 建议每季度回看微调) ============
W_VALUE = 0.35          # 价值因子(PE/PB越低越好)
W_REVERSAL = 0.30       # 长期反转(过去18月跌越多越好)
W_COLD = 0.15           # 冷门度(换手率倍数越低越好)
PE_HIGH_PUNISH = 0.20   # PE历史分位>0.8 扣分权重
PLEDGE_PUNISH = 0.20    # 质押比例过高扣分权重
TOP_N = 10              # 选出前几名
LOOKBACK_TRADING_DAYS = 375   # ~18个月交易日(书: A股反转周期约1.5年)
MIN_TURNOVER_AMT = 5e7  # 当日成交额下限(元): 低于此剔除, 免费数据+选中也难交易
TIMEOUT = 60

# 注: 换手率/PE等为盘后延迟数据, 故本脚本设计为盘后运行(北京时间18:00),
#     与书"不适合高频短线"一致。


def get_csi800_cons():
    """中证800(000906)成分股 (代码, 名称) 列表"""
    import akshare as ak
    df = ak.index_stock_cons_csindex(symbol="000906")
    col = "成分券代码" if "成分券代码" in df.columns else df.columns[1]
    namecol = "成分券名称" if "成分券名称" in df.columns else df.columns[2]
    codes = df[[col, namecol]].dropna().values.tolist()
    return [(str(c).zfill(6), n) for c, n in codes]


def get_spot():
    """全市场快照(最新价/换手率/PE/PB/成交额/名称) - 盘后取当日收盘值"""
    import akshare as ak
    df = ak.stock_zh_a_spot_em()
    df = df.rename(columns=lambda c: str(c).strip())
    return df


def get_hist_return(codes):
    """计算过去LOOKBACK交易日收益率(反转因子)。逐票取区间首尾收盘价。"""
    import akshare as ak
    res = {}
    for c in codes:
        try:
            hist = ak.stock_zh_a_hist(symbol=c, period="daily", adjust="")
            hist = hist.tail(LOOKBACK_TRADING_DAYS)
            if len(hist) > 50:
                res[c] = (hist["收盘"].iloc[-1] / hist["收盘"].iloc[0]) - 1
            else:
                res[c] = None
        except Exception:
            res[c] = None
    return res


def get_pledge_map():
    """全市场股权质押比例(越高越危险) 接口: stock_gpzy_pledge_ratio_em"""
    import akshare as ak
    m = {}
    try:
        df = ak.stock_gpzy_pledge_ratio_em(date=datetime.date.today().strftime("%Y%m%d"))
        for _, row in df.iterrows():
            m[str(row["股票代码"]).zfill(6)] = float(row.get("质押比例", 0) or 0)
    except Exception:
        pass
    return m


def get_recent_lhb_codes():
    """近5日龙虎榜代码集合(博傻/羊群惩罚)"""
    import akshare as ak
    s = set()
    try:
        for d in range(5):
            day = (datetime.date.today() - datetime.timedelta(days=d)).strftime("%Y%m%d")
            try:
                df = ak.stock_lhb_detail_em(start_date=day, end_date=day)
                s |= set(df["代码"].astype(str).str.zfill(6).tolist())
            except Exception:
                continue
    except Exception:
        pass
    return s


def pct_rank_lower_better(s):
    """百分位排名: 值越小 -> 分越高(0~1)"""
    return s.rank(ascending=True, pct=True)


def build_and_score():
    cons = get_csi800_cons()
    code_set = {c for c, _ in cons}

    spot = get_spot()
    spot["代码"] = spot["代码"].astype(str).str.zfill(6)
    spot = spot[spot["代码"].isin(code_set)].copy()

    # 硬剔除: ST / *ST
    spot = spot[~spot["名称"].str.contains("ST", na=False)]

    # 硬剔除: 成交额过低(无法交易)
    if "成交额" in spot.columns:
        spot = spot[spot["成交额"].astype(float) >= MIN_TURNOVER_AMT]

    for c in ["市盈率-动态", "市净率", "换手率", "成交额"]:
        if c in spot.columns:
            spot[c] = pd.to_numeric(spot[c], errors="coerce")

    # 剔除PE/PB缺失或非正异常值
    spot = spot[(spot["市盈率-动态"] > 0) & (spot["市净率"] > 0)]

    # 价值分(PE/PB越低越好)
    pe_pct = pct_rank_lower_better(spot["市盈率-动态"])
    pb_pct = pct_rank_lower_better(spot["市净率"])
    spot["value_score"] = (pe_pct + pb_pct) / 2

    # 反转分(过去18月跌越多越好)
    ret_map = get_hist_return(spot["代码"].tolist())
    spot["ret18"] = spot["代码"].map(ret_map)
    spot = spot.dropna(subset=["ret18"])
    spot["rev_score"] = pct_rank_lower_better(spot["ret18"])

    # 冷门分(换手率越低越好)
    if "换手率" in spot.columns:
        spot["cold_score"] = pct_rank_lower_better(-spot["换手率"])
    else:
        spot["cold_score"] = 0.5

    # 惩罚: PE高估(用全池PE分位近似)
    pe_pctl = spot["市盈率-动态"].rank(pct=True)
    spot["pe_punish"] = pe_pctl.clip(0.8, 1.0).apply(lambda v: (v - 0.8) / 0.2 * PE_HIGH_PUNISH)

    # 惩罚: 质押比例高
    pledge = get_pledge_map()
    spot["pledge"] = spot["代码"].map(pledge).fillna(0)
    spot["pl_punish"] = spot["pledge"].clip(0, 60).apply(lambda v: v / 60 * PLEDGE_PUNISH)

    # 剔除: 近期龙虎榜(博傻/羊群高发, 按书"不接最后一棒")
    lhb = get_recent_lhb_codes()
    spot = spot[~spot["代码"].isin(lhb)]

    # 合成综合分
    spot["final_score"] = (
        W_VALUE * spot["value_score"]
        + W_REVERSAL * spot["rev_score"]
        + W_COLD * spot["cold_score"]
        - spot["pe_punish"]
        - spot["pl_punish"]
    )

    top = spot.sort_values("final_score", ascending=False).head(TOP_N)
    return top


def gen_ai_comment(top, api_key):
    """可选: 给前10各补一句人话点评(强调纪律提醒, 非买卖指令)"""
    if not api_key:
        return {r["代码"]: "" for _, r in top.iterrows()}
    df_txt = chr(10).join(
        "%s %s PE=%.1f PB=%.2f 过去18月=%.1f%% 换手=%.2f%% 质押=%.1f%%" % (
            r["代码"], r["名称"], r["市盈率-动态"], r["市净率"],
            r["ret18"] * 100, float(r.get("换手率", 0) or 0), float(r.get("pledge", 0) or 0))
        for _, r in top.iterrows()
    )
    prompt = (
        "你是行为金融学复盘助手。以下是按'冷门+便宜+跌透+无爆雷'选出的纠错观察池(非牛股, 非买卖指令)。"
        "对每只给一句话点评, 必须强调这是纪律观察清单, 需结合长期与分散, 不得给明天涨跌预测。"
        "列表:\n" + df_txt
    )
    try:
        url = ("https://generativelanguage.googleapis.com/v1beta/models/"
               "gemini-1.5-flash:generateContent?key=" + api_key)
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=TIMEOUT)
        txt = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        try:
            return json.loads(txt)
        except Exception:
            return {rr["代码"]: txt[:80] for _, rr in top.iterrows()}
    except Exception:
        return {rr["代码"]: "" for _, rr in top.iterrows()}


def push_wechat(top, comments):
    url = os.getenv("WECHAT_WEBHOOK_URL")
    if not url:
        print("未配置 WECHAT_WEBHOOK_URL, 仅打印结果")
        print(top[["代码", "名称", "市盈率-动态", "市净率", "ret18", "final_score"]].to_string())
        return
    today = datetime.date.today().strftime("%Y-%m-%d")
    lines = ["【中证800 行为金融学 纠错观察榜】" + today,
             "本榜为'冷门+便宜+跌透+无爆雷'的纪律观察清单, 非牛股, 非买卖指令。", ""]
    for i, (_, r) in enumerate(top.iterrows(), 1):
        c = comments.get(r["代码"], "")
        seg = "%d. %s(%s) 综合分%.3f" % (i, r["名称"], r["代码"], r["final_score"])
        seg += "  PE%.1f PB%.2f 18月%.1f%% 质押%.1f%%" % (
            r["市盈率-动态"], r["市净率"], r["ret18"] * 100, float(r.get("pledge", 0) or 0))
        if c:
            seg += "  AI: " + str(c)
        lines.append(seg)
    lines.append("")
    lines.append("纪律提醒: 处置效应卖预期最差那只 | 不追涨停 | 上榜即警 | 策略会衰减需季度回看")

    # 企业微信单条约4096字节上限, 按行切片发送(限流: 每分钟<=20条)
    max_bytes = 3500
    chunks, cur = [], ""
    for ln in lines:
        if len((cur + ln).encode("utf-8")) > max_bytes:
            chunks.append(cur)
            cur = ln + chr(10)
        else:
            cur += ln + chr(10)
    if cur:
        chunks.append(cur)
    for ch in chunks:
        try:
            requests.post(url, json={"msgtype": "text", "text": {"content": ch}}, timeout=30)
        except Exception as e:
            print("推送失败:", e)


if __name__ == "__main__":
    top = build_and_score()
    comments = gen_ai_comment(top, os.getenv("GEMINI_API_KEY"))
    push_wechat(top, comments)
    print("完成, 选出:", top["代码"].tolist())
