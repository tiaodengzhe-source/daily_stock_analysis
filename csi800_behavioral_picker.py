import akshare as ak
import pandas as pd
import requests
import os
import time
import random
from datetime import datetime

# ================= 配置区域 =================
# 企业微信 Webhook 地址（从环境变量读取）
WECHAT_WEBHOOK_URL = os.environ.get("WECHAT_WEBHOOK_URL")

# 策略权重（可根据你的偏好调整）
W_VALUE = 40      # 价值因子权重（越便宜分越高）
W_REVERSAL = 30   # 反转因子权重（跌得越狠分越高）
W_COLD = 30       # 冷门因子权重（换手率越低分越高）

# 运行参数
TOP_N = 10        # 选出前几只
SLEEP_MIN = 1     # 最小休眠时间(秒)
SLEEP_MAX = 3     # 最大休眠时间(秒)
RETRY_TIMES = 3   # 失败重试次数

# ================= 核心函数 =================

def safe_sleep():
    """随机休眠，防止被封IP"""
    t = random.uniform(SLEEP_MIN, SLEEP_MAX)
    time.sleep(t)

def get_index_constocks():
    """获取中证800成分股列表"""
    print("📥 正在获取中证800成分股列表...")
    try:
        # 使用中证指数官网接口，比较稳定
        df = ak.index_stock_cons_csindex(symbol="000906")
        # 只保留代码和名称
        stocks = df[['成分券代码', '成分券名称']].values.tolist()
        print(f"✅ 成功获取 {len(stocks)} 只成分股")
        return stocks
    except Exception as e:
        print(f"❌ 获取成分股失败: {e}")
        return []

def get_stock_data(code):
    """
    获取单只股票的关键数据 (使用新浪接口，防封)
    返回: dict(pe, pb, turnover, change_18m) 或 None
    """
    for attempt in range(RETRY_TIMES):
        try:
            # 1. 获取实时行情 (PE, PB, 换手率) - 新浪源
            # 注意：新浪代码需要加前缀 sh 或 sz
            prefix = "sh" if code.startswith('6') else "sz"
            symbol = f"{prefix}{code}"
            
            # 获取实时快照
            df_spot = ak.stock_zh_a_spot()
            row = df_spot[df_spot['代码'] == symbol]
            
            if row.empty:
                return None
                
            pe = float(row['市盈率'].values[0]) if pd.notna(row['市盈率'].values[0]) else 9999
            pb = float(row['市净率'].values[0]) if pd.notna(row['市净率'].values[0]) else 9999
            turnover = float(row['换手率'].values[0]) if pd.notna(row['换手率'].values[0]) else 0
            
            # 2. 获取历史行情 (计算18个月涨跌幅) - 新浪源
            # 只取最近400天数据即可覆盖18个月
            df_hist = ak.stock_zh_a_daily(symbol=symbol, adjust="qfq")
            if len(df_hist) < 300: # 数据太少，可能是次新股
                return None
            
            # 计算18个月(约380个交易日)前的价格
            # 如果不足380天，就用最早的价格
            past_idx = max(0, len(df_hist) - 380)
            past_close = df_hist['close'].iloc[past_idx]
            current_close = df_hist['close'].iloc[-1]
            
            change_18m = (current_close - past_close) / past_close * 100
            
            return {
                'pe': pe,
                'pb': pb,
                'turnover': turnover,
                'change_18m': change_18m
            }
            
        except Exception as e:
            if attempt < RETRY_TIMES - 1:
                print(f"  ⚠️ {code} 获取失败(第{attempt+1}次)，重试中...")
                time.sleep(5) # 重试前多等一会儿
            else:
                print(f"  ❌ {code} 获取彻底失败: {e}")
                return None
    
    return None

def calculate_score(data):
    """
    根据行为金融学策略打分
    逻辑：便宜(低PE/PB) + 跌透(18月跌幅大) + 冷门(低换手)
    """
    score = 0
    
    # 1. 价值因子 (PE/PB 越低越好)
    # 假设 PE < 20, PB < 2 为优秀
    if 0 < data['pe'] < 20: score += W_VALUE * 0.6
    elif 20 <= data['pe'] < 40: score += W_VALUE * 0.3
    
    if 0 < data['pb'] < 1.5: score += W_VALUE * 0.4
    elif 1.5 <= data['pb'] < 3: score += W_VALUE * 0.2
    
    # 2. 反转因子 (过去18个月跌得越狠越好)
    # 跌幅超过 30% 给满分，跌 10% 给半分
    if data['change_18m'] < -30: score += W_REVERSAL
    elif data['change_18m'] < -10: score += W_REVERSAL * 0.5
    
    # 3. 冷门因子 (换手率越低越好，避开热门)
    # 换手率 < 1% 视为极度冷门
    if data['turnover'] < 1.0: score += W_COLD
    elif data['turnover'] < 3.0: score += W_COLD * 0.5
    
    return score

def send_wechat_message(content):
    """发送企业微信消息"""
    if not WECHAT_WEBHOOK_URL:
        print("⚠️ 未配置 WECHAT_WEBHOOK_URL，跳过推送")
        return
        
    data = {
        "msgtype": "text",
        "text": {"content": content}
    }
    try:
        requests.post(WECHAT_WEBHOOK_URL, json=data)
        print("🚀 消息已推送到企业微信")
    except Exception as e:
        print(f"❌ 推送失败: {e}")

# ================= 主程序 =================

def main():
    print(f"🚀 开始运行中证800行为金融学选股策略... 时间: {datetime.now()}")
    
    # 1. 获取股票池
    stocks = get_index_constocks()
    if not stocks:
        send_wechat_message("❌ 选股失败：无法获取成分股列表")
        return

    results = []
    total = len(stocks)
    
    # 2. 循环抓取数据 (慢速模式)
    for i, (code, name) in enumerate(stocks):
        print(f"[{i+1}/{total}] 正在分析: {code} {name} ...")
        
        # 获取数据
        data = get_stock_data(code)
        
        if data:
            score = calculate_score(data)
            results.append({
                'code': code,
                'name': name,
                'score': score,
                'pe': data['pe'],
                'change': data['change_18m']
            })
        
        # 关键：每次循环都休眠，防止被封
        safe_sleep()
        
        # 每处理50只打印一次进度，防止日志超时
        if (i+1) % 50 == 0:
            print(f"--- 已完成 {i+1} 只 ---")

    # 3. 排序取前N
    results.sort(key=lambda x: x['score'], reverse=True)
    top_stocks = results[:TOP_N]
    
    # 4. 生成报告
    report = f"📊 中证800 行为金融学选股报告\n"
    report += f"📅 日期: {datetime.now().strftime('%Y-%m-%d')}\n"
    report += f"--------------------------------\n"
    
    if not top_stocks:
        report += "今日无符合条件的股票。"
    else:
        for idx, s in enumerate(top_stocks):
            report += f"{idx+1}. {s['name']} ({s['code']})\n"
            report += f"   得分: {s['score']:.1f} | PE: {s['pe']:.2f} | 18月涨跌: {s['change']:.2f}%\n"
            
    report += "--------------------------------\n"
    report += "💡 策略逻辑: 寻找被市场冷落的低估值、超跌标的。\n"
    report += "⚠️ 风险提示: 仅供复盘参考，不构成投资建议。"
    
    print("\n" + report)
    
    # 5. 推送
    send_wechat_message(report)

if __name__ == "__main__":
    main()
