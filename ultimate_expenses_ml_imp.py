from flask import Flask, request, redirect, session, jsonify
import sqlite3
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os, datetime, warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)
app.secret_key = "expenseai_ultra_2024"
DB  = "expenseai.db"
os.makedirs("static", exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  DESIGN SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════
CSS = """
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#07070e;--surface:#0f0f1a;--card:#141422;
  --border:#232338;--border2:#2e2e50;
  --p:#8b7cf8;--p2:#a78bfa;--p3:#c4b5fd;
  --acc1:#f472b6;--acc2:#34d399;--acc3:#fbbf24;--acc4:#60a5fa;
  --tx:#eeeef5;--tx2:#a0a0c0;--tx3:#60607a;
  --danger:#f87171;--success:#34d399;--warn:#fbbf24;
  --font:'DM Sans',sans-serif;--mono:'DM Mono',monospace;--display:'Syne',sans-serif;
  --r:14px;--r2:10px;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--tx);font-family:var(--font);font-size:15px;line-height:1.6;
  background-image:
    radial-gradient(ellipse 100% 60% at 50% -10%,rgba(139,124,248,.1) 0%,transparent 60%),
    radial-gradient(ellipse 50% 40% at 90% 90%,rgba(244,114,182,.06) 0%,transparent 50%);
  min-height:100vh}
.nav{display:flex;align-items:center;justify-content:space-between;padding:0 40px;height:64px;
  background:rgba(15,15,26,.85);backdrop-filter:blur(24px);border-bottom:1px solid var(--border);
  position:sticky;top:0;z-index:200}
.nav-logo{font-family:var(--display);font-weight:800;font-size:1.1rem;
  background:linear-gradient(135deg,var(--p2),var(--acc1));
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.nav-links{display:flex;gap:4px}
.nav-links a{color:var(--tx2);text-decoration:none;font-size:.85rem;font-weight:500;
  padding:7px 14px;border-radius:8px;transition:all .2s}
.nav-links a:hover{background:rgba(139,124,248,.1);color:var(--tx)}
.nav-links a.active{background:rgba(139,124,248,.15);color:var(--p2)}
.wrap{max-width:1160px;margin:0 auto;padding:40px 24px}
.page-title{font-family:var(--display);font-size:2rem;font-weight:800;letter-spacing:-.8px;margin-bottom:4px}
.page-sub{color:var(--tx2);font-size:.9rem;margin-bottom:36px}
.g2{display:grid;gap:18px;grid-template-columns:repeat(2,1fr)}
.g3{display:grid;gap:18px;grid-template-columns:repeat(3,1fr)}
.g4{display:grid;gap:18px;grid-template-columns:repeat(4,1fr)}
@media(max-width:900px){.g4{grid-template-columns:repeat(2,1fr)}.g3{grid-template-columns:repeat(2,1fr)}}
@media(max-width:600px){.g4,.g3,.g2{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--border);border-radius:var(--r);padding:24px;transition:border-color .2s,transform .2s}
.card:hover{border-color:var(--border2)}
.sc{position:relative;overflow:hidden}
.sc::after{content:'';position:absolute;top:-20px;right:-20px;width:90px;height:90px;
  border-radius:50%;background:var(--glow,rgba(139,124,248,.1));filter:blur(25px);pointer-events:none}
.sc-label{font-size:.72rem;text-transform:uppercase;letter-spacing:1.2px;color:var(--tx3);margin-bottom:10px;font-weight:600}
.sc-val{font-family:var(--mono);font-size:1.9rem;font-weight:500;letter-spacing:-1px}
.sc-sub{font-size:.78rem;color:var(--tx2);margin-top:6px}
.prog-track{background:rgba(255,255,255,.06);border-radius:20px;height:5px;margin-top:8px;overflow:hidden}
.prog-fill{height:100%;border-radius:20px;transition:width .6s}
.fg{margin-bottom:15px}
.fg label{display:block;font-size:.78rem;color:var(--tx2);margin-bottom:5px;font-weight:500;letter-spacing:.3px}
input,select{width:100%;background:var(--surface);border:1px solid var(--border);color:var(--tx);
  padding:10px 13px;border-radius:var(--r2);font-family:var(--font);font-size:.88rem;outline:none;
  transition:border-color .2s,box-shadow .2s;-webkit-appearance:none}
input:focus,select:focus{border-color:var(--p);box-shadow:0 0 0 3px rgba(139,124,248,.12)}
select option{background:var(--card)}
.btn{display:inline-flex;align-items:center;gap:7px;padding:10px 20px;border-radius:var(--r2);
  border:none;cursor:pointer;font-family:var(--font);font-size:.88rem;font-weight:600;
  transition:all .2s;text-decoration:none;white-space:nowrap}
.btn-p{background:linear-gradient(135deg,var(--p),#6b5ce7);color:#fff;box-shadow:0 4px 18px rgba(139,124,248,.3)}
.btn-p:hover{transform:translateY(-1px);box-shadow:0 6px 24px rgba(139,124,248,.4)}
.btn-g{background:transparent;border:1px solid var(--border2);color:var(--tx2)}
.btn-g:hover{border-color:var(--p);color:var(--tx)}
.btn-sm{padding:7px 14px;font-size:.8rem}
.w100{width:100%;justify-content:center}
.badge{display:inline-flex;align-items:center;padding:3px 10px;border-radius:20px;font-size:.72rem;font-weight:600;letter-spacing:.3px}
.b-p{background:rgba(139,124,248,.15);color:var(--p2)}
.b-s{background:rgba(52,211,153,.15);color:var(--success)}
.b-d{background:rgba(248,113,113,.15);color:var(--danger)}
.b-w{background:rgba(251,191,36,.15);color:var(--warn)}
.b-b{background:rgba(96,165,250,.15);color:var(--acc4)}
.tbl-wrap{overflow-x:auto;border-radius:var(--r2);border:1px solid var(--border)}
table{width:100%;border-collapse:collapse}
thead tr{background:rgba(139,124,248,.06)}
th{padding:11px 15px;text-align:left;font-size:.72rem;text-transform:uppercase;letter-spacing:.8px;color:var(--tx3);font-weight:600}
td{padding:11px 15px;font-size:.85rem;border-top:1px solid var(--border)}
tbody tr:hover{background:rgba(255,255,255,.018)}
.alert{padding:13px 16px;border-radius:var(--r2);margin-bottom:18px;font-size:.88rem;display:flex;align-items:flex-start;gap:10px}
.al-d{background:rgba(248,113,113,.08);border:1px solid rgba(248,113,113,.25);color:#fca5a5}
.al-s{background:rgba(52,211,153,.08);border:1px solid rgba(52,211,153,.25);color:#6ee7b7}
.al-i{background:rgba(139,124,248,.08);border:1px solid rgba(139,124,248,.25);color:var(--p3)}
.al-w{background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.25);color:#fcd34d}
.auth-bg{min-height:100vh;display:flex;align-items:center;justify-content:center;
  background-image:radial-gradient(ellipse 80% 60% at 50% 30%,rgba(139,124,248,.13) 0%,transparent 65%)}
.auth-box{width:100%;max-width:420px;padding:40px}
.auth-title{font-family:var(--display);font-size:1.9rem;font-weight:800;margin-bottom:4px}
.auth-sub{color:var(--tx2);font-size:.88rem;margin-bottom:30px}
.chip{display:inline-block;padding:2px 10px;border-radius:20px;font-size:.76rem;font-weight:600}
.ch-food{background:rgba(251,191,36,.12);color:#fcd34d}
.ch-transport{background:rgba(52,211,153,.12);color:#6ee7b7}
.ch-entertainment{background:rgba(244,114,182,.12);color:#f9a8d4}
.ch-shopping{background:rgba(139,124,248,.12);color:var(--p3)}
.ch-health{background:rgba(96,165,250,.12);color:#93c5fd}
.ch-utilities{background:rgba(251,146,60,.12);color:#fdba74}
.ch-other{background:rgba(100,100,140,.15);color:#9090b8}
.ic{background:linear-gradient(135deg,rgba(139,124,248,.07),rgba(244,114,182,.04));
  border:1px solid rgba(139,124,248,.2);border-radius:var(--r);padding:20px;margin-bottom:16px}
.ic-icon{font-size:1.6rem;margin-bottom:8px}
.ic-title{font-weight:700;margin-bottom:5px;font-size:.95rem}
.ic-body{font-size:.85rem;color:var(--tx2);line-height:1.65}
.sh{display:flex;align-items:center;justify-content:space-between;margin-bottom:18px}
.sh-title{font-family:var(--display);font-size:1rem;font-weight:700}
.mt16{margin-top:16px}.mt24{margin-top:24px}.mb16{margin-bottom:16px}.mb24{margin-bottom:24px}
.divider{text-align:center;color:var(--tx3);font-size:.8rem;margin:14px 0;position:relative}
.divider::before{content:'';position:absolute;top:50%;left:0;right:0;height:1px;background:var(--border)}
.divider span{background:var(--card);position:relative;padding:0 12px}
.mono{font-family:var(--mono)}
/* ── Bill Split extras ── */
.member-tag{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;
  border-radius:20px;background:rgba(139,124,248,.12);border:1px solid rgba(139,124,248,.2);
  color:var(--p2);font-size:.8rem;font-weight:600;margin:3px}
.settle-card{display:flex;align-items:center;justify-content:space-between;
  padding:14px 18px;background:var(--surface);border:1px solid var(--border);
  border-radius:var(--r2);margin-bottom:10px}
.settle-from{color:var(--danger);font-weight:600}
.settle-to{color:var(--success);font-weight:600}
.settle-amt{font-family:var(--mono);font-size:1rem;color:var(--acc3);font-weight:500}
.group-card{display:block;text-decoration:none;padding:20px 24px;
  background:var(--card);border:1px solid var(--border);border-radius:var(--r);
  transition:border-color .2s,transform .2s;margin-bottom:12px}
.group-card:hover{border-color:var(--p);transform:translateX(4px)}
.group-name{font-family:var(--display);font-size:1.05rem;font-weight:700;color:var(--tx);margin-bottom:4px}
.group-meta{font-size:.8rem;color:var(--tx3)}
.bal-pos{color:var(--success)}
.bal-neg{color:var(--danger)}
.bal-zero{color:var(--tx3)}
</style>
"""

def NAV(user, active=""):
    # Added "split" page to navigation
    links=[("dashboard","Dashboard"),("analytics","Analytics"),
           ("ml-insights","🤖 ML Insights"),("recurring","Recurring"),
           ("split","🤝 Split"),("settings","Settings")]
    items="".join(f'<a href="/{s}" class="{"active" if s==active else ""}">{l}</a>' for s,l in links)
    return f'<nav class="nav"><span class="nav-logo">💸 ExpenseAI</span><div class="nav-links">{items}<a href="/logout" style="color:var(--tx3);margin-left:8px">Logout ({user})</a></div></nav>'

def chip(cat):
    cls={"food":"ch-food","transport":"ch-transport","entertainment":"ch-entertainment",
         "shopping":"ch-shopping","health":"ch-health","utilities":"ch-utilities"}.get((cat or "").lower(),"ch-other")
    return f'<span class="chip {cls}">{cat}</span>'

def badge(txt, k="p"): return f'<span class="badge b-{k}">{txt}</span>'
def alrt(msg, k="i"): return f'<div class="alert al-{k}">{msg}</div>'

# ═══════════════════════════════════════════════════════════════════════════════
#  DATABASE
# ═══════════════════════════════════════════════════════════════════════════════
def init_db():
    conn=sqlite3.connect(DB); c=conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY,username TEXT UNIQUE,password TEXT,
        budget REAL DEFAULT 0,savings_goal REAL DEFAULT 0,currency TEXT DEFAULT '₹')""")
    c.execute("""CREATE TABLE IF NOT EXISTS expenses(
        id INTEGER PRIMARY KEY,user_id INTEGER,amount REAL,
        category TEXT,date TEXT,note TEXT DEFAULT '',is_anomaly INTEGER DEFAULT 0)""")
    c.execute("""CREATE TABLE IF NOT EXISTS recurring(
        id INTEGER PRIMARY KEY,user_id INTEGER,amount REAL,
        category TEXT,frequency TEXT,next_date TEXT,note TEXT DEFAULT '')""")
    # ── Bill Split Tables ──────────────────────────────────────────────────────
    c.execute("""CREATE TABLE IF NOT EXISTS groups(
        id INTEGER PRIMARY KEY,
        name TEXT,
        created_by INTEGER,
        created_at TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS group_members(
        id INTEGER PRIMARY KEY,
        group_id INTEGER,
        user_id INTEGER,
        name TEXT)""")
    c.execute("""CREATE TABLE IF NOT EXISTS split_expenses(
        id INTEGER PRIMARY KEY,
        group_id INTEGER,
        paid_by_user_id INTEGER,
        paid_by_name TEXT,
        amount REAL,
        description TEXT,
        date TEXT,
        split_type TEXT DEFAULT 'equal')""")
    c.execute("""CREATE TABLE IF NOT EXISTS split_shares(
        id INTEGER PRIMARY KEY,
        expense_id INTEGER,
        member_name TEXT,
        share_amount REAL,
        is_paid INTEGER DEFAULT 0)""")
    conn.commit(); conn.close()
init_db()

def udf(uid):
    conn=sqlite3.connect(DB)
    df=pd.read_sql_query("SELECT * FROM expenses WHERE user_id=?",conn,params=(uid,))
    conn.close()
    if not df.empty:
        df["date"]=pd.to_datetime(df["date"])
        df["amount"]=pd.to_numeric(df["amount"])
    return df

def get_user(uid):
    conn=sqlite3.connect(DB); c=conn.cursor()
    c.execute("SELECT budget,savings_goal,currency FROM users WHERE id=?",(uid,))
    row=c.fetchone(); conn.close()
    return {"budget":row[0],"goal":row[1],"cur":row[2] or "₹"}

# ═══════════════════════════════════════════════════════════════════════════════
#  ML ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
CATS=["Food","Transport","Entertainment","Shopping","Health","Utilities","Other"]
KEYWORDS={
    "Food":["food","lunch","dinner","breakfast","restaurant","coffee","pizza","burger","swiggy","zomato","grocery","groceries","milk","bread","snack","cafe","eat"],
    "Transport":["uber","ola","metro","bus","taxi","fuel","petrol","train","flight","cab","auto","parking","toll","rapido"],
    "Entertainment":["movie","netflix","spotify","prime","game","concert","party","bar","pub","theatre","show","hotstar","disney","youtube","gaming"],
    "Shopping":["amazon","flipkart","myntra","clothes","shoes","mall","buy","purchase","meesho","ajio","nykaa","order"],
    "Health":["doctor","medicine","pharmacy","gym","hospital","clinic","health","yoga","fitness","lab","dental"],
    "Utilities":["electricity","water","rent","wifi","internet","phone","recharge","bill","gas","broadband","jio","airtel"],
}

def suggest_category(note):
    n=note.lower()
    scores={cat:sum(1 for k in kws if k in n) for cat,kws in KEYWORDS.items()}
    best=max(scores,key=scores.get)
    return best if scores[best]>0 else "Other"

def run_anomaly(df):
    if len(df)<5: return np.zeros(len(df),dtype=int)
    X=np.column_stack([df["amount"].values, df["date"].dt.dayofweek.values])
    iso=IsolationForest(contamination=0.1,random_state=42)
    return (iso.fit_predict(StandardScaler().fit_transform(X))==-1).astype(int)

def linear_forecast(df):
    if len(df)<3: return None,None
    df2=df.copy(); df2["month"]=df2["date"].dt.to_period("M")
    monthly=df2.groupby("month")["amount"].sum().reset_index()
    monthly["idx"]=range(len(monthly))
    if len(monthly)<2: return None,None
    X,y=monthly[["idx"]].values,monthly["amount"].values
    m=LinearRegression().fit(X,y)
    pred=float(m.predict([[len(monthly)]])[0])
    return max(0,pred),round(max(0,m.score(X,y))*100,1)

def gbm_forecast(df):
    if len(df)<10: return None
    df2=df.copy()
    df2["month_num"]=df2["date"].dt.to_period("M").apply(lambda x:x.ordinal)
    df2["dow"]=df2["date"].dt.dayofweek
    df2["dom"]=df2["date"].dt.day
    X,y=df2[["month_num","dow","dom"]].values,df2["amount"].values
    m=GradientBoostingRegressor(n_estimators=100,random_state=42)
    m.fit(X,y)
    next_mo=pd.Period(datetime.datetime.now(),"M").ordinal+1
    return max(0,float(m.predict([[next_mo,3,15]])[0]))

def lstm_forecast(df,periods=3):
    if not TF_AVAILABLE or len(df)<10: return []
    try:
        df2=df.copy(); df2["month"]=df2["date"].dt.to_period("M")
        monthly=df2.groupby("month")["amount"].sum().values.astype(float)
        if len(monthly)<4: return []
        sc=StandardScaler(); scaled=sc.fit_transform(monthly.reshape(-1,1))
        sq=min(3,len(scaled)-1)
        X,y=[],[]
        for i in range(len(scaled)-sq):
            X.append(scaled[i:i+sq]); y.append(scaled[i+sq])
        X,y=np.array(X),np.array(y)
        mdl=Sequential([LSTM(32,input_shape=(sq,1)),Dropout(0.2),Dense(1)])
        mdl.compile(optimizer="adam",loss="mse")
        mdl.fit(X,y,epochs=40,verbose=0)
        seq=scaled[-sq:].reshape(1,sq,1); preds=[]
        for _ in range(periods):
            p=mdl.predict(seq,verbose=0)[0]
            preds.append(float(sc.inverse_transform(p.reshape(1,-1))[0][0]))
            seq=np.roll(seq,-1,axis=1); seq[0,-1,0]=p
        return [max(0,v) for v in preds]
    except: return []

def cluster_analysis(df):
    if len(df)<8: return []
    df2=df.copy(); df2["dow"]=df2["date"].dt.dayofweek; df2["month"]=df2["date"].dt.month
    X=StandardScaler().fit_transform(df2[["amount","dow","month"]].values)
    k=min(3,len(df)//3)
    labels=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(X)
    icons=["💰","💵","🪙"]; lbls=["High Spender","Moderate","Low Spend"]; results=[]
    for i in range(k):
        mask=labels==i
        results.append({"count":int(mask.sum()),"avg":round(float(df2[mask]["amount"].mean()),2),
                         "total":round(float(df2[mask]["amount"].sum()),2),"icon":icons[i],"lbl":lbls[i]})
    return sorted(results,key=lambda x:-x["avg"])

def savings_tips(df,budget,goal,cur):
    tips=[]
    if df.empty: return tips
    total=df["amount"].sum()
    if budget>0 and total>budget*.9:
        tips.append(("🚨","d",f"You've used <b>{total/budget*100:.0f}%</b> of your budget. Reduce spending now."))
    cat_t=df.groupby("category")["amount"].sum().sort_values(ascending=False)
    top,topv=cat_t.index[0],cat_t.iloc[0]
    tips.append(("🎯","i",f"Top spend: <b>{top}</b> at {cur}{topv:,.0f}. A 10% cut saves {cur}{topv*.1:,.0f}/month."))
    weekend=df[df["date"].dt.dayofweek>=5]["amount"].sum()
    weekday=df[df["date"].dt.dayofweek<5]["amount"].sum()
    if weekday>0 and weekend/weekday>.4:
        tips.append(("📅","w",f"Weekend spending ({cur}{weekend:,.0f}) is high vs weekdays. Set a weekend budget."))
    if goal>0 and budget>0:
        saved=budget-total
        if saved>0:
            tips.append(("🏆","s",f"Saving {cur}{saved:,.0f}/month → reach {cur}{goal:,.0f} goal in ~{goal/saved:.0f} months."))
        else:
            tips.append(("⚠️","d","Currently overspending — no progress toward savings goal."))
    n_anom=int(df["is_anomaly"].sum()) if "is_anomaly" in df else 0
    if n_anom>0:
        tips.append(("🤖","i",f"ML flagged <b>{n_anom}</b> anomalous transaction(s). Review them for errors."))
    return tips

# ═══════════════════════════════════════════════════════════════════════════════
#  CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
BG="#0f0f1a"; GRID="#1e1e30"
PAL=["#8b7cf8","#f472b6","#34d399","#fbbf24","#60a5fa","#fb923c","#a78bfa"]

def _ax(w,h):
    fig,ax=plt.subplots(figsize=(w,h))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.spines["left"].set_color(GRID)
    ax.tick_params(colors="#60607a",labelsize=8)
    return fig,ax

def chart_pie(df,uid):
    data=df.groupby("category")["amount"].sum()
    fig,ax=plt.subplots(figsize=(5,4.5)); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.pie(data.values,labels=data.index,autopct="%1.1f%%",colors=PAL[:len(data)],
           startangle=90,wedgeprops=dict(width=.65,edgecolor=BG,linewidth=2))
    ax.set_title("Spending by Category",color="#eeeef5",fontsize=12,fontweight="bold",pad=16)
    for t in ax.texts: t.set_color("#a0a0c0"); t.set_fontsize(8.5)
    plt.tight_layout()
    plt.savefig(f"static/pie_{uid}.png",dpi=110,bbox_inches="tight",facecolor=BG); plt.close()

def chart_line(df,uid):
    daily=df.groupby("date")["amount"].sum()
    fig,ax=_ax(9,3.8)
    ax.plot(daily.index,daily.values,color=PAL[0],lw=2)
    ax.fill_between(daily.index,daily.values,alpha=.1,color=PAL[0])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b")); plt.xticks(rotation=30)
    ax.set_title("Daily Expenses",color="#eeeef5",fontsize=12,fontweight="bold")
    ax.grid(axis="y",color=GRID,linewidth=.5)
    plt.tight_layout()
    plt.savefig(f"static/line_{uid}.png",dpi=110,bbox_inches="tight",facecolor=BG); plt.close()

def chart_bar(df,uid):
    df2=df.copy(); df2["month"]=df2["date"].dt.to_period("M").astype(str)
    monthly=df2.groupby("month")["amount"].sum().tail(7)
    fig,ax=_ax(9,3.8)
    ax.bar(range(len(monthly)),monthly.values,color=PAL[:len(monthly)],edgecolor=BG,linewidth=1.5,width=.6)
    ax.set_xticks(range(len(monthly))); ax.set_xticklabels(monthly.index,rotation=30)
    ax.set_title("Monthly Spending",color="#eeeef5",fontsize=12,fontweight="bold")
    ax.grid(axis="y",color=GRID,linewidth=.5)
    plt.tight_layout()
    plt.savefig(f"static/bar_{uid}.png",dpi=110,bbox_inches="tight",facecolor=BG); plt.close()

def chart_forecast(hist,fore,uid):
    fig,ax=_ax(9,3.8)
    xh=list(range(len(hist))); xf=list(range(len(hist)-1,len(hist)+len(fore)))
    ax.plot(xh,hist,color=PAL[0],lw=2,label="Historical")
    ax.plot(xf,[hist[-1]]+fore,color=PAL[1],lw=2,ls="--",label="Forecast")
    ax.fill_between(xf,[hist[-1]]+fore,alpha=.08,color=PAL[1])
    ax.axvline(x=len(hist)-1,color=GRID,ls=":",lw=1)
    ax.set_title("Spending Forecast",color="#eeeef5",fontsize=12,fontweight="bold")
    ax.legend(facecolor=BG,edgecolor=GRID,labelcolor="#a0a0c0",fontsize=8)
    ax.grid(axis="y",color=GRID,linewidth=.5)
    plt.tight_layout()
    plt.savefig(f"static/fc_{uid}.png",dpi=110,bbox_inches="tight",facecolor=BG); plt.close()

def chart_heatmap(df,uid):
    df2=df.copy(); df2["dow"]=df2["date"].dt.dayofweek
    df2["week"]=df2["date"].dt.isocalendar().week.astype(int)
    pivot=df2.pivot_table(values="amount",index="dow",columns="week",aggfunc="sum",fill_value=0)
    fig,ax=plt.subplots(figsize=(9,3.5)); fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    im=ax.imshow(pivot.values,aspect="auto",cmap="RdPu",interpolation="nearest")
    ax.set_yticks(range(7)); ax.set_yticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],color="#a0a0c0",fontsize=8)
    ax.set_xticks(range(pivot.shape[1])); ax.set_xticklabels([str(w) for w in pivot.columns],color="#a0a0c0",fontsize=7,rotation=45)
    ax.set_title("Spending Heatmap (Week × Day of Week)",color="#eeeef5",fontsize=12,fontweight="bold")
    cb=plt.colorbar(im,ax=ax); plt.setp(cb.ax.get_yticklabels(),color="#60607a",fontsize=7)
    ax.spines[:].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"static/hmap_{uid}.png",dpi=110,bbox_inches="tight",facecolor=BG); plt.close()

# ═══════════════════════════════════════════════════════════════════════════════
#  BILL SPLIT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def get_groups(uid):
    conn = sqlite3.connect(DB)
    groups = pd.read_sql_query("SELECT * FROM groups WHERE created_by=?", conn, params=(uid,))
    conn.close()
    return groups

def get_group(gid):
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("SELECT * FROM groups WHERE id=?", (gid,))
    row = c.fetchone(); conn.close()
    if not row: return None
    return {"id": row[0], "name": row[1], "created_by": row[2], "created_at": row[3]}

def get_members(gid):
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query("SELECT * FROM group_members WHERE group_id=?", conn, params=(gid,))
    conn.close()
    return df

def get_split_expenses(gid):
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query(
        "SELECT * FROM split_expenses WHERE group_id=? ORDER BY date DESC", conn, params=(gid,))
    conn.close()
    return df

def get_shares(expense_id):
    conn = sqlite3.connect(DB)
    df = pd.read_sql_query("SELECT * FROM split_shares WHERE expense_id=?", conn, params=(expense_id,))
    conn.close()
    return df

def calculate_settlements(gid):
    """
    Settlement algorithm:
    - Each payer gets credit for the full amount they paid
    - Each member gets debited their share
    - Net balance: positive = others owe you, negative = you owe others
    - Then reduce to minimum number of transactions
    """
    expenses = get_split_expenses(gid)
    members_df = get_members(gid)
    if expenses.empty or members_df.empty:
        return [], {}

    members = members_df["name"].tolist()
    balances = {m: 0.0 for m in members}

    for _, exp in expenses.iterrows():
        shares = get_shares(exp["id"])
        payer = exp["paid_by_name"]
        if payer not in balances:
            balances[payer] = 0.0
        balances[payer] += float(exp["amount"])
        for _, share in shares.iterrows():
            name = share["member_name"]
            if name not in balances:
                balances[name] = 0.0
            if not share["is_paid"]:
                balances[name] -= float(share["share_amount"])

    creditors = [[k, v] for k, v in balances.items() if v > 0.01]
    debtors   = [[k, -v] for k, v in balances.items() if v < -0.01]
    creditors.sort(key=lambda x: -x[1])
    debtors.sort(key=lambda x: -x[1])

    settlements = []
    i = j = 0
    while i < len(debtors) and j < len(creditors):
        debtor, debt_amt     = debtors[i]
        creditor, cred_amt   = creditors[j]
        settle = min(debt_amt, cred_amt)
        settlements.append({"from": debtor, "to": creditor, "amount": round(settle, 2)})
        debtors[i][1]   -= settle
        creditors[j][1] -= settle
        if debtors[i][1]   < 0.01: i += 1
        if creditors[j][1] < 0.01: j += 1

    return settlements, balances

# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES — existing
# ═══════════════════════════════════════════════════════════════════════════════
def page(title,body):
    return f"<!DOCTYPE html><html><head>{CSS}<title>{title} – ExpenseAI</title></head><body>{body}</body></html>"

@app.route("/",methods=["GET","POST"])
def login():
    err=""
    if request.method=="POST":
        u,p=request.form["username"],request.form["password"]
        conn=sqlite3.connect(DB); c=conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?",(u,p))
        user=c.fetchone(); conn.close()
        if user:
            session["user_id"]=user[0]; session["username"]=user[1]
            return redirect("/dashboard")
        err=alrt("⚠ Invalid username or password","d")
    return page("Login",f"""
<div class="auth-bg"><div class="card auth-box">
<div class="auth-title">Welcome back 👋</div>
<div class="auth-sub">Sign in to your ExpenseAI account</div>
{err}
<form method="POST">
  <div class="fg"><label>USERNAME</label><input name="username" placeholder="your_username" required></div>
  <div class="fg"><label>PASSWORD</label><input type="password" name="password" placeholder="••••••••" required></div>
  <button class="btn btn-p w100 mt16" type="submit">Sign In →</button>
</form>
<div class="divider mt16 mb16"><span>or</span></div>
<a href="/register" class="btn btn-g w100">Create account</a>
</div></div>""")

@app.route("/register",methods=["GET","POST"])
def register():
    err=""
    if request.method=="POST":
        u,p=request.form["username"],request.form["password"]
        budget=float(request.form.get("budget") or 0)
        goal=float(request.form.get("savings_goal") or 0)
        cur=request.form.get("currency","₹")
        try:
            conn=sqlite3.connect(DB); c=conn.cursor()
            c.execute("INSERT INTO users(username,password,budget,savings_goal,currency) VALUES(?,?,?,?,?)",(u,p,budget,goal,cur))
            conn.commit(); conn.close(); return redirect("/")
        except sqlite3.IntegrityError:
            err = alrt("Username already taken. Try another.", "d")
        except Exception as e:
            err = alrt(f"Error: {str(e)}", "d")
    return page("Register",f"""
<div class="auth-bg"><div class="card auth-box">
<div class="auth-title">Create account ✨</div>
<div class="auth-sub">Start tracking smarter with AI-powered insights</div>
{err}
<form method="POST">
  <div class="fg"><label>USERNAME</label><input name="username" required></div>
  <div class="fg"><label>PASSWORD</label><input type="password" name="password" required></div>
  <div class="g2">
    <div class="fg"><label>MONTHLY BUDGET</label><input name="budget" type="number" placeholder="e.g. 30000"></div>
    <div class="fg"><label>SAVINGS GOAL</label><input name="savings_goal" type="number" placeholder="e.g. 100000"></div>
  </div>
  <div class="fg"><label>CURRENCY</label>
    <select name="currency"><option value="₹">₹ Rupee</option><option value="$">$ Dollar</option><option value="€">€ Euro</option></select>
  </div>
  <button class="btn btn-p w100 mt16" type="submit">Create Account →</button>
</form>
<div class="divider mt16 mb16"><span>or</span></div>
<a href="/" class="btn btn-g w100">Back to Login</a>
</div></div>""")

@app.route("/dashboard",methods=["GET","POST"])
def dashboard():
    if "user_id" not in session: return redirect("/")
    uid=session["user_id"]; user=get_user(uid); cur=user["cur"]
    if request.method=="POST":
        note=request.form.get("note","")
        cat=request.form.get("category") or (suggest_category(note) if note else "Other")
        conn=sqlite3.connect(DB); c=conn.cursor()
        c.execute("INSERT INTO expenses(user_id,amount,category,date,note) VALUES(?,?,?,?,?)",
                  (uid,request.form["amount"],cat,request.form["date"],note))
        conn.commit(); conn.close()
    df=udf(uid)
    if not df.empty and len(df)>=5:
        flags=run_anomaly(df)
        conn=sqlite3.connect(DB); c=conn.cursor()
        for i,row in df.iterrows():
            c.execute("UPDATE expenses SET is_anomaly=? WHERE id=?",(int(flags[i]),int(row["id"])))
        conn.commit(); conn.close(); df=udf(uid)
    budget=user["budget"]; goal=user["goal"]
    total=df["amount"].sum() if not df.empty else 0
    now=datetime.datetime.now()
    df_mo=df[(df["date"].dt.year==now.year)&(df["date"].dt.month==now.month)] if not df.empty else df
    mo_total=df_mo["amount"].sum() if not df_mo.empty else 0
    pct=min(100,(mo_total/budget*100)) if budget>0 else 0
    bar_c="#34d399" if pct<65 else "#fbbf24" if pct<88 else "#f87171"
    top_cat=df["category"].value_counts().index[0] if not df.empty else "—"
    pred,conf=linear_forecast(df)
    pred_s=f"{cur}{pred:,.0f}" if pred else "N/A"
    conf_s=f"{conf}% R²" if conf else ""
    n_anom=int(df["is_anomaly"].sum()) if not df.empty else 0
    alerts=""
    if budget>0 and mo_total>budget:
        alerts+=alrt(f"🚨 Budget exceeded by {cur}{mo_total-budget:,.0f} this month!","d")
    elif pct>85:
        alerts+=alrt(f"⚠ {pct:.0f}% of budget used — slow down spending.","w")
    if n_anom>0:
        alerts+=alrt(f"🤖 ML detected <b>{n_anom}</b> unusual expense(s). <a href='/ml-insights' style='color:var(--p2)'>View Insights →</a>","i")
    recent=df.sort_values("date",ascending=False).head(12)
    rows=""
    for _,r in recent.iterrows():
        anom=f' {badge("⚠ Anomaly","d")}' if r.get("is_anomaly",0) else ""
        rows+=f"""<tr>
          <td class="mono" style="color:var(--p2)">{cur}{r['amount']:,.0f}</td>
          <td>{chip(r['category'])}</td>
          <td style="color:var(--tx2)">{r['date'].strftime('%d %b %Y')}</td>
          <td style="color:var(--tx3);font-size:.8rem">{str(r.get('note',''))[:45]}{anom}</td>
        </tr>"""
    co="".join(f'<option value="{c}">{c}</option>' for c in CATS)
    return page("Dashboard",f"""
{NAV(session['username'],'dashboard')}
<div class="wrap">
  <div class="page-title">Dashboard</div>
  <div class="page-sub">{now.strftime('%B %Y')} — {session['username']}</div>
  {alerts}
  <div class="g4 mb24">
    <div class="card sc" style="--glow:rgba(139,124,248,.15)">
      <div class="sc-label">Total Spent</div>
      <div class="sc-val" style="color:var(--p2)">{cur}{total:,.0f}</div>
      <div class="sc-sub">All time · {len(df)} transactions</div>
    </div>
    <div class="card sc" style="--glow:rgba(244,114,182,.12)">
      <div class="sc-label">This Month</div>
      <div class="sc-val" style="color:var(--acc1)">{cur}{mo_total:,.0f}</div>
      <div class="sc-sub">of {cur}{budget:,.0f}
        <div class="prog-track"><div class="prog-fill" style="width:{pct}%;background:{bar_c}"></div></div>
      </div>
    </div>
    <div class="card sc" style="--glow:rgba(52,211,153,.1)">
      <div class="sc-label">ML Forecast</div>
      <div class="sc-val" style="color:var(--acc2)">{pred_s}</div>
      <div class="sc-sub">Next month · {conf_s}</div>
    </div>
    <div class="card sc" style="--glow:rgba(251,191,36,.1)">
      <div class="sc-label">Top Category</div>
      <div class="sc-val" style="font-size:1.2rem;color:var(--acc3)">{top_cat}</div>
      <div class="sc-sub">Savings goal: {cur}{goal:,.0f}</div>
    </div>
  </div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">➕ Add Expense</div>{badge("ML auto-detects category")}</div>
    <form method="POST">
      <div class="g4">
        <div class="fg"><label>AMOUNT ({cur})</label><input name="amount" type="number" step="0.01" placeholder="0.00" required></div>
        <div class="fg"><label>CATEGORY</label><select name="category"><option value="">Auto-detect from note</option>{co}</select></div>
        <div class="fg"><label>DATE</label><input name="date" type="date" value="{now.strftime('%Y-%m-%d')}" required></div>
        <div class="fg"><label>NOTE (AI uses this)</label><input name="note" placeholder="e.g. Zomato, Uber, Netflix..."></div>
      </div>
      <button class="btn btn-p" type="submit">Add Expense</button>
    </form>
  </div>
  <div class="card">
    <div class="sh"><div class="sh-title">📋 Recent Expenses</div>
      <a href="/analytics" class="btn btn-g btn-sm">Analytics →</a></div>
    <div class="tbl-wrap">
      <table><thead><tr><th>Amount</th><th>Category</th><th>Date</th><th>Note</th></tr></thead>
      <tbody>{rows or '<tr><td colspan="4" style="text-align:center;color:var(--tx3);padding:28px">No expenses yet. Add your first above!</td></tr>'}</tbody>
      </table>
    </div>
  </div>
</div>""")

@app.route("/analytics")
def analytics():
    if "user_id" not in session: return redirect("/")
    uid=session["user_id"]; df=udf(uid)
    if df.empty: return redirect("/dashboard")
    user=get_user(uid); cur=user["cur"]
    chart_pie(df,uid); chart_line(df,uid); chart_bar(df,uid); chart_heatmap(df,uid)
    ts=int(datetime.datetime.now().timestamp())
    cat_rows=""
    for cat,amt in df.groupby("category")["amount"].sum().sort_values(ascending=False).items():
        pct=amt/df["amount"].sum()*100
        cat_rows+=f"""<tr><td>{chip(cat)}</td>
          <td class="mono" style="color:var(--p2)">{cur}{amt:,.0f}</td>
          <td><div style="width:{pct:.0f}%;height:4px;background:var(--p);border-radius:4px;min-width:4px"></div></td>
          <td style="color:var(--tx2)">{pct:.1f}%</td></tr>"""
    return page("Analytics",f"""
{NAV(session['username'],'analytics')}
<div class="wrap">
  <div class="page-title">Analytics</div>
  <div class="page-sub">Visual breakdown of your spending patterns</div>
  <div class="g2 mb24">
    <div class="card"><img src="/static/pie_{uid}.png?t={ts}" style="width:100%;border-radius:8px"></div>
    <div class="card"><img src="/static/bar_{uid}.png?t={ts}" style="width:100%;border-radius:8px"></div>
  </div>
  <div class="card mb24"><img src="/static/line_{uid}.png?t={ts}" style="width:100%;border-radius:8px"></div>
  <div class="card mb24"><img src="/static/hmap_{uid}.png?t={ts}" style="width:100%;border-radius:8px"></div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">Category Breakdown</div></div>
    <div class="tbl-wrap">
      <table><thead><tr><th>Category</th><th>Total</th><th>Share</th><th>%</th></tr></thead>
      <tbody>{cat_rows}</tbody></table>
    </div>
  </div>
  <a href="/dashboard" class="btn btn-g">← Dashboard</a>
</div>""")

@app.route("/ml-insights")
def ml_insights():
    if "user_id" not in session: return redirect("/")
    uid=session["user_id"]; df=udf(uid)
    user=get_user(uid); cur=user["cur"]; budget=user["budget"]; goal=user["goal"]
    if df.empty:
        return page("ML Insights",f'{NAV(session["username"],"ml-insights")}<div class="wrap">{alrt("Add some expenses to unlock ML insights.","i")}</div>')
    lin_pred,lin_conf=linear_forecast(df)
    gbm_pred=gbm_forecast(df)
    lstm_preds=lstm_forecast(df,3)
    df2=df.copy(); df2["month"]=df2["date"].dt.to_period("M")
    monthly_hist=df2.groupby("month")["amount"].sum().values.tolist()
    if lstm_preds:
        chart_forecast(monthly_hist,lstm_preds,uid)
        fc_badge=badge("LSTM Deep Learning","p")
        fc_note="3-month LSTM forecast: "+" → ".join([f"{cur}{v:,.0f}" for v in lstm_preds])
    elif lin_pred:
        chart_forecast(monthly_hist,[lin_pred],uid)
        fc_badge=badge("Linear Regression","b")
        fc_note=f"Next month: {cur}{lin_pred:,.0f} · {lin_conf}% confidence"
    else:
        fc_badge=badge("Needs more data","w"); fc_note="Add at least 3 months of data for forecasting."
    fc_img=f'<img src="/static/fc_{uid}.png?t={int(datetime.datetime.now().timestamp())}" style="width:100%;border-radius:8px;margin-top:14px">' if (lstm_preds or lin_pred) else ""
    gbm_block=f'<div class="ic mt16"><div class="ic-icon">🌳</div><div class="ic-title">Gradient Boosting Estimate</div><div class="ic-body">Feature-based model predicts next typical transaction ~{cur}{gbm_pred:,.0f}</div></div>' if gbm_pred else ""
    anom_df=df[df["is_anomaly"]==1]; anom_rows=""
    for _,r in anom_df.iterrows():
        anom_rows+=f"""<tr>
          <td class="mono" style="color:var(--danger)">{cur}{r['amount']:,.0f}</td>
          <td>{chip(r['category'])}</td>
          <td style="color:var(--tx2)">{r['date'].strftime('%d %b %Y')}</td>
          <td style="color:var(--tx3);font-size:.8rem">{str(r.get('note',''))[:40]}</td>
        </tr>"""
    clusters=cluster_analysis(df); cl_html=""
    if clusters:
        cl_html='<div class="g3 mt16">'
        for cl in clusters:
            cl_html+=f'<div class="ic"><div class="ic-icon">{cl["icon"]}</div><div class="ic-title">{cl["lbl"]}</div><div class="ic-body">{cl["count"]} transactions · Avg {cur}{cl["avg"]:,.0f} · Total {cur}{cl["total"]:,.0f}</div></div>'
        cl_html+="</div>"
    tips=savings_tips(df,budget,goal,cur); tips_html=""
    for icon,k,msg in tips:
        tips_html+=f'<div class="ic"><div style="display:flex;gap:10px;align-items:flex-start"><span style="font-size:1.3rem">{icon}</span><div class="ic-body">{msg}</div></div></div>'
    cat_anom_html=""
    for cat,cnt in df.groupby("category")["is_anomaly"].sum().sort_values(ascending=False).items():
        if cnt>0: cat_anom_html+=f'<div style="margin-bottom:8px">{chip(cat)} {badge(f"{int(cnt)} anomalies","d")}</div>'
    return page("ML Insights",f"""
{NAV(session['username'],'ml-insights')}
<div class="wrap">
  <div class="page-title">🤖 ML Insights</div>
  <div class="page-sub">Isolation Forest · Linear Regression · Gradient Boosting · LSTM · KMeans · Keyword Classifier</div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">📈 Spending Forecast</div>{fc_badge}</div>
    <p style="color:var(--tx2);font-size:.88rem">{fc_note}</p>
    {fc_img}{gbm_block}
  </div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">🔍 Anomaly Detection</div>{badge("Isolation Forest","d")}</div>
    <p style="color:var(--tx2);font-size:.85rem;margin-bottom:14px">
      {len(anom_df)} unusual transaction(s) flagged out of {len(df)} total.
    </p>
    {cat_anom_html}
    <div class="tbl-wrap mt16">
      <table><thead><tr><th>Amount</th><th>Category</th><th>Date</th><th>Note</th></tr></thead>
      <tbody>{anom_rows or '<tr><td colspan="4" style="text-align:center;color:var(--tx3);padding:24px">✅ No anomalies detected</td></tr>'}</tbody>
      </table>
    </div>
  </div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">🔮 Behavior Clusters</div>{badge("KMeans","b")}</div>
    <p style="color:var(--tx2);font-size:.85rem">Your transactions grouped by amount, day of week, and month.</p>
    {cl_html or '<p style="color:var(--tx3);margin-top:12px">Need more transactions for clustering analysis.</p>'}
  </div>
  <div class="card mb24">
    <div class="sh"><div class="sh-title">💡 AI Savings Advisor</div>{badge("Smart Analysis","s")}</div>
    {tips_html or '<p style="color:var(--tx3)">Add more data to get personalized recommendations.</p>'}
  </div>
  <a href="/dashboard" class="btn btn-g">← Dashboard</a>
</div>""")

@app.route("/recurring",methods=["GET","POST"])
def recurring():
    if "user_id" not in session: return redirect("/")
    uid=session["user_id"]; user=get_user(uid); cur=user["cur"]
    if request.method=="POST":
        conn=sqlite3.connect(DB); c=conn.cursor()
        c.execute("INSERT INTO recurring(user_id,amount,category,frequency,next_date,note) VALUES(?,?,?,?,?,?)",
                  (uid,request.form["amount"],request.form["category"],
                   request.form["frequency"],request.form["next_date"],request.form.get("note","")))
        conn.commit(); conn.close()
    conn=sqlite3.connect(DB)
    df=pd.read_sql_query("SELECT * FROM recurring WHERE user_id=?",conn,params=(uid,))
    conn.close()
    rows=""; monthly_total=0
    for _,r in df.iterrows():
        freq=r['frequency']; amt=float(r['amount'])
        mo_equiv=amt if freq=="Monthly" else amt/12 if freq=="Yearly" else amt*4.3
        monthly_total+=mo_equiv
        rows+=f"""<tr>
          <td class="mono" style="color:var(--p2)">{cur}{amt:,.0f}</td>
          <td>{chip(r['category'])}</td>
          <td>{badge(freq,'b')}</td>
          <td style="color:var(--tx2)">{r['next_date']}</td>
          <td style="color:var(--tx3);font-size:.8rem">{r.get('note','')}</td>
          <td class="mono" style="color:var(--tx2);font-size:.82rem">≈{cur}{mo_equiv:,.0f}/mo</td>
        </tr>"""
    co="".join(f'<option value="{c}">{c}</option>' for c in CATS)
    return page("Recurring",f"""
{NAV(session['username'],'recurring')}
<div class="wrap">
  <div class="page-title">🔁 Recurring Expenses</div>
  <div class="page-sub">Subscriptions & fixed costs · Monthly commitment: {cur}{monthly_total:,.0f}</div>
  <div class="card mb24">
    <div class="sh-title mb16">Add Recurring</div>
    <form method="POST">
      <div class="g4">
        <div class="fg"><label>AMOUNT ({cur})</label><input name="amount" type="number" required></div>
        <div class="fg"><label>CATEGORY</label><select name="category">{co}</select></div>
        <div class="fg"><label>FREQUENCY</label>
          <select name="frequency"><option>Monthly</option><option>Weekly</option><option>Yearly</option></select></div>
        <div class="fg"><label>NEXT DATE</label><input name="next_date" type="date" required></div>
      </div>
      <div class="fg"><label>NOTE</label><input name="note" placeholder="e.g. Netflix, Gym membership..."></div>
      <button class="btn btn-p" type="submit">Add</button>
    </form>
  </div>
  <div class="card">
    <div class="tbl-wrap">
      <table><thead><tr><th>Amount</th><th>Category</th><th>Frequency</th><th>Next Due</th><th>Note</th><th>Monthly ≈</th></tr></thead>
      <tbody>{rows or '<tr><td colspan="6" style="text-align:center;color:var(--tx3);padding:28px">No recurring expenses yet.</td></tr>'}</tbody>
      </table>
    </div>
  </div>
  <div class="mt24"><a href="/dashboard" class="btn btn-g">← Dashboard</a></div>
</div>""")

@app.route("/settings",methods=["GET","POST"])
def settings():
    if "user_id" not in session: return redirect("/")
    uid=session["user_id"]; user=get_user(uid); msg=""
    if request.method=="POST":
        budget=float(request.form.get("budget") or 0)
        goal=float(request.form.get("savings_goal") or 0)
        cur=request.form.get("currency","₹")
        conn=sqlite3.connect(DB); c=conn.cursor()
        c.execute("UPDATE users SET budget=?,savings_goal=?,currency=? WHERE id=?",(budget,goal,cur,uid))
        conn.commit(); conn.close(); user=get_user(uid); msg=alrt("✅ Settings saved!","s")
    return page("Settings",f"""
{NAV(session['username'],'settings')}
<div class="wrap">
  <div class="page-title">⚙️ Settings</div>
  <div class="page-sub">Update your budget and preferences</div>
  {msg}
  <div class="card" style="max-width:480px">
    <form method="POST">
      <div class="fg"><label>MONTHLY BUDGET</label><input name="budget" type="number" value="{user['budget']}"></div>
      <div class="fg"><label>SAVINGS GOAL</label><input name="savings_goal" type="number" value="{user['goal']}"></div>
      <div class="fg"><label>CURRENCY SYMBOL</label>
        <select name="currency">
          <option value="₹" {"selected" if user['cur']=="₹" else ""}>₹ Indian Rupee</option>
          <option value="$" {"selected" if user['cur']=="$" else ""}>$ US Dollar</option>
          <option value="€" {"selected" if user['cur']=="€" else ""}>€ Euro</option>
          <option value="£" {"selected" if user['cur']=="£" else ""}>£ British Pound</option>
        </select>
      </div>
      <button class="btn btn-p" type="submit">Save Changes</button>
    </form>
  </div>
</div>""")

# ═══════════════════════════════════════════════════════════════════════════════
#  ROUTES — Bill Split
# ═══════════════════════════════════════════════════════════════════════════════

@app.route("/split")
def split():
    if "user_id" not in session: return redirect("/")
    uid = session["user_id"]; user = get_user(uid); cur = user["cur"]
    groups = get_groups(uid)
    group_cards = ""
    for _, g in groups.iterrows():
        members  = get_members(g["id"])
        expenses = get_split_expenses(g["id"])
        total    = expenses["amount"].sum() if not expenses.empty else 0
        group_cards += f"""
        <a href="/split/group/{g['id']}" class="group-card">
          <div class="group-name">👥 {g['name']}</div>
          <div class="group-meta">
            {len(members)} members &nbsp;·&nbsp; {len(expenses)} expenses
            &nbsp;·&nbsp; Total: {cur}{total:,.0f} &nbsp;·&nbsp; Created {g['created_at']}
          </div>
        </a>"""
    return page("Bill Split", f"""
{NAV(session['username'], 'split')}
<div class="wrap">
  <div class="page-title">🤝 Bill Splitting</div>
  <div class="page-sub">Create groups · Add shared expenses · Settle up automatically</div>
  <div class="g2">
    <div>
      <div class="sh"><div class="sh-title">Your Groups</div></div>
      {group_cards or '<p style="color:var(--tx3);font-size:.88rem;padding:20px 0">No groups yet. Create one on the right →</p>'}
    </div>
    <div class="card">
      <div class="sh-title mb16">➕ Create New Group</div>
      <form method="POST" action="/split/create">
        <div class="fg">
          <label>GROUP NAME</label>
          <input name="name" placeholder="e.g. Goa Trip, Flat Expenses, Dinner..." required>
        </div>
        <div class="fg">
          <label>MEMBER NAMES (comma separated)</label>
          <input name="members" placeholder="e.g. Rahul, Priya, Amit, You" required>
        </div>
        <button class="btn btn-p w100" type="submit">Create Group →</button>
      </form>
    </div>
  </div>
</div>""")

@app.route("/split/create", methods=["POST"])
def split_create():
    if "user_id" not in session: return redirect("/")
    uid = session["user_id"]
    name = request.form["name"].strip()
    members = [m.strip() for m in request.form["members"].split(",") if m.strip()]
    today = datetime.datetime.now().strftime("%Y-%m-%d")
    conn = sqlite3.connect(DB); c = conn.cursor()
    c.execute("INSERT INTO groups(name,created_by,created_at) VALUES(?,?,?)", (name, uid, today))
    gid = c.lastrowid
    for m in members:
        c.execute("INSERT INTO group_members(group_id,user_id,name) VALUES(?,?,?)", (gid, uid, m))
    conn.commit(); conn.close()
    return redirect(f"/split/group/{gid}")

@app.route("/split/group/<int:gid>", methods=["GET","POST"])
def split_group(gid):
    if "user_id" not in session: return redirect("/")
    uid = session["user_id"]; user = get_user(uid); cur = user["cur"]
    group = get_group(gid)
    if not group: return redirect("/split")
    members_df = get_members(gid)
    members = members_df["name"].tolist()

    if request.method == "POST":
        amount      = float(request.form["amount"])
        description = request.form["description"]
        paid_by     = request.form["paid_by"]
        split_type  = request.form.get("split_type", "equal")
        date        = request.form.get("date", datetime.datetime.now().strftime("%Y-%m-%d"))
        conn = sqlite3.connect(DB); c = conn.cursor()
        c.execute(
            "INSERT INTO split_expenses(group_id,paid_by_user_id,paid_by_name,amount,description,date,split_type) VALUES(?,?,?,?,?,?,?)",
            (gid, uid, paid_by, amount, description, date, split_type))
        exp_id = c.lastrowid
        if split_type == "equal":
            share = round(amount / len(members), 2)
            for m in members:
                c.execute("INSERT INTO split_shares(expense_id,member_name,share_amount,is_paid) VALUES(?,?,?,?)",
                          (exp_id, m, share, 1 if m == paid_by else 0))
        else:
            for m in members:
                pct = float(request.form.get(f"pct_{m}", 0))
                share = round(amount * pct / 100, 2)
                c.execute("INSERT INTO split_shares(expense_id,member_name,share_amount,is_paid) VALUES(?,?,?,?)",
                          (exp_id, m, share, 1 if m == paid_by else 0))
        conn.commit(); conn.close()

    all_expenses = get_split_expenses(gid)
    settlements, balances = calculate_settlements(gid)

    member_tags = "".join(f'<span class="member-tag">👤 {m}</span>' for m in members)
    member_opts = "".join(f'<option value="{m}">{m}</option>' for m in members)
    pct_inputs  = "".join(
        f'<div class="fg"><label>{m} %</label><input type="number" name="pct_{m}" placeholder="e.g. 33" min="0" max="100"></div>'
        for m in members)

    # Expense rows
    exp_rows = ""
    for _, exp in all_expenses.iterrows():
        shares = get_shares(exp["id"])
        parts  = " · ".join(
            f"{r['member_name']} {cur}{r['share_amount']:.0f}{'✓' if r['is_paid'] else ''}"
            for _, r in shares.iterrows())
        exp_rows += f"""<tr>
          <td style="color:var(--tx2);font-size:.82rem">{exp['date']}</td>
          <td style="font-weight:600">{exp['description']}</td>
          <td class="mono" style="color:var(--p2)">{cur}{exp['amount']:,.0f}</td>
          <td style="color:var(--acc2)">{exp['paid_by_name']}</td>
          <td style="font-size:.75rem;color:var(--tx3)">{parts}</td>
        </tr>"""

    # Settlement cards
    settle_html = ""
    if settlements:
        for s in settlements:
            settle_html += f"""
            <div class="settle-card">
              <div>
                <span class="settle-from">{s['from']}</span>
                <span style="color:var(--tx3);margin:0 10px">owes →</span>
                <span class="settle-to">{s['to']}</span>
              </div>
              <span class="settle-amt">{cur}{s['amount']:,.0f}</span>
            </div>"""
    else:
        settle_html = f'<p style="color:var(--success);font-size:.88rem">✅ All settled up!</p>'

    # Balance table
    bal_rows = ""
    for name, bal in balances.items():
        cls   = "bal-pos" if bal > 0.01 else "bal-neg" if bal < -0.01 else "bal-zero"
        label = "gets back" if bal > 0.01 else "owes" if bal < -0.01 else "settled ✓"
        bal_rows += f"""<tr>
          <td><span class="member-tag">👤 {name}</span></td>
          <td class="{cls} mono">{cur}{abs(bal):,.0f}</td>
          <td style="font-size:.8rem;color:var(--tx3)">{label}</td>
        </tr>"""

    total_pool = all_expenses["amount"].sum() if not all_expenses.empty else 0

    return page(f"Group: {group['name']}", f"""
{NAV(session['username'], 'split')}
<div class="wrap">
  <div style="margin-bottom:8px">
    <a href="/split" style="color:var(--tx3);text-decoration:none;font-size:.85rem">← All Groups</a>
  </div>
  <div class="page-title">👥 {group['name']}</div>
  <div class="page-sub">{member_tags} &nbsp;·&nbsp; Total pool: {cur}{total_pool:,.0f}</div>

  <div class="g2 mb24">
    <div class="card">
      <div class="sh-title mb16">➕ Add Shared Expense</div>
      <form method="POST">
        <div class="fg"><label>DESCRIPTION</label>
          <input name="description" placeholder="e.g. Hotel, Petrol, Dinner..." required></div>
        <div class="g2">
          <div class="fg"><label>AMOUNT ({cur})</label>
            <input name="amount" type="number" step="0.01" required></div>
          <div class="fg"><label>DATE</label>
            <input name="date" type="date" value="{datetime.datetime.now().strftime('%Y-%m-%d')}"></div>
        </div>
        <div class="fg"><label>PAID BY</label>
          <select name="paid_by">{member_opts}</select></div>
        <div class="fg"><label>SPLIT TYPE</label>
          <select name="split_type" id="splitType" onchange="toggleCustom()">
            <option value="equal">Split Equally</option>
            <option value="custom">Custom %</option>
          </select>
        </div>
        <div id="customPct" style="display:none">
          <div class="g2">{pct_inputs}</div>
          <p style="font-size:.75rem;color:var(--tx3);margin-bottom:12px">Percentages must add up to 100</p>
        </div>
        <button class="btn btn-p w100" type="submit">Add Expense</button>
      </form>
    </div>

    <div>
      <div class="card mb16">
        <div class="sh"><div class="sh-title">💰 Who Owes Whom</div></div>
        {settle_html}
      </div>
      <div class="card">
        <div class="sh"><div class="sh-title">📊 Net Balances</div></div>
        <div class="tbl-wrap">
          <table><thead><tr><th>Member</th><th>Amount</th><th>Status</th></tr></thead>
          <tbody>{bal_rows or '<tr><td colspan="3" style="color:var(--tx3);text-align:center;padding:20px">No expenses yet</td></tr>'}</tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="sh"><div class="sh-title">📋 Expense History</div></div>
    <div class="tbl-wrap">
      <table><thead><tr><th>Date</th><th>Description</th><th>Amount</th><th>Paid By</th><th>Split Detail</th></tr></thead>
      <tbody>{exp_rows or '<tr><td colspan="5" style="text-align:center;color:var(--tx3);padding:28px">No expenses yet. Add one above!</td></tr>'}</tbody>
      </table>
    </div>
  </div>
</div>
<script>
function toggleCustom(){{
  document.getElementById('customPct').style.display =
    document.getElementById('splitType').value === 'custom' ? 'block' : 'none';
}}
</script>""")

@app.route("/api/suggest-category")
def api_suggest():
    return jsonify({"category": suggest_category(request.args.get("note",""))})

@app.route("/logout")
def logout():
    session.clear(); return redirect("/")

if __name__ == "__main__":
    app.run(debug=True, port=5000)