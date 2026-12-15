import time
import math
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title='BTC Super Robot | V16', layout='wide')
URL = 'https://api.exchange.coinbase.com/products/BTC-USD'
st.markdown('''<style>
.stApp,[data-testid="stHeader"]{background:#080b11;color:#e8edf5}
.block-container{max-width:1380px;padding-top:2rem}
.hero{padding:30px 25px;border:1px solid #51432b;border-radius:20px;background:radial-gradient(ellipse at 90% 0%,#48351c 0%,transparent 60%),linear-gradient(125deg,#141b28,#090c12);margin-bottom:16px}
.eyebrow,.sub{font:600 11px monospace;letter-spacing:3px;color:#c5a66c}
.brand{font-size:clamp(32px,6vw,68px);font-weight:900;letter-spacing:-2px;color:#f3f5f8;line-height:1.4}.brand span{color:#e9bf70}
[data-testid="stMetric"]{background:linear-gradient(145deg,#151d29,#0d121b);border:1px solid #293445;border-radius:14px;padding:16px;min-height:110px}
[data-testid="stMetricValue"]{color:#f1cf88!important;font-size:clamp(19px,3vw,32px);font-family:monospace}
h1,h2,h3{color:#e9bf70!important} [data-testid="stCaptionContainer"]{color:#a9b5c6}
</style>''',unsafe_allow_html=True)
st.markdown("""<div class="hero"><div class="eyebrow">QUANT RESEARCH / 01 · BTC USD</div><div class="brand">₿ <span>SUPER</span> ROBOT</div><div class="sub">MARKET OBSERVATORY &nbsp; / &nbsp; QUARTER-HOUR LAB</div></div>""",unsafe_allow_html=True)
st.caption('Price-to-beat research dashboard · Simulated research only')

def get(endpoint, params=None):
    r=requests.get(URL+endpoint,params=params,timeout=8); r.raise_for_status(); return r.json()

@st.cache_data(ttl=10,show_spinner=False)
def candles():
    d=pd.DataFrame(get('/candles',{'granularity':60}),columns=['time','low','high','open','close','volume'])
    d['time']=pd.to_datetime(d.time,unit='s',utc=True)
    return d.sort_values('time')

@st.fragment(run_every='1s')
def dashboard():
    now=pd.Timestamp.now(tz='UTC'); start=now.floor('15min'); end=start+pd.Timedelta(minutes=15)
    key=start.isoformat()
    st.caption(f'Interval: {start:%H:%M}–{end:%H:%M} UTC')
    targets=st.session_state.setdefault('targets',{})
    if key not in targets:
        with st.form('target_'+key):
            value=st.number_input('Enter the official price to beat for this interval',min_value=0.0,step=0.01,format='%.2f')
            if st.form_submit_button('Lock reference for this interval'):
                if value>0: targets[key]=value
                else: st.warning('Enter a positive reference price.')
    target=targets.get(key)
    price=None
    try:
        q=get('/ticker'); tick=pd.Timestamp(q['time']); age=(pd.Timestamp.now(tz='UTC')-tick).total_seconds()
        if not -5<=age<=20: raise ValueError('Stale quote')
        price=float(q['price'])
        if not 0<price<float('inf'): raise ValueError('Invalid quote')
    except Exception as e: st.warning(f'Coinbase quote unavailable: {e}')
    saved=st.session_state.setdefault('last_forecasts',{})
    # Never reuse a forecast from a different interval or target.
    for old in list(saved):
        if old != key: del saved[old]
    error=None
    if target and price is not None:
        try:
            fresh=normalize(candles(),now.floor('min'))
            merged=pd.concat([hist,fresh]); merged=merged[~merged.index.duplicated(keep='last')].sort_index().asfreq('min')
            x,_=dataset(merged)
            row=x.tail(1).copy()
            if row.empty or now-(row.index[-1]+pd.Timedelta(minutes=1))>pd.Timedelta(minutes=2): raise ValueError('Awaiting fresh completed candles')
            row['distance']=price/target-1
            row['remaining']=max(1/60,(end-now).total_seconds()/60)
            score=float(fitted.predict_proba(row)[0,1])
            saved[key]={'score':score,'target':target,'generated':now,'input':row.index[-1]+pd.Timedelta(minutes=1)}
        except Exception as e: error=str(e)
    else: error='Enter the price to beat and wait for a fresh quote.'
    record=saved.get(key)
    if record and record['target']==target and pd.Timestamp.now(tz='UTC')<end:
        score=record['score']; direction='UP ↑' if score>=.5 else 'DOWN ↓'
        color='#39d6a0' if score>=.5 else '#f16d83'
        status='LAST VALID FORECAST · STALE' if error else 'EXPERIMENTAL EXPIRATION FORECAST'
        st.markdown(f'<div style="border:1px solid {color};border-radius:18px;padding:20px;background:#101722"><div class="eyebrow">{status}</div><div style="font-size:48px;font-weight:900;color:{color}">{direction}</div><div>UP {score:.1%} · DOWN {1-score:.1%}</div></div>',unsafe_allow_html=True)
        st.caption(f"Forecast generated {record['generated']:%H:%M:%S UTC} · Candle input {record['input']:%H:%M:%S UTC}. Experimental Coinbase model, not official settlement.")
        if error: st.warning(f'Not updating: {error}. Showing the last valid forecast, not a fresh prediction.')
    else:
        st.info(f'Awaiting first valid forecast for this interval. {error or "Interval expired."}')
    a,b=st.columns(2)
    a.metric('Price to beat',f'${target:,.2f}' if target else 'Not entered')
    b.metric('Coinbase latest trade',f'${price:,.2f}' if price is not None else 'Unavailable')
    c,d=st.columns(2)
    c.metric('Difference from reference',f'{price-target:+,.2f} USD' if target and price is not None else 'Unavailable')
    remaining=max(0,int((end-pd.Timestamp.now(tz='UTC')).total_seconds()))
    d.metric('Time remaining',f'{remaining//60:02d}:{remaining%60:02d}')
    st.caption('Reference is manually entered, not independently verified. Coinbase trades are not the official settlement index.')
    try:
        q=candles().tail(60)
        fig=go.Figure(go.Candlestick(x=q.time,open=q.open,high=q.high,low=q.low,close=q.close,increasing_line_color='#39d6a0',decreasing_line_color='#f16d83'))
        if target: fig.add_hline(y=target,line_color='#c9a66b',line_dash='dash',annotation_text='Price to beat')
        fig.update_layout(template='plotly_dark',paper_bgcolor='#0d121b',plot_bgcolor='#0d121b',height=440,xaxis_rangeslider_visible=False,margin=dict(l=8,r=8,t=20,b=10),yaxis_side='right')
        st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.warning(f'Chart unavailable: {e}')
    st.caption('Quote polls every second while open; candles refresh every 10 seconds. A new interval requires a new reference.')



# Standalone research experiment: predict fixed quarter-hour Coinbase outcomes.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss

@st.cache_data(ttl=3600,show_spinner=False)
def historical():
    end=pd.Timestamp.now(tz='UTC').floor('min'); chunks=[]
    for i in range(34):
        e=end-pd.Timedelta(minutes=299*i); a=e-pd.Timedelta(minutes=299)
        chunks.append(pd.DataFrame(get('/candles',{'granularity':60,'start':a.isoformat(),'end':e.isoformat()}),columns=['time','low','high','open','close','volume']))
        time.sleep(.15)
    return normalize(pd.concat(chunks),end)

def normalize(d,end):
    d=d.copy(); d['time']=pd.to_datetime(d.time,unit='s',utc=True) if pd.api.types.is_numeric_dtype(d.time) else pd.to_datetime(d.time,utc=True)
    return d.drop_duplicates('time').set_index('time').sort_index().loc[lambda x:x.index<end].asfreq('min')

def dataset(d):
    c=d.close; r=c.pct_change(fill_method=None); decision=d.index+pd.Timedelta(minutes=1); start=decision.floor('15min')
    ref=c.reindex(start-pd.Timedelta(minutes=1)).to_numpy(); final=c.reindex(start+pd.Timedelta(minutes=14)).to_numpy()
    x=pd.DataFrame({'return1':r,'return5':c.pct_change(5,fill_method=None),'return15':c.pct_change(15,fill_method=None),'volatility':r.rolling(30).std(),'range':(d.high-d.low)/c,'distance':c.to_numpy()/ref-1,'remaining':15-decision.minute%15},index=d.index)
    x=x.replace([np.inf,-np.inf],np.nan); mask=x.notna().all(axis=1)
    y=pd.Series(np.where(np.isfinite(final)&np.isfinite(ref),(final>ref).astype(float),np.nan),index=d.index)
    return x.loc[mask],y.loc[mask]

def model(): return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))

@st.cache_resource(ttl=3600,show_spinner=False)
def fit_history(d):
    x,y=dataset(d); x=x.loc[y.notna()]; y=y.dropna(); split=int(len(x)*.7); boundary=(x.index[split]+pd.Timedelta(minutes=1)).floor("15min") if len(x)>1 else None
    if split<100 or y.iloc[:split].nunique()<2: raise ValueError('Insufficient labeled history')
    m=model(); tr=x.index+pd.Timedelta(minutes=1)<boundary; te=x.index+pd.Timedelta(minutes=1)>=boundary; m.fit(x.loc[tr],y.loc[tr]); p=m.predict_proba(x.loc[te])[:,1]; actual=y.loc[te]; baseline=(x.loc[te].distance>0).astype(int)
    stats=(accuracy_score(actual,p>=.5),accuracy_score(actual,baseline),brier_score_loss(actual,p),len(actual))
    m=model(); m.fit(x,y); return m,stats

st.caption('QUARTER-HOUR FORECASTING ENGINE')
st.caption('Independent Coinbase research target: closing price at quarter-hour end versus preceding boundary candle close. Not an official contract prediction.')
try:
    with st.spinner('Training on completed quarter-hour outcomes…'):
        hist=historical(); fitted,stats=fit_history(hist)
    with st.expander('Historical model validation'):
        a,b,c=st.columns(3); a.metric('Historical holdout accuracy',f'{stats[0]:.1%}'); b.metric('Persistence baseline',f'{stats[1]:.1%}'); c.metric('Holdout observations',stats[3]); st.caption(f'Brier score: {stats[2]:.3f}. Model scores are not independently calibrated.')
except Exception as e:
    st.warning(f'Research model unavailable: {e}'); dashboard(); st.stop()

@st.fragment(run_every='15s')
def lab():
    try:
        now=pd.Timestamp.now(tz='UTC'); start=now.floor('15min'); fresh=normalize(candles(),now.floor('min')); d=pd.concat([hist,fresh]); d=d[~d.index.duplicated(keep='last')].sort_index().asfreq('min'); x,y=dataset(d)
        records=st.session_state.setdefault('research_records',{})
        for key,rec in records.items():
            stamp=pd.Timestamp(key)
            if rec['actual'] is None and stamp in y.index and pd.notna(y.loc[stamp]): rec['actual']=int(y.loc[stamp])
        stamp=start
        # Only capture the predeclared minute-one observation; never backfill a missed forecast.
        if 60<= (now-start).total_seconds()<120 and stamp in x.index and stamp.isoformat() not in records:
            records[stamp.isoformat()]={'interval':stamp.isoformat(),'recorded':now.isoformat(),'score':float(fitted.predict_proba(x.loc[[stamp]])[0,1]),'actual':None}
        rec=records.get(stamp.isoformat())
        if rec: st.info('Current interval research forecast recorded for independent Coinbase testing.')
        else: st.caption('Waiting for the next minute-one research observation.')
        target=st.session_state.get('targets',{}).get(start.isoformat())
        st.subheader('Research forecast status')
        if rec:
            st.caption('Forecast captured for evaluation after expiration.')
        else:
            st.caption('No minute-one observation captured for this interval. Live price dashboard remains available.')
        rows=pd.DataFrame(list(records.values())); settled=rows.dropna(subset=['actual']).copy() if not rows.empty else rows
        st.progress(min(len(settled)/1000,1.0)); st.write(f'{len(settled)} / 1,000 completed paper forecasts')
        if not settled.empty:
            settled['direction']=np.where(settled.score>=.5,'UP','DOWN'); settled['correct']=(settled.score>=.5)==settled.actual; st.metric('Prospective research accuracy',f'{settled.correct.mean():.1%}'); st.dataframe(settled,use_container_width=True)
        if not settled.empty: st.download_button('Export completed research records',settled.to_csv(index=False),'research.csv',key='research_export')
        st.caption('Session-only records; export before closing. Historical training refreshes after cache expiry and full page reload. No guaranteed improvement.')
    except Exception as e: st.warning(f'Research update unavailable: {e}')
dashboard()
lab()
