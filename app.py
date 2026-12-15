import time
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, brier_score_loss

st.set_page_config(page_title='BTC Super Robot | Terminal', layout='wide', initial_sidebar_state='collapsed')
URL='https://api.exchange.coinbase.com/products/BTC-USD'
STEP=60
@st.cache_data(ttl=3600, show_spinner=False)
def history(days):
    end=pd.Timestamp.now(tz='UTC').floor('min'); frames=[]
    for i in range(int(np.ceil(days*1440/299))):
        e=end-pd.Timedelta(seconds=STEP*299*i); s=e-pd.Timedelta(seconds=STEP*299)
        r=requests.get(URL+'/candles',params=dict(granularity=STEP,start=s.isoformat(),end=e.isoformat()),timeout=20); r.raise_for_status()
        frames.append(pd.DataFrame(r.json(),columns=['time','low','high','open','close','volume'])); time.sleep(.15)
    return clean(frames,end)
def clean(frames,end):
    d=pd.concat(frames).drop_duplicates('time').sort_values('time'); d.index=pd.to_datetime(d.pop('time'),unit='s',utc=True); return d[d.index<end].asfreq('min')
@st.cache_data(ttl=5,show_spinner=False)
def recent():
    end=pd.Timestamp.now(tz='UTC').floor('min'); r=requests.get(URL+'/candles',params={'granularity':STEP},timeout=15); r.raise_for_status(); return clean([pd.DataFrame(r.json(),columns=['time','low','high','open','close','volume'])],end)
def features(d):
    c=d.close; r=c.pct_change(fill_method=None); x=pd.DataFrame(index=d.index)
    for n in [1,3,5,15,30,60,120]:
        x[f'ret{n}']=c.pct_change(n,fill_method=None); x[f'vol{n}']=r.rolling(max(n,3)).std(); x[f'volume{n}']=d.volume/d.volume.rolling(max(n,3)).mean()-1
    x['range']=(d.high-d.low)/c; x['body']=(c-d.open)/c; x['ema']=c.ewm(span=12).mean()/c.ewm(span=48).mean()-1
    x['rsi']=r.clip(lower=0).rolling(14).mean()/(r.abs().rolling(14).mean()+1e-12)
    # Candle timestamps denote opening times; decisions occur at candle close.
    decision=d.index+pd.Timedelta(minutes=1)
    anchor=decision.floor('15min')
    anchor_price=c.reindex(anchor-pd.Timedelta(minutes=1)).to_numpy()
    x['anchor_return']=c.to_numpy()/anchor_price-1
    x['minutes_remaining']=15-decision.minute%15
    return x.replace([np.inf,-np.inf],np.nan).dropna()
def models():
    return [make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500)),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=5,random_state=42)]
def fit_pair(x,y):
    if y.nunique()<2: raise ValueError('Training requires both directions')
    m=models()
    for a in m:a.fit(x,y)
    return m
def predict(m,x):return np.mean([a.predict_proba(x)[:,1] for a in m],axis=0)
@st.cache_resource(ttl=3600,show_spinner=False)
def train(d):
    x=features(d)
    decision=x.index+pd.Timedelta(minutes=1)
    anchor=decision.floor('15min')
    future=d.close.reindex(anchor+pd.Timedelta(minutes=14)).to_numpy()
    reference=d.close.reindex(anchor-pd.Timedelta(minutes=1)).to_numpy()
    valid=np.isfinite(future)&np.isfinite(reference)
    x=x.loc[valid]; y=pd.Series((future[valid]>reference[valid]).astype(int),index=x.index)
    if len(x)<2000:raise ValueError('Insufficient complete history')
    rows=[]
    for a,b in zip([.5,.625,.75,.875],[.625,.75,.875,1.]):
        start=x.index[int(len(x)*a)]; tr=x.index<start-pd.Timedelta(minutes=15); te=x.iloc[int(len(x)*a):int(len(x)*b)]; decision=te.index+pd.Timedelta(minutes=1); slot=decision.floor('15min'); offset=(slot.asi8//(15*60*10**9))%15; te=te[(decision.minute%15)==offset]
        m=fit_pair(x.loc[tr],y.loc[tr]); p=predict(m,te); base=int(y.loc[tr].mean()>=.5); rows.append(pd.DataFrame({'score':p,'actual':y.loc[te.index],'baseline':base},index=te.index))
    return fit_pair(x,y),pd.concat(rows)

st.markdown("""<style>
.stApp {background:#0b0d10;color:#e9e4d8;}
[data-testid="stHeader"] {background:#0b0d10;}
.block-container {max-width:1500px;padding-top:3rem;padding-bottom:2rem;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#393126 !important;border-radius:12px;background:#131519;}
[data-testid="stMetricValue"] {font-size:clamp(1.3rem,2.5vw,2rem);color:#e8c98b;font-variant-numeric:tabular-nums;}
[data-testid="stMetricLabel"] {white-space:normal;}
h1,h2,h3 {color:#e8c98b !important;letter-spacing:.02em;}
.terminal-kicker {color:#c9a66b;font-size:.75rem;letter-spacing:.18em;font-weight:700;}
.terminal-title {font-size:clamp(1.6rem,4vw,2.5rem);font-weight:800;color:#f0d59b;line-height:1.2;}
@media(max-width:600px){.block-container{padding-left:1rem;padding-right:1rem;} [data-testid="stMetricValue"]{font-size:1.45rem;}}
</style>""",unsafe_allow_html=True)
st.markdown('<div class="terminal-kicker">MARKET INTELLIGENCE / RESEARCH TERMINAL</div><div class="terminal-title">₿ BTC SUPER ROBOT</div>',unsafe_allow_html=True)
st.caption('BTC/USD · Fixed quarter-hour forecast · Coinbase · V4 Terminal')
with st.sidebar:
    days=st.selectbox('Training history (days)',[7,14,30],index=0)
    st.caption('Quote polls every second; forecast checks every five seconds while open. New model inputs arrive each completed minute.')
try:
    with st.spinner('Preparing market history and testing AI models…'):
        d=history(days); m,t=train(d)
except Exception as e:
    st.error(f'History or training unavailable: {e}'); st.stop()
acc=accuracy_score(t.actual,t.score>=.5); base=accuracy_score(t.actual,t.baseline); brier=brier_score_loss(t.actual,t.score)
selected=(t.score>=.8)|(t.score<=.2)
n_selected=int(selected.sum())
selected_acc=float(((t.score>=.5)==t.actual)[selected].mean()) if n_selected else float('nan')
# Conservative screening only, not proof of future performance.
passed=acc>base and brier<.25 and n_selected>=100 and selected_acc>=.75
@st.fragment(run_every='1s')
def live_quote():
    with st.container(border=True):
        st.caption('LIVE MARKET · COINBASE BTC/USD')
        try:
            response=requests.get(URL+'/ticker',timeout=5); response.raise_for_status(); quote=response.json()
            price=float(quote['price']); tick=pd.Timestamp(quote['time']); now=pd.Timestamp.now(tz='UTC')
            age=(now-tick).total_seconds()
            if not np.isfinite(price) or price<=0 or age< -5 or age>20:
                st.warning('Live quote is stale or invalid.'); return
            st.metric('Latest trade price',f'${price:,.2f}')
            st.caption(f'Exchange timestamp: {tick:%H:%M:%S UTC} · Age: {max(0,age):.1f}s')
            samples=st.session_state.get('quote_samples',[])
            samples=[(ts,p) for ts,p in samples if (now-ts).total_seconds()<=90]
            if not samples or tick>samples[-1][0]: samples.append((tick,price))
            st.session_state['quote_samples']=samples
            old=[(ts,p) for ts,p in samples if (tick-ts).total_seconds()>=60]
            if old:
                ts,p=old[-1]; change=price-p
                st.metric('Recent price change',f'{change:+,.2f} USD',f'{change/p:+.3%} over {(tick-ts).total_seconds():.0f}s')
            else: st.caption('Collecting one minute of live observations…')
        except Exception as e:
            st.warning(f'Live quote unavailable: {e}')
        target=pd.Timestamp.now(tz='UTC').floor('15min')+pd.Timedelta(minutes=15)
        if target is not None:
            seconds=max(0,int((target-pd.Timestamp.now(tz='UTC')).total_seconds()))
            st.metric('Forecast time remaining',f'{seconds//60:02d}:{seconds%60:02d}')
            if not seconds: st.caption('Forecast expired; awaiting next model update.')
        st.caption('Latest trade is separate from the candle-based forecast. Polling, not streaming.')

@st.cache_data(ttl=15,show_spinner=False)
def book_snapshot():
    response=requests.get(URL+'/book',params={'level':2},timeout=8)
    response.raise_for_status()
    return response.json()

@st.fragment(run_every='5s')
def live():
    try:
        r=recent(); merged=pd.concat([d,r]); merged=merged[~merged.index.duplicated(keep='last')].sort_index().asfreq('min'); x=features(merged); stamp=x.index[-1]; close=stamp+pd.Timedelta(minutes=1); now=pd.Timestamp.now(tz='UTC'); anchor=now.floor('15min'); target=anchor+pd.Timedelta(minutes=15)
        st.session_state['forecast_target']=target
        stale=now-close>pd.Timedelta(minutes=2) or close>now or close<anchor
        anchor_stamp=anchor-pd.Timedelta(minutes=1)
        reference=merged.close.get(anchor_stamp,np.nan)
        if stale or not np.isfinite(reference):
            st.warning('WAIT — awaiting completed boundary candle or fresh data.'); return
        p=float(predict(m,x.tail(1))[0])
        st.metric('Fixed interval reference · Coinbase candle close',f'${reference:,.2f}')
        with st.container(border=True):
            st.caption('FIXED 15-MINUTE INTERVAL FORECAST')
            if stale: st.error('WAIT — market data is stale')
            elif not passed: st.warning('WAIT — model has not passed benchmark checks')
            elif .2<p<.8: st.warning('WAIT — weak directional score')
            elif p>=.8: st.success('UP — research signal')
            else: st.info('DOWN / FLAT — research signal')
            st.markdown(f'<div style="display:flex;justify-content:space-between;gap:12px;font-size:1.35rem;font-weight:700"><span style="color:#22a85a">UP {p:.0%}</span><span style="color:#e05252">DOWN / FLAT {1-p:.0%}</span></div><div style="display:flex;height:12px;border-radius:8px;overflow:hidden;margin:12px 0"><div style="width:{p*100:.3f}%;background:#22a85a"></div><div style="flex:1;background:#e05252"></div></div>',unsafe_allow_html=True)
            st.caption('Uncalibrated model scores, not verified probabilities.')
            st.write(f'Forecast ends: **{target:%H:%M UTC}**')
            st.caption(f'Interval starts: {anchor:%Y-%m-%d %H:%M UTC} · Model input: {close:%H:%M UTC} · Updated {now:%H:%M:%S UTC}')
        st.subheader('Historical return distribution')
        # Empirical 15-minute returns, not a conditional forecast distribution.
        returns=merged.close.pct_change(15,fill_method=None).dropna().tail(1440)*100
        hist=go.Figure(go.Histogram(x=returns,nbinsx=45,marker_color='#c9a66b',opacity=.8))
        hist.add_vline(x=0,line_dash='dash',line_color='#eee0bd')
        hist.update_layout(template='plotly_dark',paper_bgcolor='#131519',plot_bgcolor='#131519',height=240,margin=dict(l=8,r=8,t=12,b=35),xaxis_title='15-minute return (%)',yaxis_title='Count')
        st.plotly_chart(hist,use_container_width=True)
        st.caption('Recent historical returns, overlapping observations; not a predicted settlement distribution.')
        st.subheader('BTC/USD · market chart')
        hours=st.radio('Chart window',[1,3,6,12],index=1,horizontal=True,format_func=lambda h:f'{h}h')
        q=merged.tail(hours*60); fig=go.Figure(go.Candlestick(x=q.index,open=q.open,high=q.high,low=q.low,close=q.close)); fig.update_layout(template='plotly_dark',paper_bgcolor='#131519',plot_bgcolor='#131519',height=340,margin=dict(l=8,r=8,t=10,b=10),xaxis_rangeslider_visible=False,yaxis_side='right'); st.plotly_chart(fig,use_container_width=True)
        with st.expander('Market buying and selling pressure',expanded=True):
            try:
                j=book_snapshot(); bids=sum(float(z[1]) for z in j['bids'][:20]); asks=sum(float(z[1]) for z in j['asks'][:20]); share=bids/(bids+asks)
                st.write(f'**Buy orders {share:.0%} · Sell orders {1-share:.0%}**'); st.progress(share); st.caption('Top 20 order book levels; resting orders, not executed trades. Not used by the model.')
            except Exception: st.caption('Order book unavailable.')
    except Exception as e: st.error(f'Live update unavailable: {e}')
left,right=st.columns([1,2],gap='medium')
with left:
    live_quote()
    with st.container(border=True):
        st.caption('MODEL HEALTH')
        st.metric('Walk-forward accuracy',f'{acc:.1%}')
        st.metric('Baseline',f'{base:.1%}')
        st.caption(f'{len(t):,} historical tests · {n_selected} high-score forecasts')
        if not passed: st.warning('Benchmark not passed')
with right:
    live()
with st.expander('AI accuracy & historical testing'):
    st.metric('Walk-forward accuracy',f'{acc:.1%}')
    st.metric('Baseline accuracy',f'{base:.1%}')
    st.metric('Brier score (lower is better)',f'{brier:.3f}')
    st.metric('Test forecasts',len(t))
    st.metric('High-score subset accuracy',f'{selected_acc:.1%}' if n_selected else 'Unavailable')
    st.metric('High-score subset coverage',f'{n_selected/len(t):.1%}')
    st.caption(f'{n_selected} selected historical forecasts; fixed score cutoffs of 20% and 80%. Screening requires at least 100 selected forecasts, 75% subset accuracy, and overall benchmark checks. Scores are not calibrated probabilities.')
    st.caption('Four chronological test windows; 15-minute purge; one test per interval at rotating minute offsets. Passing checks does not establish future accuracy.')
    st.dataframe(t.assign(correct=(t.score>=.5)==t.actual).sort_index(ascending=False),use_container_width=True)
    st.download_button('Export historical test results',t.to_csv(),'backtest.csv')
st.caption('Research only. No automated trading or persistent live logging. Refreshes while open; reload to refresh training after cache expiry.')
