import time
import math
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title='BTC Super Robot | V10', layout='wide')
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

@st.cache_data(ttl=30,show_spinner=False)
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
        # Illustrative persistence baseline, not a trained AI or official settlement forecast.
        if target and price is not None:
            st.subheader('01 / Persistence research baseline')
            direction = 'UP' if price > target else 'DOWN / FLAT'
            st.markdown(f'### {direction}')
            st.caption('Assumes the latest Coinbase price persists until expiry.')
            st.caption('Paper research only. This baseline is not a calibrated probability or a verified Kalshi prediction.')
        fig=go.Figure(go.Candlestick(x=q.time,open=q.open,high=q.high,low=q.low,close=q.close,increasing_line_color='#39d6a0',decreasing_line_color='#f16d83'))
        if target: fig.add_hline(y=target,line_color='#c9a66b',line_dash='dash',annotation_text='Price to beat')
        fig.update_layout(template='plotly_dark',paper_bgcolor='#0d121b',plot_bgcolor='#0d121b',height=440,xaxis_rangeslider_visible=False,margin=dict(l=8,r=8,t=20,b=10),yaxis_side='right')
        st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.warning(f'Chart unavailable: {e}')
    st.caption('Quote polls every second while open; candles refresh every 30 seconds. A new interval requires a new reference.')

dashboard()
