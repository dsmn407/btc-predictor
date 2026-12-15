import time
import math
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title='BTC Super Robot | V9', layout='wide')
URL = 'https://api.exchange.coinbase.com/products/BTC-USD'
st.markdown('''<style>.stApp,[data-testid="stHeader"]{background:#0b0d10;color:#e9e4d8} h1,h2,h3,[data-testid="stMetricValue"]{color:#e8c98b!important}.block-container{max-width:1300px;padding-top:3rem}</style>''',unsafe_allow_html=True)
st.title('₿ BTC SUPER ROBOT · V9')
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
            st.subheader('Experimental direction baseline')
            direction = 'UP' if price > target else 'DOWN / FLAT'
            st.write(f'**{direction}** — assumes the latest Coinbase price persists until expiry.')
            st.caption('Paper research only. This baseline is not a calibrated probability or a verified Kalshi prediction.')
        fig=go.Figure(go.Candlestick(x=q.time,open=q.open,high=q.high,low=q.low,close=q.close))
        if target: fig.add_hline(y=target,line_color='#c9a66b',line_dash='dash',annotation_text='Price to beat')
        fig.update_layout(template='plotly_dark',paper_bgcolor='#131519',plot_bgcolor='#131519',height=350,xaxis_rangeslider_visible=False,margin=dict(l=8,r=8,t=20,b=10),yaxis_side='right')
        st.plotly_chart(fig,use_container_width=True)
    except Exception as e: st.warning(f'Chart unavailable: {e}')
    st.caption('Quote polls every second while open; candles refresh every 30 seconds. A new interval requires a new reference.')

dashboard()
