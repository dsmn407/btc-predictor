import requests, pandas as pd, numpy as np, streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss
import time
st.set_page_config(page_title='BTC Predictor AI',layout='wide')
st.title('BTC Predictor AI')
st.caption('Research prototype • Coinbase BTC-USD • 15-minute rolling forecast')
@st.cache_data(ttl=60)
def load():
    end=pd.Timestamp.now(tz='UTC').floor('min'); frames=[]
    for i in range(12):
        e=end-pd.Timedelta(minutes=299*i); s=e-pd.Timedelta(minutes=299)
        r=requests.get('https://api.exchange.coinbase.com/products/BTC-USD/candles',params={'granularity':60,'start':s.isoformat(),'end':e.isoformat()},timeout=15); r.raise_for_status()
        frames.append(pd.DataFrame(r.json(),columns=['time','low','high','open','close','volume']))
        time.sleep(.15)
    d=pd.concat(frames).drop_duplicates('time').sort_values('time'); d.index=pd.to_datetime(d.time,unit='s',utc=True); d=d.drop(columns='time'); d=d[d.index<end].asfreq('min'); return d
try: d=load()
except Exception as e: st.error(f'Market data unavailable: {e}'); st.stop()
c=d.close; ret=c.pct_change(fill_method=None); x=pd.DataFrame(index=d.index)
for n in [1,3,5,15,30,60]:
    x[f'return_{n}']=c.pct_change(n,fill_method=None); x[f'volatility_{n}']=ret.rolling(n).std() if n>1 else ret.abs(); x[f'volume_{n}']=d.volume/d.volume.rolling(max(n,5)).mean()-1
x['range']=(d.high-d.low)/c; x['ema_gap']=c.ewm(span=12).mean()/c.ewm(span=26).mean()-1
future=c.shift(-15); valid=x.replace([np.inf,-np.inf],np.nan).dropna(); labeled=valid.loc[future.loc[valid.index].notna() & c.loc[valid.index].notna()]; y=(future>c).astype(int)
if len(labeled)<500 or valid.empty: st.error('Not enough complete market history.'); st.stop()
cut=labeled.index[int(len(labeled)*.75)]; train=labeled[labeled.index<cut-pd.Timedelta(minutes=15)]; test=labeled[labeled.index>=cut].iloc[::15]
if y.loc[train.index].nunique()<2 or len(test)<10: st.error('Insufficient varied training or test data.'); st.stop()
model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,l2_regularization=2,random_state=42); model.fit(train,y.loc[train.index]); p=model.predict_proba(test)[:,1]; actual=y.loc[test.index]
a,b,c1=st.columns(3); a.metric('Held-out accuracy',f'{accuracy_score(actual,p>=.5):.1%}'); b.metric('Brier score',f'{brier_score_loss(actual,p):.3f}'); c1.metric('Test forecasts',len(test)); st.caption(f'Majority-class baseline on test: {max(actual.mean(),1-actual.mean()):.1%}. Short sample; not evidence of durable predictive power.')
model.fit(labeled,y.loc[labeled.index]); latest=valid.iloc[[-1]]; stamp=latest.index[0]; prob=model.predict_proba(latest)[0,1]; price=float(d.close.loc[stamp]); stale=pd.Timestamp.now(tz='UTC')-stamp>pd.Timedelta(minutes=3)
if stale: st.warning('Latest complete data is stale; forecast withheld.')
else:
    a,b,c1=st.columns(3); a.metric('Last closed candle',f'${price:,.2f}'); b.metric('Model score UP',f'{prob:.1%}'); c1.metric('Model score DOWN / flat',f'{1-prob:.1%}'); st.info('Low confidence / no clear signal' if .4<prob<.6 else 'Directional model signal — not a verified probability or trading recommendation'); st.caption(f'Reference candle closes {(stamp+pd.Timedelta(minutes=1)):%Y-%m-%d %H:%M} UTC; target {(stamp+pd.Timedelta(minutes=16)):%H:%M} UTC')
import plotly.graph_objects as go
q=d.tail(120); fig=go.Figure(go.Candlestick(x=q.index,open=q.open,high=q.high,low=q.low,close=q.close)); fig.update_layout(height=420,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True)
st.subheader('Held-out predictions'); st.dataframe(pd.DataFrame({'UP score':p,'Actual UP':actual,'Correct':(p>=.5)==actual}).sort_index(ascending=False),use_container_width=True)
st.caption('Scores are uncalibrated. Flat outcomes count as down/not up. No live order book, persistent logging, or automated trading in this prototype.')
if st.button('Refresh market data'): st.cache_data.clear(); st.rerun()
