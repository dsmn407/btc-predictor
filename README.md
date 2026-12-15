# BTC Predictor AI
Research prototype. No API key required. Uses Coinbase public one-minute candles, about 60 hours of history, a chronological holdout with a 15-minute gap and non-overlapping test forecasts. Scores are not calibrated probabilities. No trading integration.

## Deploy from iPad
1. Create a GitHub repository at github.com/new.
2. Extract this ZIP in Files. Upload app.py and requirements.txt to the repository root using Add file > Upload files.
3. Sign into share.streamlit.io with GitHub, create an app, select your repository and app.py, then deploy.
4. Open the deployed URL in Safari, Share > Add to Home Screen.

Free hosting may sleep or block exchange access. Refresh manually to retrieve new data. Live API access and deployment have not been verified. This prototype does not run continuously or persist predictions. For local use: pip install -r requirements.txt; streamlit run app.py.
