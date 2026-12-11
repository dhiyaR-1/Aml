# MoneyLaun – MONEYTRACE
pip install -r requirements.txt
Put HI-Small_Trans.csv in data/ (or upload it on the Overview page), then: streamlit run app.py
Analysis is capped at MAX_TRANSACTIONS = 200000 (src/data_loader.py), stratified, random_state=42.
