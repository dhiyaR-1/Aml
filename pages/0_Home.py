import streamlit as st
from src import data_loader as dl, visualization as vz

vz.setup("Home")
st.header("Home")
st.caption("Graph motifs and Markov chains extract features · SVM classifies · all analysis uses one reproducible sample (≤ 200,000 transactions).")
st.markdown("""
**Research question:** do Markov-chain features add detection capability beyond graph-motif features for identifying
potentially suspicious money movement? Graph motifs and Markov chains are *feature extractors*; the (class-weighted) SVM is the common classifier.

**Workflow:** Overview → Transaction Network → **Investigation** (select the account once) → Motifs → SVM → Markov → Research Comparison. All of them follow the same selected account.
""")
d = dl.get_data()
if d:
    st.success(f"Dataset loaded: {d[1]['filename']} · {d[1]['n']:,} transactions in analysis")
else:
    st.info("No dataset loaded yet.")
vz.legend()
