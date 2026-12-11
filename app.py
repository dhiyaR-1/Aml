
import streamlit as st
from src import visualization as vz

st.set_page_config(
    page_title="MoneyTrace",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Show Streamlit toolbar and status controls
st.set_option("client.toolbarMode", "developer")

# Define pages and their labels
page_data = [
    ("pages/0_Home.py", "Home", True),
    ("pages/1_Overview.py", "Overview", False),
    ("pages/2_Transaction_Network.py", "Transaction Network", False),
    ("pages/3_Investigation.py", "Investigation", False),
    ("pages/4_Motifs.py", "Motifs", False),
    ("pages/5_SVM.py", "SVM", False),
    ("pages/6_Markov.py", "Markov", False),
    ("pages/8_Early_Detection.py", "Early Detection", False),
    ("pages/7_Research_Comparison.py", "Research Comparison", False),
]

pages = [
    st.Page(path, title=label, default=default)
    for path, label, default in page_data
]

# Apply custom theme
st.markdown(vz.theme_css(), unsafe_allow_html=True)

# Configure navigation
try:
    nav = st.navigation(pages, position="hidden")
except TypeError:
    nav = st.navigation(pages)

# MoneyTrace branding
st.markdown(
    '<div class="mt-brand">'
    '<span class="mt-name">MoneyTrace</span>'
    '<span class="mt-tag">Graph-based anti-money-laundering detection</span>'
    '</div>',
    unsafe_allow_html=True
)

# Custom navigation bar
with st.container(key="mt_nav"):
    cols = st.columns(len(page_data))

    for c, (p, (_, label, _)) in zip(cols, zip(pages, page_data)):
        with c:
            st.page_link(p, label=label)

# Run selected page
nav.run()
