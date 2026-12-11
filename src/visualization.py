"""Shared styling and Plotly helpers."""
from __future__ import annotations
import numpy as np
import pandas as pd
import networkx as nx
import plotly.graph_objects as go
import plotly.express as px

RED, ORANGE, GREEN, NEUTRAL, INK = "#D62839", "#F2B705", "#2E9E5B", "#8793A3", "#EEF2F7"
NAVY = "#3B5B92"
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root{--bg:#0E1217;--surface:#151B23;--line:#232B36;--text:#D5DBE3;--muted:#8793A3;--accent:#6B9AC4}
html, body, .stApp, [class*="css"] {font-family:'IBM Plex Sans',-apple-system,'Segoe UI',sans-serif;}
.stApp{background:var(--bg)}
.block-container{padding-top:1.6rem!important;max-width:1400px}
h1,h2,h3,h4{font-weight:500!important;letter-spacing:-.005em;color:var(--text)!important}
h1{font-size:1.7rem!important} h2{font-size:1.35rem!important} h3{font-size:1.1rem!important}
[data-testid='stHeaderActionElements'],.stAppDeployButton,[data-testid='stStatusWidget']{display:none!important}
[data-testid='stHeader']{background:transparent!important;height:2rem}
hr{border-color:var(--line)!important}

/* brand */
.mt-brand{display:flex;align-items:baseline;gap:1rem;margin:.2rem 0 .9rem}
.mt-name{font-size:1.25rem;font-weight:600;letter-spacing:.01em;color:#EEF2F7}
.mt-tag{font-size:.85rem;color:var(--muted)}

/* nav: plain text tabs, underline marks the current page */
[data-testid='stSidebarNav'],[data-testid='stSidebar'],[data-testid='stSidebarCollapsedControl'],[data-testid='collapsedControl']{display:none!important}
.st-key-mt_nav{border-bottom:1px solid var(--line);margin-bottom:1.4rem}
.st-key-mt_nav [data-testid='stHorizontalBlock']{flex-wrap:wrap;gap:0!important;align-items:stretch}
.st-key-mt_nav [data-testid='stColumn']{width:auto!important;flex:0 0 auto!important;min-width:0!important}
.st-key-mt_nav [data-testid='stElementContainer']{margin:0}
.st-key-mt_nav a{display:block;padding:.65rem 1.05rem;border-radius:0;border-bottom:2px solid transparent;margin-bottom:-1px;
  color:var(--muted)!important;text-decoration:none!important;white-space:nowrap;background:transparent!important;
  transition:color .18s ease,border-color .18s ease}
.st-key-mt_nav a:hover{color:var(--text)!important;border-bottom-color:#3A4656}
.st-key-mt_nav a[aria-current='page']{color:#EEF2F7!important;border-bottom-color:var(--accent);font-weight:500}
.st-key-mt_nav a p{color:inherit!important;margin:0;font-size:.92rem}

/* smoother page switches: no greyed-out flash while rerunning, short fade-in for new content */
[data-stale='true']{opacity:1!important;transition:none!important}
[data-testid='stMain'] .block-container>div[data-testid='stVerticalBlock']>div:not(.st-key-mt_nav){animation:mtfade .22s ease-out}
@keyframes mtfade{from{opacity:.0}to{opacity:1}}

/* metric cards */
.mt-card{border:1px solid var(--line);border-radius:4px;padding:12px 14px;background:var(--surface);margin-bottom:8px}
.mt-card .l{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
.mt-card .v{font-size:1.45rem;font-weight:500;color:#EEF2F7;font-variant-numeric:tabular-nums;margin-top:2px}
.mt-card .s{font-size:.74rem;color:var(--muted)}
.mt-dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin:0 6px 0 14px}
.mt-muted{color:var(--muted)}

/* quieter alerts, flatter inputs */
[data-testid='stAlert']{background:var(--surface)!important;border:1px solid var(--line)!important;border-radius:4px!important;color:var(--text)!important}
[data-testid='stAlert'] svg{display:none}
[data-testid='stExpander']{border:1px solid var(--line)!important;border-radius:4px!important;background:transparent!important}
[data-baseweb='select']>div,input,textarea{border-radius:4px!important}
.stButton>button{border-radius:4px!important;font-weight:500;transition:background .18s ease,border-color .18s ease}
[data-testid='stDataFrame']{border:1px solid var(--line);border-radius:4px}
</style>"""


def theme_css(dark=True):
    return CSS


def setup(title="", icon=None):
    """Kept so the pages still call it; page config and theme are applied once in app.py."""
    return None


def cards(items, per_row=4):
    import streamlit as st
    for i in range(0, len(items), per_row):
        row = items[i:i + per_row]; cols = st.columns(per_row)
        for c, (l, v, *s) in zip(cols, row):
            c.markdown(f'<div class="mt-card"><div class="l">{l}</div><div class="v">{v}</div>'
                       f'<div class="s">{s[0] if s else "&nbsp;"}</div></div>', unsafe_allow_html=True)


def legend():
    import streamlit as st
    st.markdown(f'<span class="mt-dot" style="background:{RED}"></span>Laundering-labelled'
                f'<span class="mt-dot" style="background:{ORANGE}"></span>Model-flagged (SVM)'
                f'<span class="mt-dot" style="background:{GREEN}"></span>Non-laundering-labelled'
                f'<span style="margin-left:14px;color:#8793A3">&nbsp;|&nbsp; arrow = sender → receiver; node size = activity</span>',
                unsafe_allow_html=True)


def tx_view(rows, names, scores=None):
    t = pd.DataFrame({"Time": rows["ts"].values, "From": names[rows["si"].values], "To": names[rows["di"].values],
                      "Amount paid": rows["amt_paid"].values, "Paid cur.": rows["pay_cur"].values,
                      "Amount recv.": rows["amt_recv"].values, "Recv cur.": rows["recv_cur"].values,
                      "Format": rows["fmt"].values, "Laundering label": rows["y"].values})
    if scores is not None:
        t["SVM score"] = scores[rows.index.values]
    return t


def view_from_tx(sub, names, flag=None):
    """Aggregate transactions into (edges, nodes, node_style) for draw_graph; colours follow the dashboard legend."""
    g = sub.assign(_f=(flag[sub.index.values] if flag is not None else False)).groupby(["si", "di"]).agg(
        n=("y", "size"), lab=("y", "max"), flg=("_f", "max")).reset_index()
    edges, nstat = [], {}
    for r in g.itertuples(index=False):
        u, v = names[r.si], names[r.di]
        col = RED if r.lab > 0 else ORANGE if r.flg else GREEN
        edges.append((u, v, col, 1 + np.log1p(r.n), f"{u} → {v}<br>{r.n} tx, laundering-labelled: {int(r.lab > 0)}"))
        for x in (u, v):
            a = nstat.setdefault(x, [0, False, False]); a[0] += r.n; a[1] |= r.lab > 0; a[2] |= bool(r.flg)
    style = {x: (RED if a[1] else ORANGE if a[2] else GREEN, min(10 + 5 * np.sqrt(a[0]), 42),
                 f"{x}<br>{a[0]} tx in view") for x, a in nstat.items()}
    return list(nstat), edges, style


def draw_graph(nodes, edges, node_style, pos=None, height=520, key="g", selectable=False, highlight=None,
               labels=False, max_arrows=400):
    """edges: (u, v, colour, width, hover). Returns the clicked node (or None) when selectable."""
    import streamlit as st
    nodes = list(nodes)
    if pos is None:
        G = nx.Graph(); G.add_nodes_from(nodes); G.add_edges_from((e[0], e[1]) for e in edges)
        pos = nx.spring_layout(G, seed=42, k=1.2 / np.sqrt(max(len(nodes), 1)), iterations=60)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6); fig = go.Figure(); by = {}
    for u, v, c, w, h in edges:
        by.setdefault(c, []).append((u, v))
    for c, lst in by.items():
        ex, ey = [], []
        for u, v in lst:
            ex += [pos[u][0], pos[v][0], None]; ey += [pos[u][1], pos[v][1], None]
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=c, width=1.5), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[(pos[e[0]][0] + pos[e[1]][0]) / 2 for e in edges], y=[(pos[e[0]][1] + pos[e[1]][1]) / 2 for e in edges],
                             mode="markers", marker=dict(size=8, opacity=0), hovertext=[e[4] for e in edges], hoverinfo="text", showlegend=False))
    if len(edges) <= max_arrows:
        r = 0.035 * span
        for u, v, c, w, h in edges:
            (x0, y0), (x1, y1) = pos[u], pos[v]; d = np.hypot(x1 - x0, y1 - y0)
            if d > 1e-9:
                fig.add_annotation(x=x1 - (x1 - x0) / d * r, y=y1 - (y1 - y0) / d * r, ax=x0, ay=y0, xref="x", yref="y",
                                   axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1.4, arrowcolor=c, text="")
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers+text" if labels else "markers",
        text=nodes if labels else None, textposition="top center", customdata=[str(n) for n in nodes],
        hovertext=[node_style[n][2] for n in nodes], hoverinfo="text", showlegend=False,
        marker=dict(color=[node_style[n][0] for n in nodes], size=[node_style[n][1] for n in nodes],
                    line=dict(width=[3 if n == highlight else 1 for n in nodes], color=[INK if n == highlight else "#232B36" for n in nodes]))))
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=0, b=0), xaxis=dict(visible=False),
                      yaxis=dict(visible=False, scaleanchor="x"), plot_bgcolor="#151B23", showlegend=False)
    if selectable:
        try:
            ev = st.plotly_chart(fig, on_select="rerun", selection_mode="points", key=key)
            for p in ev["selection"]["points"]:
                cd = p.get("customdata")
                cd = cd[0] if isinstance(cd, (list, tuple)) and cd else cd
                if cd is not None:
                    return str(cd)
        except TypeError:
            st.plotly_chart(fig, key=key)
        return None
    st.plotly_chart(fig, key=key)


def heatmap(M, xl, yl=None, title="", fmt=".2f", xt="To state", yt="From state", scale="Blues"):
    fig = px.imshow(M, x=xl, y=yl or xl, text_auto=fmt, color_continuous_scale=scale, aspect="auto")
    fig.update_layout(title=title, xaxis_title=xt, yaxis_title=yt, margin=dict(l=0, r=0, t=40, b=0), height=360)
    return fig


def state_diagram(P, labels, thr=0.05):
    n = len(labels); ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    xy = np.c_[np.cos(ang), np.sin(ang)]; fig = go.Figure()
    for i in range(n):
        for j in range(n):
            if i == j or P[i, j] < thr: continue
            d = xy[j] - xy[i]; L = np.hypot(*d); u = d / L; nrm = np.array([-u[1], u[0]]) * 0.07
            a, b = xy[i] + u * 0.15 + nrm, xy[j] - u * 0.15 + nrm
            fig.add_annotation(x=b[0], y=b[1], ax=a[0], ay=a[1], xref="x", yref="y", axref="x", ayref="y", showarrow=True,
                               arrowhead=3, arrowwidth=1 + 5 * P[i, j], arrowcolor="#6B9AC4", text="")
            m = (a + b) / 2 + nrm * 1.6
            fig.add_annotation(x=m[0], y=m[1], text=f"{P[i, j]:.2f}", showarrow=False, font=dict(size=11, color=INK))
    fig.add_trace(go.Scatter(x=xy[:, 0], y=xy[:, 1], mode="markers+text", text=[f"{l}<br>stay {P[i, i]:.2f}" for i, l in enumerate(labels)],
                             textposition=["top center", "middle right", "bottom center", "middle left"][:n], marker=dict(size=34, color="#232B36", line=dict(width=2, color=INK)),
                             hoverinfo="skip"))
    fig.update_layout(height=460, margin=dict(l=20, r=20, t=10, b=10), xaxis=dict(visible=False, range=[-1.7, 1.7]),
                      yaxis=dict(visible=False, range=[-1.4, 1.4], scaleanchor="x"), showlegend=False, plot_bgcolor="#151B23")
    return fig


def ego_layout(focus, ins, outs, both):
    """Focus in the centre, pure senders on the left arc, pure receivers on the right arc, two-way partners above/below."""
    pos = {focus: (0.0, 0.0)}; r = max(1.8, 0.07 * max(len(ins), len(outs), 1))
    arc = lambda lo, hi, n: np.linspace(lo, hi, n) if n > 1 else np.array([(lo + hi) / 2])
    for lst, (lo, hi) in ((ins, (0.62 * np.pi, 1.38 * np.pi)), (outs, (-0.38 * np.pi, 0.38 * np.pi))):
        for x, t in zip(lst, arc(lo, hi, len(lst))): pos[x] = (r * np.cos(t), r * np.sin(t))
    for j, x in enumerate(both): pos[x] = (0.0, (0.7 + 0.35 * (j // 2)) * (1 if j % 2 == 0 else -1))
    return pos
