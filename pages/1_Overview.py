
import streamlit as st
from src import data_loader as dl, graph_analysis as ga, visualization as vz

vz.setup("Overview")
st.header("Overview")
st.caption(
    f"Complete CSVs can be uploaded; at most MAX_TRANSACTIONS = "
    f"{dl.MAX_TRANSACTIONS:,} are analysed "
    f"(stratified, random_state={dl.SEED})."
)


def run_load(src, name):
    try:
        with st.status("Loading dataset...", expanded=True) as status:
            status.write("Reading CSV file...")

            df, meta = dl.load_source(src, name)

            status.write("Validating transaction data...")
            dl.set_data(df, meta)
            st.session_state["loaded_key"] = key

            status.update(
                label="Dataset loaded successfully!",
                state="complete",
                expanded=False
            )

    except dl.DataError as e:
        st.error(f"Validation failed: {e}")

    except MemoryError:
        st.error(
            "Out of memory while reading the file. "
            "Close other programs or use a smaller CSV."
        )

    except Exception as e:
        st.error(f"Could not process the file: {type(e).__name__}: {e}")


src = st.radio(
    "Data source",
    ["Upload CSV", "Local file (data/ folder)"],
    horizontal=True
)

if src == "Upload CSV":
    up = st.file_uploader(
        "Transaction CSV (IBM AML layout)",
        type=["csv"]
    )

    if up is not None:
        key = f"up:{up.name}:{up.size}"

        if st.session_state.get("loaded_key") != key:
            run_load(up, up.name)

else:
    files = dl.local_files()

    path = st.selectbox(
        "Local CSV found in data/",
        files
    ) if files else None

    path = st.text_input(
        "…or full path to a CSV",
        value=path or ""
    )

    if not files:
        st.caption(
            "Place e.g. HI-Small_Trans.csv in the data/ folder, "
            "or paste a full path."
        )

    key = f"local:{path}"

    if path and st.button("Load local file", type="primary"):
        run_load(path, path.replace("\\", "/").split("/")[-1])


d = dl.get_data()

if not d:
    st.info("Load a dataset to see statistics.")
    st.stop()

df, meta = d

st.success(
    f"{meta['filename']} – validation passed ({meta['n']:,} usable rows)."
)

if meta["sampled"]:
    st.warning(
        f"Sampling performed: the file has {meta['orig_n']:,} transactions; "
        f"{meta['selected_n']:,} were selected "
        f"(stratified by 'Is Laundering', random_state={meta['seed']}). "
        f"Every page uses this selected dataset."
    )
else:
    st.info(
        f"No sampling needed ({meta['orig_n']:,} ≤ {meta['max_n']:,}); "
        f"all transactions are used."
    )

if meta["dropped"]:
    st.warning(
        f"{meta['dropped']:,} selected rows were dropped "
        f"(unparseable timestamp or missing account/bank)."
    )

if not meta["has_label"]:
    st.warning(
        "No 'Is Laundering' column: labels, supervised models "
        "and label-based statistics are unavailable."
    )

with st.expander("Detected column mapping"):
    st.json({k: v for k, v in meta["cols"].items()})


with st.spinner("Detecting graph patterns…"):
    motifs = ga.get_motifs()

n_pat = sum(v["count"] for v in motifs.values())

lab = lambda v: f"{v:,}" if meta["has_label"] else "n/a"

vz.cards([
    ("Original transactions", f"{meta['orig_n']:,}"),
    (
        "Selected for analysis",
        f"{meta['n']:,}",
        "sampled" if meta["sampled"] else "all rows"
    ),
    ("Unique accounts", f"{meta['accounts']:,}", "no account limit"),
    ("Laundering-labelled", lab(meta["pos"])),
    ("Non-laundering-labelled", lab(meta["neg"])),
    (
        "% laundering-labelled",
        f"{meta['pct']:.3f}%" if meta["has_label"] else "n/a"
    ),
    (
        "Detected graph patterns",
        f"{n_pat:,}",
        "default motif settings (page 5)"
    )
])

st.caption(f"Time span: {df['ts'].min()} → {df['ts'].max()}")

vz.legend()
