"""
LLM Brand Visibility Dashboard
------------------------------
Enter a brand and up to 5 competitors. An AI writes 10 NON-branded buyer queries, each query is
put to one or more AI assistants, and the app counts how often each brand is named. A person then
approves the fix list before a client report can be downloaded.

Run:
    pip install -r requirements.txt
    streamlit run brand_visibility_dashboard.py
"""

import json
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import visibility_core as core

st.set_page_config(page_title="LLM Brand Visibility", page_icon="📊", layout="wide")

PALETTE = ["#6C5CE7", "#00B894", "#FDCB6E", "#E17055", "#0984E3", "#E84393"]
CLEAR = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 1300px;}
    .hero h1 {font-size: 2.2rem; margin-bottom: 0;}
    .hero p {color: #8b8fa3; margin-top: .25rem;}
    .kpi {border: 1px solid #6C5CE7; box-shadow: 0 0 0 1px #6C5CE7 inset; border-radius: 16px; padding: 18px 20px;
          margin-bottom: 8px; background: linear-gradient(145deg, rgba(108,92,231,.10), rgba(0,184,148,.05));}
    .kpi .label {font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: #8b8fa3;}
    .kpi .value {font-size: 2rem; font-weight: 700; line-height: 1.2;}
    .kpi .sub {font-size: .85rem; color: #8b8fa3;}
    </style>
    <div class="hero"><h1>📊 LLM Brand Visibility</h1>
    <p>How often does an AI assistant recommend your brand vs. competitors on non-branded queries?</p></div>
    """,
    unsafe_allow_html=True,
)


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Sidebar inputs
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ AI assistants")
    chosen = st.multiselect("Assistants to check", list(core.PROVIDERS), default=["Google Gemini (free)"],
                            help="Pick two or more to compare them side by side on the same queries. "
                                 "The first one also writes the queries.")
    assistants = []
    for name in chosen:
        info = core.PROVIDERS[name]
        with st.container(border=True):
            st.markdown(f"**{name}**")
            key = st.text_input("API key", type="password", key=f"key_{name}")
            model = st.text_input("Model", info["models"][0], key=f"model_{name}")
            search = info["search"] and st.toggle("Use live web search", value=True, key=f"search_{name}")
            st.caption(info["note"])
            assistants.append(core.Assistant(name, key.strip(), model.strip() or info["models"][0], bool(search)))

    st.header("🏷️ Brands")
    brand_in = st.text_input("Your brand", placeholder="Acme")
    brand_site = st.text_input("Brand website", placeholder="acme.com")
    category_in = st.text_input("Category focus (optional)", placeholder="skincare, haircare")
    market_in = st.text_input("Target market / country", value="India")
    comp_in = st.text_area(
        "Competitors (one per line: Name | website)",
        placeholder="Globex | globex.com\nInitech | initech.com\nHooli | hooli.com", height=130,
        help="Add other spellings after a second bar: Mamaearth | mamaearth.in | Mama Earth, मामाअर्थ",
    )
    with st.expander("More options"):
        alias_in = st.text_input("Other spellings of your brand", placeholder="m caffeine, एमकैफीन",
                                 help="Separate with commas. Include common misspellings and Hindi spellings.")
        exact_in = st.text_input("Brands named after a common word", placeholder="Pilgrim",
                                 help="Separate with commas. These count only when the capital letters match, so "
                                      "“Pilgrim” counts and “a pilgrim” does not.")
        own_queries = st.text_area("Use these queries instead (one per line)", height=110,
                                   help="Reuse the same queries to compare two dates fairly.")
    run_clicked = st.button("🚀 Run analysis", type="primary", width="stretch")
    st.caption("Your API key and results stay in this browser session. This app does not save them. "
               "Queries go to the AI provider you pick. Do not enter personal or confidential information.")
    for a in assistants:
        st.caption(f"{a.provider}: {core.PROVIDERS[a.provider]['privacy']}")

    st.header("📂 Saved runs")
    saved = st.file_uploader("Open a saved run (.json)", type="json")
    if saved is not None:
        try:
            old_run = core.load_run(saved.getvalue())
            st.session_state["baseline"] = old_run
            st.caption(f"Loaded: {old_run['brands'][0]['name']}, {old_run['time'][:10]}. "
                       "It is now used as the “before” for change over time.")
            if st.button("Show this run", width="stretch"):
                st.session_state["run"] = old_run
            with st.expander("Its queries (copy into “Use these queries”)"):
                st.code("\n".join(old_run["queries"]), language=None)
        except ValueError as err:
            st.error(str(err))
    else:
        st.session_state.pop("baseline", None)

# ----------------------------------------------------------------------------
# Run
# ----------------------------------------------------------------------------
if run_clicked:
    brands = [core.make_brand(brand_in, brand_site, alias_in)] + core.parse_competitors(comp_in)
    exact = {n.strip().lower() for n in exact_in.split(",") if n.strip()}
    for b in brands:
        b["exact_case"] = b["name"].lower() in exact
    problems = core.validate_brands(brands)
    if not assistants:
        problems.append("Pick at least one AI assistant.")
    problems += [f"Enter an API key for {a.provider}." for a in assistants if not a.api_key]
    unknown = exact - {b["name"].lower() for b in brands}
    if unknown:
        problems.append("“Brands named after a common word” has a name that is not in your brand list: " + ", ".join(sorted(unknown)))
    queries = list(dict.fromkeys(q.strip() for q in own_queries.splitlines() if q.strip()))
    if len(queries) > 20:
        problems.append("Use 20 queries or fewer.")
    if problems:
        st.error("The check did not run.\n\n" + "\n".join(f"- {p}" for p in problems))
        st.stop()
    try:
        with st.status("Running analysis…", expanded=True) as status:
            st.session_state["run"] = core.run_check(assistants, brands, market_in.strip(), category_in.strip(),
                                                     queries or None, progress=st.write)
            status.update(label="Done ✅", state="complete", expanded=False)
    except Exception as err:
        text = str(err)
        for a in assistants:
            text = text.replace(a.api_key, "[key hidden]")
        hints = {"auth": "The provider did not accept the API key. ", "rate": "The provider's rate limit was reached. Wait and retry. ",
                 "busy": "The provider did not respond. Try again in a minute. ",
                 "model": "That model is not available. Check the model name. "}
        st.error(f"{hints.get(core.error_kind(err), '')}Details: {text[:600]}")
        st.stop()

# ----------------------------------------------------------------------------
# Landing state
# ----------------------------------------------------------------------------
if "run" not in st.session_state:
    st.info("Fill in the sidebar and click **Run analysis** to see your dashboard.")
    if st.button("👀 See a demo with made-up brands (no API key needed)"):
        st.session_state["run"] = core.demo_run()
        st.rerun()
    st.stop()

# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
run = st.session_state["run"]
brands, names = run["brands"], [b["name"] for b in run["brands"]]
me = names[0]
colors = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
frames = {r["provider"]: core.analyse(r["records"], brands) for r in run["results"]}
scores = {p: core.summarise(d, names) for p, d in frames.items()}

if run.get("demo"):
    st.warning("**Demo.** These brands and answers are made up to show how the tool works. Do not quote them as results.")

# ---------------- Side-by-side comparison ----------------
if len(run["results"]) > 1:
    st.subheader("🔀 Assistants side by side")
    st.caption("Every assistant was asked the same queries.")
    long = pd.concat([s.assign(Assistant=p) for p, s in scores.items()])
    fig = px.bar(long, x="Assistant", y="Visibility %", color="Brand", barmode="group", color_discrete_map=colors,
                 text="Visibility %", title="Visibility by assistant: % of answered queries naming the brand")
    fig.update_layout(height=360, xaxis_title=None, yaxis_title=None, yaxis_ticksuffix="%", **CLEAR)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame([{
        "Assistant": p, f"{me} visibility": f"{s.iloc[0]['Visibility %']}%",
        f"{me} Share of Model": f"{s.iloc[0]['Share of Model %']}%",
        "Most visible brand": s.loc[s["Visibility %"].idxmax(), "Brand"] if s["Visibility %"].max() else "None",
        "Queries answered": f"{int(frames[p]['OK'].sum())} of {len(frames[p])}",
    } for p, s in scores.items()]), width="stretch", hide_index=True)
    provider = st.radio("Show details for", list(frames), horizontal=True)
else:
    provider = run["results"][0]["provider"]

result = next(r for r in run["results"] if r["provider"] == provider)
df, summary = frames[provider], scores[provider]
answered, total_q = int(df["OK"].sum()), len(df)
good = [r for r in result["records"] if not r["error"]]
searched = sum(r["searched"] for r in good)

st.caption(f"{provider} · {result['model']} · {run['market'] or 'Global'} · {run['time'][:16].replace('T', ' ')} · run {run['run_id']}")

if answered < total_q:
    st.warning(f"{total_q - answered} of {total_q} queries failed and are left out of every score. "
               "Re-run for a fuller result. First error: " + df.loc[~df["OK"], "Error"].iloc[0][:200])
if not answered:
    st.error(f"{provider} answered no queries, so there is nothing to score.")
    st.stop()
if not run.get("demo"):
    if result["search_requested"] and searched < answered:
        st.warning(f"Web search was on, but only {searched} of {answered} answers used it. "
                   "The rest came from the model's own knowledge.")
    elif not searched:
        st.info("These answers come from the model's own knowledge, not live web search.")
    for note in dict.fromkeys(n for r in good for n in r["notes"] if "Web search" not in n):
        st.warning(note)
if len(run["queries"]) < core.N_QUERIES and run["query_source"].startswith("written"):
    st.info(f"Only {len(run['queries'])} neutral queries could be written. Queries that named a tracked brand were removed.")

selected = st.multiselect("Brands shown", names, default=names) or names
sview = summary[summary["Brand"].isin(selected)]

mine = summary.iloc[0]
rank = int(summary["Total mentions"].rank(ascending=False, method="min").iloc[0])
c1, c2, c3, c4 = st.columns(4)
with c1: kpi("Your mentions", int(mine["Total mentions"]), f"across {answered} answered queries")
with c2: kpi("Visibility", f'{mine["Visibility %"]}%', "queries where you appear")
with c3: kpi("Share of Model", f'{mine["Share of Model %"]}%', "of all tracked-brand mentions")
with c4: kpi("Rank", f"#{rank}" if mine["Total mentions"] else "–", f"of {len(names)} brands")

left, right = st.columns([3, 2])
with left:
    fig = px.bar(sview, x="Brand", y="Share of Model %", color="Brand", color_discrete_map=colors,
                 text=sview["Share of Model %"].map(lambda v: f"{v}%"), title="Share of Model: % of all brand mentions")
    fig.update_traces(textposition="outside", marker_cornerradius=8, cliponaxis=False)
    fig.update_layout(showlegend=False, height=380, yaxis_title=None, xaxis_title=None, yaxis_ticksuffix="%", **CLEAR)
    st.plotly_chart(fig, width="stretch")
with right:
    fig = px.bar(sview.sort_values("Visibility %"), x="Visibility %", y="Brand", orientation="h", color="Brand",
                 color_discrete_map=colors, text="Visibility %", title="Visibility: % of queries naming the brand")
    fig.update_layout(showlegend=False, height=380, yaxis_title=None, xaxis_title=None, xaxis_ticksuffix="%", **CLEAR)
    st.plotly_chart(fig, width="stretch")

heat = df[df["OK"]].set_index("Query")[selected]
fig = px.imshow(heat.values, x=selected, y=[q[:75] + "…" if len(q) > 75 else q for q in heat.index], text_auto=True,
                color_continuous_scale="Purples", aspect="auto", title="Mentions per query")
fig.update_layout(height=120 + 30 * len(heat), coloraxis_showscale=False, **CLEAR)
st.plotly_chart(fig, width="stretch")

# ---------------- Change over time ----------------
baseline = st.session_state.get("baseline")
if baseline and baseline["run_id"] != run["run_id"]:
    st.subheader("📅 Change over time")
    table, reason = core.change_since(baseline, run, provider)
    if table is None:
        st.info(reason)
    else:
        st.caption(f"Before: {baseline['time'][:10]}. Now: {run['time'][:10]}. AI answers vary between runs, "
                   "so treat small changes as noise.")
        st.dataframe(table, width="stretch", hide_index=True)

# ---------------- Who beats you ----------------
st.subheader("🥊 Who beats you")
diag = core.competitor_diagnostics(df, names)
fig = go.Figure()
fig.add_bar(x=diag["Competitor"], y=diag["Appears where you are missing"], name="Appears where you are missing", marker_color="#E17055")
fig.add_bar(x=diag["Competitor"], y=diag["Ranks ahead of you"], name="Ranks ahead of you", marker_color="#FDCB6E")
fig.update_layout(barmode="stack", height=320, title="Queries where each competitor beats you",
                  legend=dict(orientation="h", y=-0.2), **CLEAR)
st.plotly_chart(fig, width="stretch")
st.dataframe(diag, width="stretch", hide_index=True)
doms = core.cited_domains(df)
if doms:
    st.caption("Most cited sources (answers citing each): " + ", ".join(f"{d} ({n})" for d, n in doms))

# ---------------- Query verdicts and saved answers ----------------
st.subheader("🔍 Query by query")
st.caption("Position is the order among your tracked brands. Open a query to read the AI's full answer.")
only_missing = st.checkbox("Only queries where my brand is NOT mentioned")
for _, r in (df[df["OK"] & (df[me] == 0)] if only_missing else df).iterrows():
    icon, verdict, _ = core.query_status(r, names)
    with st.expander(f"{icon} {r['Query']}: {verdict}"):
        if not r["OK"]:
            st.error(r["Error"])
            continue
        st.caption(" · ".join(f"{n}: {int(r[n])}" for n in selected))
        st.markdown(r["Answer"])
        if r["Sources"]:
            st.caption("Sources: " + " · ".join(r["Sources"].splitlines()[:6]))

st.subheader("Scorecard")
st.dataframe(sview, width="stretch", hide_index=True, column_config={
    "Avg. position": st.column_config.NumberColumn(format="%.2f"),
    "Visibility %": st.column_config.NumberColumn(format="%.1f%%"),
    "Share of Model %": st.column_config.NumberColumn(format="%.1f%%")})

# ---------------- What to fix: human approval ----------------
st.subheader("🛠️ What to fix: review and approve")
st.markdown("**Step 1.** Read each AI-written fix. Edit it if needed, then approve or reject it. "
            "**Step 2.** Sign off. Only then can the client report be downloaded, and only approved fixes go in it.")
tag = f"{run['run_id']}_{provider}"
icons = {"high": "🔴", "medium": "🟠", "low": "🟢"}
decided, approved = 0, []
for i, f in enumerate(result["fixes"], 1):
    priority = f["priority"] or "Medium"
    with st.container(border=True):
        st.markdown(f"**{icons.get(priority.lower(), '🟠')} {priority} · Fix {i}**")
        if f.get("source") == "rule":
            st.caption("The AI could not write fixes for this run, so this is a standard suggestion.")
        edited = {"priority": priority}
        edited["issue"] = st.text_area("Issue", f["issue"], key=f"{tag}_issue{i}", height=70)
        edited["evidence"] = st.text_area("Evidence", f["evidence"], key=f"{tag}_evidence{i}", height=100)
        edited["action"] = st.text_area("Action", f["action"], key=f"{tag}_action{i}", height=120)
        warnings = core.check_fix(edited, df, names)
        for w in warnings:
            st.warning(f"Check this: {w}")
        choice = st.radio("Decision", ["Not reviewed", "Approve", "Reject"], horizontal=True, key=f"{tag}_decision{i}")
        decided += choice != "Not reviewed"
        if choice == "Approve":
            approved.append(edited)

with st.container(border=True):
    st.markdown(f"**Sign-off** · {decided} of {len(result['fixes'])} fixes reviewed, {len(approved)} approved")
    with st.expander("Counts from this run, to check the evidence against"):
        for line in core.facts(df, names)[0]:
            st.markdown(f"- {line}")
    s1, s2 = st.columns(2)
    reviewer = s1.text_input("Reviewer name", key=f"{tag}_reviewer").strip()
    role = s2.text_input("Reviewer role", key=f"{tag}_role", placeholder="Account strategist").strip()
    ready = decided == len(result["fixes"]) and bool(reviewer and role)
    if st.button("✅ I checked these fixes against the saved answers. Sign off", disabled=not ready, type="primary"):
        st.session_state[f"{tag}_signed"] = json.dumps([approved, reviewer, role])
        st.session_state[f"{tag}_signed_on"] = datetime.now(core.IST).strftime("%d %b %Y")
    signed = st.session_state.get(f"{tag}_signed")
    if not ready:
        st.caption("Decide on every fix and fill in the reviewer's name and role to sign off.")
    if signed and signed == json.dumps([approved, reviewer, role]):
        date = st.session_state[f"{tag}_signed_on"]
        st.success(core.ai_label(reviewer, role, date))
        st.download_button("⬇️ Download client report (HTML, print to PDF)",
                           core.client_report(run, result, approved, reviewer, role, date),
                           f"ai_visibility_{run['run_id']}.html", "text/html")
    elif signed:
        st.warning("Something changed after sign-off. Review it and sign off again.")

# ---------------- Evidence and cost ----------------
st.subheader("🧾 Save this run")
usage = result["usage"]
rate = st.number_input("Rupees per US dollar (enter today's rate)", min_value=0.0, value=0.0, step=0.5)
cost = usage["cost_usd"]
if cost is None:
    cost_text = "unknown for this model"
else:
    cost_text = f"${cost:.4f}" + (f" (about Rs {cost * rate:.2f})" if rate else "")
st.markdown(f"**{usage['calls']}** AI calls · **{usage['tokens_in']:,}** tokens in · **{usage['tokens_out']:,}** tokens out · "
            f"**{usage['searches']}** web searches · list-price cost **{cost_text}** · run time **{run['seconds']:.0f} s**")
st.caption("The cost is an estimate from list prices checked on 14 Dec 2026. On a free-tier key you pay nothing. "
           "Use the provider's own usage page as evidence. Run time covers all assistants in this run.")
d1, d2, d3 = st.columns(3)
d1.download_button("⬇️ Save run (JSON)", json.dumps(run, ensure_ascii=False, indent=1),
                   f"run_{run['run_id']}.json", "application/json", width="stretch",
                   help="Keeps every answer. Open it later to check a result or compare two dates. Holds no API key.")
d2.download_button("⬇️ Results (CSV)", df.drop(columns=[c for c in df if c.endswith("__rank")]).to_csv(index=False).encode("utf-8-sig"),
                   f"results_{run['run_id']}.csv", "text/csv", width="stretch")
blind = df.loc[df["OK"], ["Query", "Answer"]].assign(**{"Brands you see, in order (write this before opening the tool's results)": ""})
d3.download_button("⬇️ Blind scoring sheet (CSV)", blind.to_csv(index=False).encode("utf-8-sig"),
                   f"blind_{run['run_id']}.csv", "text/csv", width="stretch",
                   help="Queries and answers without the tool's counts, for the 25-case test.")
