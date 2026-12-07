"""FixMate dashboard (Streamlit). Talks to the FastAPI backend over HTTP only.

Run the API first:   uvicorn fixmate.api.main:app --host 127.0.0.1 --port 8000
Then the dashboard:  streamlit run fixmate/ui/app.py
(Set FIXMATE_API_URL if the API is not at http://127.0.0.1:8000.)
"""

from __future__ import annotations

import html
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# `streamlit run fixmate/ui/app.py` only puts fixmate/ui on sys.path; add the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fixmate.ui.client import ApiError, FixMateApi  # noqa: E402

st.set_page_config(page_title="FixMate AI", page_icon="🛠️", layout="wide")
api = FixMateApi()

ARMS = {"rerank": "SIE dense + SIE rerank", "dense": "SIE dense only", "keyword": "Keyword (BM25, no SIE)"}
ARM_SHORT = {"keyword": "Keyword (BM25)", "dense": "SIE dense", "rerank": "SIE dense + rerank"}
STATUS_ICON = {"fixed": "✅", "rejected": "⛔", "needs_info": "❓", "verification_failed": "❌", "patch_failed": "❌",
               "error": "⚠️", "refused": "🛑", "awaiting_approval": "⏳", "running": "🔄", "queued": "🕒", "unknown": "•",
               "incomplete": "⚪"}
STATUS_TEXT = {"fixed": "Fixed and verified", "rejected": "Rejected by reviewer", "needs_info": "Agent needs more information",
               "verification_failed": "Verification failed", "patch_failed": "No valid patch", "error": "Error",
               "refused": "Refused (safety)", "awaiting_approval": "Waiting for your approval", "running": "Running",
               "queued": "Queued", "unknown": "Unknown", "incomplete": "Did not finish"}
FINISHED = ("incomplete", "fixed", "rejected", "needs_info", "verification_failed", "patch_failed", "error", "refused")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1400px;}
      .fm-hero {background: linear-gradient(120deg, #2B1E6B 0%, #1A1D29 55%, #12352F 100%);
                border: 1px solid #2E3245; border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;}
      .fm-hero h1 {font-size: 1.9rem; margin: 0 0 4px 0; color: #FFFFFF;}
      .fm-hero p {margin: 0; color: #B9BDD0; font-size: 1.0rem;}
      .fm-pill {display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem;
                margin: 8px 6px 0 0; background: #242838; border: 1px solid #343A52; color: #D6D9E6;}
      .fm-card {background: #1A1D29; border: 1px solid #2E3245; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;}
      .fm-card h4 {margin: 0 0 6px 0; font-size: 1.02rem;}
      .fm-muted {color: #9AA0B8; font-size: 0.88rem;}
      .fm-bar {height: 8px; border-radius: 6px; background: #2A2E40; overflow: hidden; margin: 8px 0 6px 0;}
      .fm-bar > div {height: 100%; background: linear-gradient(90deg, #7C5CFF, #33D69F);}
      .fm-tag {display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; margin-left: 6px;}
      .fm-ok {background: #133D2E; color: #5EF0B0;} .fm-warn {background: #42330F; color: #FFCE5C;}
      .fm-bad {background: #4A1820; color: #FF8A98;}
      div[data-testid="stMetric"] {background: #1A1D29; border: 1px solid #2E3245; border-radius: 14px; padding: 12px 16px;}
      section[data-testid="stSidebar"] {background: #12141D;}
    </style>
    """,
    unsafe_allow_html=True,
)


def call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(str(exc))
        return None


def hero(title: str, subtitle: str, pills: list[str] | None = None) -> None:
    tags = "".join(f'<span class="fm-pill">{html.escape(p)}</span>' for p in (pills or []))
    st.markdown(f'<div class="fm-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p>{tags}</div>',
                unsafe_allow_html=True)


def pct(value) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.0f}%"


# ------------------------------------------------------------------- sidebar

st.sidebar.markdown("## 🛠️ FixMate AI")
st.sidebar.caption("Evidence-driven software repair agent")
status = call(api.status)
if status is None:
    st.sidebar.error(
        f"API offline: cannot reach `{api.base_url}`.\n\nSet `FIXMATE_API_URL` (environment or Streamlit secrets), "
        "or start a local API with:\n\n`uvicorn fixmate.api.main:app --host 127.0.0.1 --port 8000`"
    )
    st.stop()
llm = status["llm"]
st.sidebar.markdown(
    f"**Reasoning LLM:** `{llm['model']}`  \n"
    f"**Inference:** {'SIE (Superlinked)' if llm['inference'] == 'sie' else 'external provider: ' + llm['provider']}"
)
if llm.get("note"):
    st.sidebar.caption(llm["note"])
st.sidebar.markdown(f"**SIE embed:** `{status['sie_models']['embed']}`  \n**SIE rerank:** `{status['sie_models']['rerank']}`")

repos = call(api.repos) or []
repo_names = [r["name"] for r in repos]
repo = st.sidebar.selectbox("Repository", repo_names) if repo_names else None
PAGES = ["Diagnose", "Repair runs", "Approvals", "Benchmark", "Cases", "Repositories"]
ICONS = {"Diagnose": "🔎", "Repair runs": "🔧", "Approvals": "✋", "Benchmark": "📊", "Cases": "🧪", "Repositories": "📁"}
pending_count = len(call(api.approvals) or [])
requested = st.query_params.get("page", "Diagnose")  # deep links, e.g. ?page=Benchmark
page = st.sidebar.radio(
    "Page", PAGES, index=PAGES.index(requested) if requested in PAGES else 0,
    format_func=lambda p: f"{ICONS[p]}  {p}" + (f"  ({pending_count})" if p == "Approvals" and pending_count else ""),
)
if st.query_params.get("run") and "run_id" not in st.session_state:
    st.session_state["run_id"] = st.query_params["run"]
st.sidebar.divider()
st.sidebar.warning(f"Isolation: {status['isolation']}")
if status.get("active_runs"):
    st.sidebar.info(f"Active runs: {len(status['active_runs'])}")


# ------------------------------------------------------------------- widgets


def render_hits(hits):
    for hit in hits:
        with st.expander(f"#{hit['rank']}  {hit['path']}::{hit['symbol'] or '<module>'}  ·  score {hit['score']}"):
            st.code(hit["code"], language="python")


def render_diagnosis(diagnosis):
    for h in diagnosis["hypotheses"]:
        with st.container(border=True):
            label = f"#{h['rank']}  `{h['path']}::{h['symbol']}`" if h["path"] else f"#{h['rank']}  (not located in retrieved code)"
            st.markdown(f"**{label}**" + ("" if h["grounded"] else "  ⚠️ *not grounded in retrieved code*"))
            score = max(0.0, min(1.0, float(h["score"])))
            st.markdown(
                f'<div class="fm-bar"><div style="width:{score * 100:.0f}%"></div></div>'
                f'<span class="fm-muted">combined score {h["score"]} · model confidence {h["confidence"]} · '
                f'evidence valid {pct(h["evidence_fraction"])}</span>',
                unsafe_allow_html=True,
            )
            st.caption(h["mechanism"])
    if diagnosis["action"] == "ask":
        st.warning("The agent is **not sure** and asks instead of patching:\n\n" + "\n".join(f"- {r}" for r in diagnosis["reasons"]))
        for q in diagnosis["questions"]:
            st.markdown(f"❓ {q}")
    else:
        st.success("Decision: proceed to a patch")


def render_status(status_value: str) -> None:
    icon, text = STATUS_ICON.get(status_value, "•"), STATUS_TEXT.get(status_value, status_value)
    st.subheader(f"{icon} {text}")


# --------------------------------------------------------------------- pages

if page == "Diagnose":
    hero("Diagnose a failure", "Paste a failing test or traceback. FixMate retrieves the code with SIE, ranks root-cause "
         "hypotheses and proposes a minimal patch. Nothing is written here.",
         ["SIE Encode", "SIE Score (rerank)", "SIE Extract", "LLM reasoning"])
    st.header("Diagnose a failure")
    if not repo:
        st.info("Register a repository first.")
        st.stop()
    commits = next(r for r in repos if r["name"] == repo)["indexed_commits"]
    cases = call(api.cases) or []
    left, right = st.columns([3, 2])
    with right:
        example = st.selectbox("Load a real failing case (optional)", ["(none)"] + [c["id"] for c in cases],
                               help="Each case is a real networkx bug, reproduced on this machine.", key="case_loader")
        chosen = next((c for c in cases if c["id"] == example), None)
        if chosen and st.session_state.get("loaded_case") != chosen["id"]:
            st.session_state["failure_input"] = chosen["failure_text"]
            st.session_state["loaded_case"] = chosen["id"]
        if chosen:
            st.caption(f"{chosen['subject']}")
        default_commit = chosen["parent_commit"][:12] if chosen else None
        options = commits or []
        commit = st.selectbox("Indexed commit (the code to search)", options,
                              index=options.index(default_commit) if default_commit in options else 0) if options else None
        arm = st.radio("Retrieval", list(ARMS), format_func=ARMS.get)
        with_patch = st.checkbox("Also propose a patch (dry run)", value=True)
    with left:
        failure = st.text_area("Failing pytest output or traceback", height=300, key="failure_input")
    col1, col2, _ = st.columns([1, 1, 3])
    if col1.button("Retrieve code only", disabled=not failure.strip()):
        result = call(api.retrieve, repo, failure, arm, 10, commit)
        if result:
            u = result["sie_usage"]
            st.caption(f"SIE: {u['calls']} calls · {u['cache_hits']} cache hits · {u['credits']} credits")
            render_hits(result["hits"])
    if col2.button("Diagnose", type="primary", disabled=not failure.strip()):
        with st.spinner("retrieving code and reasoning about the root cause..."):
            result = call(api.diagnose, repo, failure, arm, commit, with_patch)
        if result:
            fail, u = result["failure"], result["usage"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Exception", fail["exception_type"] or "unknown")
            m2.metric("Failure kind (SIE)", fail["category"] or "n/a")
            m3.metric("SIE credits", u["sie_credits"])
            m4.metric("LLM tokens", f"{u['llm_input_tokens']} + {u['llm_output_tokens']}")
            st.caption(f"`{fail['test_id']}` — {fail['message']}")
            tab_h, tab_p, tab_e = st.tabs(["🧠 Root-cause hypotheses", "🩹 Proposed patch", "📄 Code evidence"])
            with tab_h:
                render_diagnosis(result["diagnosis"])
            with tab_p:
                patch = result.get("patch")
                if not patch:
                    st.info(result.get("patch_error") or "No patch (the agent asked for more information, or patching was off).")
                else:
                    (st.success if patch["ok"] else st.error)("Patch validated against the real file" if patch["ok"]
                                                              else "Patch rejected by validation")
                    st.caption(patch["explanation"])
                    for error in patch["errors"]:
                        st.error(error)
                    if patch["diff"]:
                        st.code(patch["diff"], language="diff")
            with tab_e:
                st.caption("The exact code the LLM was given, in order.")
                for item in result["evidence"]:
                    with st.expander(f"{item['path']}::{item['symbol']}  ·  lines {item['lines'][0]}-{item['lines'][1]}"):
                        st.code(item["code"], language="python")

elif page == "Repair runs":
    hero("Autonomous repair runs", "Reproduce → diagnose → patch → your approval → apply in a disposable worktree → "
         "verify with pytest. Your repository is never modified.", ["human approval", "pytest-verified", "audit log"])
    st.header("Autonomous repair runs")
    with st.expander("➕  Submit a bug", expanded=not st.session_state.get("run_id")):
        cases = call(api.cases) or []
        preset = st.selectbox("Start from a verified case (optional)", ["(none)"] + [c["id"] for c in cases])
        chosen = next((c for c in cases if c["id"] == preset), None)
        c1, c2 = st.columns(2)
        base = c1.text_input("Buggy commit", chosen["parent_commit"] if chosen else "HEAD")
        overlay = c2.text_input("Overlay commit (bring a fix commit's new tests)", chosen["fix_commit"] if chosen else "")
        tests = st.text_area("Failing test node ids (one per line)", "\n".join(chosen["failing_tests"]) if chosen else "")
        overlay_paths = st.text_input("Overlay paths (comma separated)", ",".join(chosen["test_files"]) if chosen else "")
        arm = st.radio("Retrieval arm", list(ARMS), format_func=ARMS.get, horizontal=True, key="run_arm")
        if st.button("Start repair run", type="primary", disabled=not (repo and tests.strip())):
            started = call(
                api.start_run, repo=repo, base=base.strip(), failing_tests=[t.strip() for t in tests.splitlines() if t.strip()],
                arm=arm, overlay_commit=overlay.strip() or None,
                overlay_paths=[p.strip() for p in overlay_paths.split(",") if p.strip()],
            )
            if started:
                st.session_state["run_id"] = started["run_id"]
                st.success(f"run {started['run_id']} queued")
    runs = call(api.runs) or []
    if runs:
        ids = [r["run_id"] for r in runs]
        default = ids.index(st.session_state["run_id"]) if st.session_state.get("run_id") in ids else 0
        run_id = st.selectbox("Run", ids, index=default,
                              format_func=lambda i: f"{STATUS_ICON.get(next(r.get('status') or 'unknown' for r in runs if r['run_id'] == i), '')}  {i}")
        run = call(api.run, run_id)
        if run:
            render_status(run["status"])
            if run.get("reason"):
                st.caption(run["reason"])
            pending = run.get("pending_approval")
            if pending:
                req = pending["request"]
                with st.container(border=True):
                    st.warning(f"Waiting for your approval: {req['title']}")
                    st.write(req["summary"])
                    st.code(req["diff"], language="diff")
                    with st.expander("Evidence shown to the reviewer"):
                        st.json(req["evidence"])
                    st.caption(f"diff sha256 {req['diff_sha256']} · the patch is applied only to a disposable worktree")
                    reviewer = st.text_input("Reviewer name", "dashboard-user")
                    comment = st.text_input("Comment")
                    a, b, _ = st.columns([1, 1, 3])
                    if a.button("Approve patch", type="primary"):
                        call(api.answer, req["id"], True, reviewer, comment)
                        st.rerun()
                    if b.button("Reject patch"):
                        call(api.answer, req["id"], False, reviewer, comment or "rejected in the dashboard")
                        st.rerun()
            m = st.columns(4)
            if run.get("reproduction"):
                m[0].metric("Reproduction", run["reproduction"]["status"])
            m[1].metric("Attempts", len(run.get("attempts", [])))
            if run.get("sie_credits") is not None:
                m[2].metric("SIE credits", run.get("sie_credits"))
            if run.get("llm_input_tokens") is not None:
                m[3].metric("LLM tokens", f"{run.get('llm_input_tokens')} + {run.get('llm_output_tokens')}")
            for attempt in run.get("attempts", []):
                with st.expander(f"Attempt {attempt['number']}: {attempt['outcome']}", expanded=True):
                    if attempt.get("diagnosis"):
                        render_diagnosis(attempt["diagnosis"])
                    cols = st.columns(3)
                    if attempt.get("baseline"):
                        cols[0].metric("Regression set before", f"{attempt['baseline']['counts']['passed']} pass",
                                       f"{attempt['baseline']['counts']['failed']} failing", delta_color="off")
                    if attempt.get("target_run"):
                        cols[1].metric("Failing test after patch", attempt["target_run"]["status"])
                    if attempt.get("regression_run"):
                        cols[2].metric("Regression set after", f"{attempt['regression_run']['counts']['passed']} pass",
                                       f"{len(attempt['regressions'])} regressions", delta_color="inverse")
                    if attempt.get("patch") and attempt["patch"].get("diff"):
                        st.code(attempt["patch"]["diff"], language="diff")
            if run.get("final_diff"):
                with st.container(border=True):
                    st.subheader("✅ Final verification report")
                    st.success("Verified: the failing test passes and no test that passed before fails now.")
                    st.code(run["final_diff"], language="diff")
                    st.caption(f"Original repository unchanged: {run.get('original_unchanged')} · isolation: {run.get('isolation')}")
            if run.get("status") in FINISHED:
                with st.expander("🔒 Audit log"):
                    audit = call(api.audit, run_id)
                    if audit:
                        st.write("Hash chain valid ✅" if audit["valid"] else f"Hash chain BROKEN: {audit['error']}")
                        st.dataframe(pd.DataFrame([{"seq": r["seq"], "actor": r["actor"], "event": r["event"]} for r in audit["records"]]),
                                     hide_index=True)
            with st.expander("Live progress"):
                st.text("\n".join(run.get("progress", [])) or "(none yet)")
            if run["status"] in ("queued", "running", "awaiting_approval") and not pending:
                time.sleep(2)
                st.rerun()
    else:
        st.info("No runs yet. Submit a bug above.")

elif page == "Approvals":
    hero("Pending approvals", "Every patch waits here until a person approves the exact diff.", ["SHA-256 bound", "reject = nothing applied"])
    st.header("Pending approvals")
    pending = call(api.approvals) or []
    if not pending:
        st.info("Nothing is waiting for approval.")
    for item in pending:
        req = item["request"]
        with st.container(border=True):
            st.subheader(req["title"])
            st.caption(f"run {req['run_id']} · approval {req['id']}")
            st.write(req["summary"])
            st.code(req["diff"], language="diff")
            a, b, _ = st.columns([1, 1, 3])
            if a.button("Approve", key=f"y{req['id']}", type="primary"):
                call(api.answer, req["id"], True, "dashboard-user", "approved on the approvals page")
                st.rerun()
            if b.button("Reject", key=f"n{req['id']}"):
                call(api.answer, req["id"], False, "dashboard-user", "rejected on the approvals page")
                st.rerun()

elif page == "Benchmark":
    hero("Benchmark: keyword vs SIE dense vs SIE dense + rerank",
         "Real networkx bug-fix commits, verified on this machine. Same failure text, prompts, context budget and LLM for every arm.",
         ["pass@1", "verified by pytest", "small sample: no significance claimed"])
    st.header("Benchmark: keyword vs SIE dense vs SIE dense + rerank")
    listing = call(api.benchmarks) or []
    if not listing:
        st.info("No benchmark results yet. Run: `python -m fixmate eval run networkx`")
        st.stop()
    full = [b for b in listing if "end_to_end" in b["stages"]] or listing
    chosen = st.selectbox("Result set", [b["id"] for b in listing], index=[b["id"] for b in listing].index(full[0]["id"]),
                          format_func=lambda i: f"{i}  ({', '.join(next(b for b in listing if b['id'] == i)['stages'])}, "
                                                f"{next(b for b in listing if b['id'] == i)['repeats']} repeat(s))")
    data = call(api.benchmark, chosen)
    if data:
        cfg = data["config"]
        st.caption(f"{len(data['cases'])} verified real cases · LLM {cfg['llm']['model']} ({cfg['llm']['inference']} inference) · "
                   f"SIE credits {data.get('sie_credits_total')}")
        ret = data["retrieval"]
        e2e = data.get("end_to_end") or {}
        if "rerank" in ret and "keyword" in ret:
            k = st.columns(4)
            k[0].metric("Recall@1 · SIE rerank", f"{ret['rerank']['hits@1']}/{ret['rerank']['cases']}",
                        f"{ret['rerank']['hits@1'] - ret['keyword']['hits@1']:+d} vs keyword")
            k[1].metric("MRR · SIE rerank", f"{ret['rerank']['mrr']:.3f}", f"{ret['rerank']['mrr'] - ret['keyword']['mrr']:+.3f} vs keyword")
            if "rerank" in e2e and "keyword" in e2e:
                k[2].metric("Verified fixes · SIE rerank", pct(e2e["rerank"]["verified_fix_rate"]),
                            f"{(e2e['rerank']['verified_fix_rate'] - e2e['keyword']['verified_fix_rate']) * 100:+.0f} pts vs keyword")
                k[3].metric("Correct diagnosis · SIE rerank", pct(e2e["rerank"]["diagnosis_accuracy"]),
                            f"{(e2e['rerank']['diagnosis_accuracy'] - e2e['keyword']['diagnosis_accuracy']) * 100:+.0f} pts vs keyword")
        order = [a for a in ("keyword", "dense", "rerank") if a in ret]
        retrieval = pd.DataFrame(ret).T.loc[order]
        tab_r, tab_e, tab_c, tab_runs = st.tabs(["🔎 Retrieval", "🔧 End to end", "🧪 Per case", "📋 Every run"])
        with tab_r:
            chart = retrieval[["recall@1", "recall@5", "recall@10", "mrr"]].astype(float).rename(index=ARM_SHORT)
            st.bar_chart(chart, stack=False, height=320)
            view = retrieval[["cases", "hits@1", "hits@5", "hits@10", "mrr", "gold_in_llm_context", "mean_latency_ms"]].copy()
            view["gold_in_llm_context"] = view["gold_in_llm_context"].map(pct)
            view["mean_latency_ms"] = view["mean_latency_ms"].map(lambda v: f"{float(v):.0f} ms")
            st.dataframe(view.rename(index=ARM_SHORT))
            hard = data.get("retrieval_when_traceback_misses_gold") or {}
            if hard and any(v["cases"] for v in hard.values()):
                st.caption("Cases where the traceback does not point at the buggy function")
                st.dataframe(pd.DataFrame(hard).T.loc[order][["cases", "hits@5", "mrr"]].rename(index=ARM_SHORT))
        with tab_e:
            if e2e:
                e2e_df = pd.DataFrame(e2e).T.loc[[a for a in order if a in e2e]]
                chart = e2e_df[["diagnosis_accuracy", "patch_valid_rate", "verified_fix_rate"]].astype(float).rename(index=ARM_SHORT)
                st.bar_chart(chart, stack=False, height=320)
                view = e2e_df[["runs", "diagnosis_accuracy", "asked_instead_of_patching", "patch_valid_rate", "verified_fix_rate",
                               "verified_fixes_per_repeat", "mean_llm_input_tokens", "mean_llm_output_tokens", "mean_seconds"]].copy()
                for col in ("diagnosis_accuracy", "asked_instead_of_patching", "patch_valid_rate", "verified_fix_rate"):
                    view[col] = view[col].map(pct)
                for col in ("mean_llm_input_tokens", "mean_llm_output_tokens", "mean_seconds"):
                    view[col] = view[col].map(lambda v: f"{float(v):.0f}")
                st.dataframe(view.rename(index=ARM_SHORT))
            else:
                st.info("This result set has retrieval only.")
        with tab_c:
            rows = pd.DataFrame(data["retrieval_rows"])
            if not rows.empty:
                st.caption("Rank of the real buggy function in each arm's top 10 (lower is better; empty = not found)")
                pivot = rows.pivot_table(index="case_id", columns="arm", values="rank", aggfunc="first")
                st.dataframe(pivot[[a for a in order if a in pivot.columns]].rename(columns=ARM_SHORT), height=600)
        with tab_runs:
            if data.get("end_to_end_rows"):
                runs_df = pd.DataFrame(data["end_to_end_rows"])[["case_id", "arm", "repeat", "status", "diagnosed",
                                                                 "diagnosis_correct", "verified_fix", "seconds"]]
                arm_filter = st.multiselect("Arms", order, default=order, format_func=ARM_SHORT.get)
                st.dataframe(runs_df[runs_df["arm"].isin(arm_filter)], hide_index=True, height=600)

elif page == "Cases":
    hero("Verified evaluation cases", "Real networkx bug fixes: each fails on the parent commit and passes on the fix commit on this machine.",
         ["mined from git history", "never fabricated"])
    st.header("Verified evaluation cases (real networkx bug fixes)")
    cases = call(api.cases) or []
    if cases:
        c = st.columns(3)
        c[0].metric("Verified cases", len(cases))
        c[1].metric("Traceback misses the buggy function", sum(not x["traceback_mentions_gold"] for x in cases))
        c[2].metric("Failing tests in total", sum(len(x["failing_tests"]) for x in cases))
        st.dataframe(pd.DataFrame([{"case": x["id"], "fix commit": x["subject"], "gold function": ", ".join(x["gold"]),
                                    "failing tests": len(x["failing_tests"]),
                                    "traceback points at gold": x["traceback_mentions_gold"]} for x in cases]),
                     hide_index=True, height=min(36 * (len(cases) + 1) + 3, 1600))

elif page == "Repositories":
    hero("Repositories", "Registered repositories, their indexes, and whether their tests may run on this machine.")
    st.header("Repositories")
    for r in repos:
        with st.container(border=True):
            st.markdown(f"**📁 {r['name']}** · HEAD `{(r['head'] or '')[:12]}` · indexed commits: {len(r['indexed_commits'])} · "
                        + ("trusted for test execution ✅" if r["trusted"] else "not trusted for test execution 🛑"))
            if st.button(f"Qualify {r['name']}", key=f"q{r['name']}"):
                q = call(api.qualify, r["name"])
                if q:
                    s = q["scan"]
                    cols = st.columns(3)
                    cols[0].metric("Python lines", f"{s['python_lines']:,}")
                    cols[1].metric("Python files", s["python_files"])
                    cols[2].metric("Track 2 (50k+ lines)", "qualifies ✅" if q["qualifies"] else "too small")
    st.subheader("Register a repository")
    name = st.text_input("Name")
    url = st.text_input("Git URL (https://...)")
    if st.button("Clone and register", disabled=not (name and url)):
        with st.spinner("cloning..."):
            result = call(api.register, name, url)
        if result:
            st.json(result)
