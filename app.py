"""
AI Talent Scouting & Engagement Agent
Catalyst Hackathon — Main Streamlit App

Pages:
  1. Home     — Paste/upload JD → parse → score candidates
  2. Shortlist — Ranked table with expandable conversation transcripts
  3. Export   — Download CSV
"""

import streamlit as st
import pandas as pd
import json
import time
import warnings

# Suppress annoying deprecation warnings from external libraries (HuggingFace, Streamlit)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*use_container_width.*")

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="TalentScout AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Imports from agents ───────────────────────────────────────────────────────
from agents.jd_parser import parse_jd
from agents.matcher import score_candidates
from agents.outreach import run_outreach_simulation
from agents.ranker import rank_candidates, build_shortlist_dataframe, build_export_dataframe, get_score_distribution, generate_pdf_report, create_radar_chart
from agents.resume_parser import parse_resume
from agents.github_importer import import_from_github
from agents.hitl_chat import chat_as_candidate, chat_as_recruiter
from agents.bias_audit import run_bias_audit
import fitz  # PyMuPDF
import groq

try:
    groq_client = groq.Groq(api_key=st.secrets.get("GROQ_API_KEY", ""))
except:
    groq_client = None

def render_github_import(groq_client, candidates_list):
    st.markdown("---")
    st.subheader("Import candidate from GitHub")
    st.caption("Paste a GitHub username — the AI will generate a candidate profile from their public repos.")

    col1, col2 = st.columns([3, 1])
    with col1:
        github_username = st.text_input(
            "GitHub username",
            placeholder="e.g. torvalds",
            label_visibility="collapsed",
        )
    with col2:
        import_clicked = st.button("Import", use_container_width=True)

    if import_clicked and github_username.strip():
        with st.spinner(f"Fetching @{github_username} from GitHub..."):
            try:
                profile = import_from_github(github_username.strip(), groq_client)
                candidates_list.append(profile)
                st.success(
                    f"Profile generated for **{profile.get('name', github_username)}** "
                    f"({profile.get('title', 'role unknown')}) — added to candidate pool."
                )
                with st.expander("View generated profile"):
                    st.json(profile)
            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"GitHub import failed: {e}")

def render_radar_chart(ranked_candidates):
    if not ranked_candidates or len(ranked_candidates) < 2:
        return

    st.markdown("---")
    st.subheader("Score comparison — top 3 candidates")
    st.caption("Radar chart shows how each candidate performs across the 4 scoring dimensions.")

    fig = create_radar_chart(ranked_candidates[:3])
    st.plotly_chart(fig, use_container_width=True)

def render_hitl_chat(ranked_candidates, parsed_jd, groq_client):
    st.markdown("---")
    st.subheader("Chat with a candidate")
    st.caption("You are the recruiter. Type your messages below — the AI will respond as the candidate.")

    if not ranked_candidates:
        st.info("Run the scoring pipeline first to see candidates here.")
        return

    candidate_names = [c.get("name", f"Candidate {i+1}") for i, c in enumerate(ranked_candidates)]
    selected_name = st.selectbox("Select candidate to chat with", candidate_names)
    selected_candidate = next(
        (c for c in ranked_candidates if c.get("name") == selected_name),
        ranked_candidates[0],
    )

    mode = st.radio(
        "Your role",
        ["I am the recruiter (AI plays candidate)", "I am the candidate (AI plays recruiter)"],
        horizontal=True,
    )

    chat_key = f"chat_history_{selected_name}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    for msg in st.session_state[chat_key]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if st.button("Clear conversation", key=f"clear_{selected_name}"):
        st.session_state[chat_key] = []
        st.rerun()

    if prompt := st.chat_input("Type your message..."):
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state[chat_key].append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                if "recruiter" in mode:
                    reply = chat_as_candidate(
                        user_message=prompt,
                        conversation_history=st.session_state[chat_key][:-1],
                        candidate=selected_candidate,
                        parsed_jd=parsed_jd,
                        groq_client=groq_client,
                    )
                else:
                    reply = chat_as_recruiter(
                        user_message=prompt,
                        conversation_history=st.session_state[chat_key][:-1],
                        parsed_jd=parsed_jd,
                        groq_client=groq_client,
                    )
            st.write(reply)

        st.session_state[chat_key].append({"role": "assistant", "content": reply})

def render_bias_audit(ranked_candidates):
    st.header("Fairness audit")
    st.caption(
        "This module checks for potential scoring disparities across "
        "gender-proxy (inferred from first name) and location tier. "
        "Results are heuristic — use them to prompt review, not as definitive verdicts."
    )

    if not ranked_candidates:
        st.info("Run the scoring pipeline first to generate a shortlist.")
        return

    audit = run_bias_audit(ranked_candidates)

    if audit["flags"]:
        st.warning(f"⚠️  {audit['summary']}")
    else:
        st.success(f"✅  {audit['summary']}")

    if audit["flags"]:
        st.markdown("**Flagged issues**")
        for flag in audit["flags"]:
            st.markdown(f"- {flag}")

    st.markdown("---")

    st.subheader("Score distribution by gender proxy")
    st.caption("Based on first-name heuristics only. 'Unknown' = name not in reference list.")

    gender_data = audit["gender_audit"]
    if gender_data:
        cols = st.columns(len(gender_data))
        for col, (group, stats) in zip(cols, gender_data.items()):
            with col:
                label = {"M": "Male-proxy names", "F": "Female-proxy names", "Unknown": "Unknown"}.get(group, group)
                st.metric(label=label, value=f"{stats['avg_score']:.1f} avg", delta=f"{stats['count']} candidates")

    st.markdown("---")
    st.subheader("Score distribution by location tier")
    st.caption("Tier 1 = major tech hubs (Bangalore, Mumbai, London, etc.).")

    location_data = audit["location_audit"]
    if location_data:
        cols = st.columns(len(location_data))
        for col, (group, stats) in zip(cols, location_data.items()):
            with col:
                st.metric(label=group, value=f"{stats['avg_score']:.1f} avg", delta=f"{stats['count']} candidates")

    st.markdown("---")
    st.subheader("Per-candidate breakdown")

    import pandas as pd
    from agents.bias_audit import infer_gender_proxy, infer_location_tier

    rows = []
    for i, c in enumerate(ranked_candidates):
        rows.append({
            "Rank": i + 1,
            "Name": c.get("name", ""),
            "Location": c.get("location", ""),
            "Gender proxy": infer_gender_proxy(c.get("name", "")),
            "Location tier": infer_location_tier(c.get("location", "")),
            "Match score": round(c.get("match_score", 0), 1),
            "Interest score": round(c.get("interest_score", 0), 1),
            "Combined score": round(c.get("combined_score", c.get("match_score", 0)), 1),
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

    /* Base Font */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif !important;
    }


    /* Premium Dark Theme Adjustments & Animations */
    .stApp { 
        background-color: #0b0d14; 
        background-image: 
            radial-gradient(circle at 15% 50%, rgba(79, 172, 254, 0.05), transparent 25%),
            radial-gradient(circle at 85% 30%, rgba(0, 242, 254, 0.05), transparent 25%);
    }

    /* Fade in animation for the main content */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .main { 
        padding: 2rem 3rem; 
        animation: fadeIn 0.8s ease-out;
    }

    /* Glassmorphism sidebar */
    [data-testid="stSidebar"] {
        background: rgba(18, 20, 30, 0.7) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }

    /* Elegant metric cards */
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 30, 46, 0.6) 0%, rgba(23, 24, 35, 0.8) 100%);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 8px 32px rgba(0,0,0,0.2);
        backdrop-filter: blur(8px);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    [data-testid="stMetric"]:hover { 
        transform: translateY(-4px) scale(1.02); 
        border: 1px solid rgba(79, 172, 254, 0.3);
        box-shadow: 0 12px 40px rgba(79, 172, 254, 0.15);
    }

    [data-testid="stMetricValue"] {
        font-weight: 700 !important;
        background: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* Skill badges */
    .skill-badge-req {
        background: linear-gradient(135deg, #1e3a5f 0%, #2a5288 100%);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 3px;
        display: inline-block;
        border: 1px solid rgba(79, 172, 254, 0.2);
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    .skill-badge-pref {
        background: linear-gradient(135deg, #2a2a1e 0%, #3d3d2c 100%);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 3px;
        display: inline-block;
        border: 1px solid rgba(255, 215, 0, 0.1);
    }

    /* Chat bubbles */
    .conversation-bubble-recruiter {
        background: linear-gradient(135deg, rgba(30, 58, 95, 0.8) 0%, rgba(22, 42, 69, 0.9) 100%);
        backdrop-filter: blur(4px);
        border-radius: 20px 20px 20px 4px;
        padding: 16px 20px;
        margin: 12px 0;
        max-width: 85%;
        font-size: 1rem;
        border: 1px solid rgba(79, 172, 254, 0.15);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        color: #ffffff;
        line-height: 1.5;
    }
    .conversation-bubble-candidate {
        background: linear-gradient(135deg, rgba(26, 46, 26, 0.8) 0%, rgba(18, 33, 18, 0.9) 100%);
        backdrop-filter: blur(4px);
        border-radius: 20px 20px 4px 20px;
        padding: 16px 20px;
        margin: 12px 0 12px auto;
        max-width: 85%;
        font-size: 1rem;
        border: 1px solid rgba(0, 255, 128, 0.1);
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        color: #ffffff;
        line-height: 1.5;
    }

    /* Progress bars with glow */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #4facfe 0%, #00f2fe 100%);
        box-shadow: 0 0 10px rgba(79, 172, 254, 0.5);
    }
    .stProgress > div > div { 
        border-radius: 10px; 
        background-color: #1e1e2e; 
        box-shadow: inset 0 2px 4px rgba(0,0,0,0.5);
    }

    /* Expanders */
    div[data-testid="stExpander"] { 
        border: 1px solid rgba(255,255,255,0.05); 
        border-radius: 16px; 
        background: rgba(23, 24, 35, 0.6);
        backdrop-filter: blur(10px);
        transition: all 0.3s ease;
        overflow: hidden;
    }
    div[data-testid="stExpander"]:hover { 
        border: 1px solid rgba(79, 172, 254, 0.2); 
        background: rgba(30, 30, 46, 0.8);
    }
    
    /* Buttons */
    .stButton > button { 
        border-radius: 12px; 
        font-weight: 600; 
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
    }
    .stButton > button[data-baseweb="button"]:not([kind="primary"]) {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stButton > button[data-baseweb="button"]:not([kind="primary"]):hover {
        background: rgba(255, 255, 255, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.2);
        transform: translateY(-2px);
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        border: none;
        box-shadow: 0 4px 15px rgba(79, 172, 254, 0.3);
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 6px 20px rgba(79, 172, 254, 0.5);
        transform: translateY(-2px);
    }

    /* Text Areas and Inputs */
    .stTextArea textarea, .stTextInput input {
        background: rgba(18, 20, 30, 0.6) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        color: #fff !important;
        transition: border 0.3s ease, box-shadow 0.3s ease;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border: 1px solid #4facfe !important;
        box-shadow: 0 0 0 2px rgba(79, 172, 254, 0.2) !important;
    }

    /* Headers - Fixed to preserve emoji colors */
    h1, h2, h3 {
        color: var(--text-color);
        letter-spacing: -0.5px;
    }
</style>


""", unsafe_allow_html=True)

# ── Sample JD for demo ────────────────────────────────────────────────────────
SAMPLE_JD = """Senior Machine Learning Engineer

We are looking for a Senior ML Engineer to join our AI Platform team at a fast-growing FinTech startup (Series B, 200 employees).

Responsibilities:
- Design and build production ML pipelines for fraud detection and credit scoring models
- Lead a team of 2-3 junior engineers
- Work closely with data scientists to productionize models at scale
- Maintain MLOps infrastructure (model registry, monitoring, retraining pipelines)
- Collaborate with backend engineers to integrate models into FastAPI services

Required Skills:
- Python (5+ years)
- TensorFlow or PyTorch
- MLOps tools (MLflow, Kubeflow, or similar)
- Docker and Kubernetes
- AWS or GCP
- 4+ years of industry ML experience

Preferred Skills:
- Spark or distributed computing experience
- Experience in FinTech or payments domain
- FastAPI or similar serving frameworks

We offer: Competitive salary, remote-friendly, strong engineering culture.
Location: Bangalore (Hybrid — 2 days/week in office)
"""

# ── Session State Init ────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "page": "home",
        "jd_text": "",
        "parsed_jd": None,
        "scored_candidates": None,
        "ranked_candidates": None,
        "outreach_done": False,
        "api_provider": "groq",
        "top_n": 10,
        "run_semantic": True,
        "extra_candidates": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://api.dicebear.com/7.x/bottts/svg?seed=talentscout&backgroundColor=1e1e2e", width=72)
    st.title("🎯 TalentScout AI")
    st.caption("AI-Powered Talent Scouting Agent")
    st.divider()

    # Navigation
    pages = {"💼 Job Description": "home", "📊 Shortlist": "shortlist", "📥 Export": "export", "⚖️ Fairness Audit": "audit"}
    for label, page_id in pages.items():
        is_active = st.session_state.page == page_id
        if st.button(label, use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state.page = page_id
            st.rerun()

    st.divider()
    st.subheader("⚙️ Settings")
    
    st.session_state.api_provider = st.selectbox(
        "LLM Provider",
        ["groq", "claude", "openai", "fallback"],
        help="Groq requires GROQ_API_KEY (Free & Fast!). Claude/OpenAI require their respective keys."
    )
    st.session_state.top_n = st.slider("Top N Candidates", 5, 25, 10)
    st.session_state.run_semantic = st.toggle("Semantic Embeddings", value=True,
        help="Uses sentence-transformers for deeper matching. Slower but more accurate.")

    st.divider()
    if st.session_state.parsed_jd:
        st.success("✅ JD Parsed")
    if st.session_state.scored_candidates:
        st.success(f"✅ {len(st.session_state.scored_candidates)} candidates scored")
    if st.session_state.outreach_done:
        st.success("✅ Outreach simulated")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — HOME (JD Input)
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "home":
    st.title("🎯 AI Talent Scouting Agent")
    st.markdown("Paste a job description below and let the agent find, score, and engage your top candidates.")
    st.divider()

    col1, col2 = st.columns([3, 2], gap="large")

    with col1:
        st.subheader("📋 Job Description")

        # Upload or paste
        uploaded = st.file_uploader("Upload JD (.txt)", type=["txt"], label_visibility="collapsed")
        if uploaded:
            st.session_state.jd_text = uploaded.read().decode("utf-8")

        jd_input = st.text_area(
            "Or paste JD here",
            value=st.session_state.jd_text or SAMPLE_JD,
            height=320,
            placeholder="Paste the full job description here...",
            label_visibility="collapsed",
        )
        st.session_state.jd_text = jd_input

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            if st.button("🔍 Find Candidates", type="primary", use_container_width=True):
                if len(jd_input.strip()) < 50:
                    st.error("Please paste a more complete job description.")
                else:
                    # Step 1: Parse JD
                    with st.spinner("🧠 Parsing job description..."):
                        parsed = parse_jd(jd_input, st.session_state.api_provider)
                        st.session_state.parsed_jd = parsed

                    # Step 2: Score candidates
                    with st.spinner("⚡ Scoring candidates..."):
                        scored = score_candidates(parsed, use_semantic=st.session_state.run_semantic, extra_candidates=st.session_state.extra_candidates)
                        st.session_state.scored_candidates = scored
                        st.session_state.outreach_done = False
                        st.session_state.ranked_candidates = None

                    st.success(f"✅ Found {len(scored)} candidates! Scroll down or go to Shortlist.")
                    time.sleep(0.5)

        with btn_col2:
            if st.button("💬 Run Outreach Simulation", use_container_width=True,
                         disabled=st.session_state.scored_candidates is None):
                top_candidates = st.session_state.scored_candidates[:st.session_state.top_n]
                progress = st.progress(0, text="Simulating outreach conversations...")
                results = []
                for i, candidate in enumerate(top_candidates):
                    progress.progress((i + 1) / len(top_candidates),
                                      text=f"Simulating outreach for {candidate['name']}...")
                    result = run_outreach_simulation(candidate, st.session_state.parsed_jd)
                    results.append(result)
                progress.empty()

                ranked = rank_candidates(results)
                st.session_state.ranked_candidates = ranked
                st.session_state.outreach_done = True
                st.success("✅ Outreach simulation complete! Go to Shortlist →")
                time.sleep(0.5)
                st.session_state.page = "shortlist"
                st.rerun()

    with col2:
        if st.session_state.parsed_jd:
            jd = st.session_state.parsed_jd
            st.subheader("📌 Parsed JD Summary")
            st.markdown(f"**Role:** {jd.get('role_title', '—')}")
            st.markdown(f"**Seniority:** {jd.get('seniority', '—')}")
            st.markdown(f"**Experience:** {jd.get('min_experience_years', '?')}+ years")
            st.markdown(f"**Domain:** {jd.get('domain', '—')}")
            st.markdown(f"**Remote Policy:** {jd.get('remote_policy', '—')}")

            st.markdown("**Required Skills:**")
            skills_html = " ".join(
                f"<span class='skill-badge-req'>{s}</span>"
                for s in jd.get("required_skills", [])
            )
            st.markdown(skills_html, unsafe_allow_html=True)

            if jd.get("preferred_skills"):
                st.markdown("**Preferred Skills:**")
                pref_html = " ".join(
                    f"<span class='skill-badge-pref'>{s}</span>"
                    for s in jd.get("preferred_skills", [])
                )
                st.markdown(pref_html, unsafe_allow_html=True)

            if jd.get("key_responsibilities"):
                st.markdown("**Key Responsibilities:**")
                for r in jd["key_responsibilities"]:
                    st.markdown(f"• {r}")
        else:
            st.info("👈 Paste a JD and click 'Find Candidates' to see the parsed summary here.")
            st.markdown("**What happens:**")
            st.markdown("1. 🧠 LLM parses the JD into structured requirements")
            st.markdown("2. ⚡ Candidates are scored on skill, experience & seniority")
            st.markdown("3. 💬 Outreach conversations are simulated with each candidate")
            st.markdown("4. 📊 Final ranked shortlist is generated")
            
        st.divider()
        st.subheader("📄 Upload Resumes (Optional)")
        st.markdown("Upload candidate PDFs to parse and include them in the scoring.")
        uploaded_resumes = st.file_uploader("Upload PDF Resumes", type=["pdf"], accept_multiple_files=True)
        if uploaded_resumes:
            if st.button("Parse Uploaded Resumes"):
                with st.spinner("Parsing resumes..."):
                    new_candidates = []
                    for file in uploaded_resumes:
                        try:
                            # Extract text using PyMuPDF
                            doc = fitz.open(stream=file.read(), filetype="pdf")
                            text = ""
                            for page in doc:
                                text += page.get_text()
                            
                            if text.strip():
                                parsed_candidate = parse_resume(text, st.session_state.api_provider)
                                new_candidates.append(parsed_candidate)
                        except Exception as e:
                            st.error(f"Error parsing {file.name}: {e}")
                    
                    if new_candidates:
                        st.session_state.extra_candidates.extend(new_candidates)
                        st.success(f"✅ Successfully parsed {len(new_candidates)} resume(s)! They will be included in the next search.")
        
        render_github_import(groq_client, st.session_state.extra_candidates)

    # Quick preview table (after scoring, before outreach)
    if st.session_state.scored_candidates and not st.session_state.outreach_done:
        st.divider()
        st.subheader(f"⚡ Top {st.session_state.top_n} Match Scores (Run Outreach to get final ranking)")
        preview_data = [
            {
                "Name": c["name"],
                "Title": c["title"],
                "Exp": c["years_experience"],
                "Match Score": c["match_score"],
                "Top Skills": ", ".join(c["skills"][:4]),
                "Match Reason": c["match_reason"],
            }
            for c in st.session_state.scored_candidates[:st.session_state.top_n]
        ]
        st.dataframe(pd.DataFrame(preview_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SHORTLIST
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "shortlist":
    if not st.session_state.ranked_candidates:
        st.warning("⚠️ No ranked candidates yet. Go to the JD page, run a search, then run outreach simulation.")
        if st.button("← Back to JD"):
            st.session_state.page = "home"
            st.rerun()
    else:
        ranked = st.session_state.ranked_candidates
        jd = st.session_state.parsed_jd
        stats = get_score_distribution(ranked)

        st.title("📊 Ranked Candidate Shortlist")
        st.markdown(f"Role: **{jd.get('role_title', '—')}** · {jd.get('seniority', '')} · {jd.get('domain', '')}")
        st.divider()

        # Metrics row
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Assessed", stats.get("total_candidates", 0))
        m2.metric("🔥 Top Picks", stats.get("top_picks", 0))
        m3.metric("⭐ Strong Fits", stats.get("strong_fits", 0))
        m4.metric("Avg Match Score", f"{stats.get('avg_match', 0)}")
        m5.metric("Avg Combined Score", f"{stats.get('avg_combined', 0)}")
        st.divider()
        
        render_radar_chart(ranked)
        st.divider()

        # Filters
        f1, f2 = st.columns(2)
        with f1:
            filter_tier = st.multiselect(
                "Filter by Tier",
                ["🔥 Top Pick", "⭐ Strong Fit", "✅ Good Match", "🔎 Consider", "⚪ Low Match"],
                default=["🔥 Top Pick", "⭐ Strong Fit", "✅ Good Match"],
            )
        with f2:
            min_combined = st.slider("Min Combined Score", 0, 100, 0)

        filtered = [c for c in ranked if c["tier"] in filter_tier and c["combined_score"] >= min_combined]
        st.caption(f"Showing {len(filtered)} of {len(ranked)} candidates")
        st.divider()

        # Candidate cards
        for candidate in filtered:
            interest_meta = candidate.get("interest_meta", {}) or {}
            uncertain = candidate.get("uncertain_interest", False)

            with st.expander(
                f"#{candidate['rank']}  {candidate['tier']}  **{candidate['name']}** — {candidate['title']}  |  "
                f"Combined: **{candidate['combined_score']}**  Match: {candidate['match_score']}  Interest: {candidate['interest_score']}{'  ⚠️' if uncertain else ''}",
                expanded=candidate["rank"] <= 2,
            ):
                left, right = st.columns([3, 2], gap="large")

                with left:
                    # Profile section
                    st.markdown(f"**📍 Location:** {candidate['location']}  &nbsp;&nbsp; **⏱ Availability:** {candidate['availability']}")
                    st.markdown(f"**💰 Salary Expectation:** {candidate['salary_expectation']}  &nbsp;&nbsp; **🎓** {candidate.get('education', '—')}")
                    st.markdown(f"**Bio:** *{candidate['bio']}*")

                    skills_html = " ".join(
                        f"<span class='skill-badge-req'>{s}</span>"
                        for s in candidate["skills"]
                    )
                    st.markdown(skills_html, unsafe_allow_html=True)

                    st.markdown(f"\n**Match Reason:** {candidate['match_reason']}")
                    if interest_meta.get("summary"):
                        st.markdown(f"**Interest Summary:** {interest_meta['summary']}")
                    if uncertain:
                        st.warning("⚠️ Interest score has low confidence — review conversation carefully.")
                    if interest_meta.get("signals"):
                        st.markdown("**Interest Signals:** " + " · ".join(interest_meta["signals"]))

                with right:
                    # Score bars
                    st.markdown("**Score Breakdown**")
                    st.markdown(f"Match Score: **{candidate['match_score']}**")
                    st.progress(int(candidate['match_score']) / 100)

                    st.markdown(f"Interest Score: **{candidate['interest_score']}**")
                    st.progress(int(candidate['interest_score']) / 100)

                    st.markdown(f"Combined Score: **{candidate['combined_score']}**")
                    st.progress(int(candidate['combined_score']) / 100)

                    st.divider()
                    sub_scores = {
                        "Skill Match": candidate.get("skill_score", 0),
                        "Exp Fit": candidate.get("exp_score", 0),
                        "Seniority": candidate.get("seniority_score", 0),
                        "Semantic": candidate.get("semantic_score", 0),
                    }
                    for label, val in sub_scores.items():
                        st.markdown(f"<small>{label}: {val}</small>", unsafe_allow_html=True)

                # Conversation transcript
                if candidate.get("conversation"):
                    st.markdown("---")
                    st.markdown("**💬 Simulated Outreach Conversation**")
                    for msg in candidate["conversation"]:
                        speaker = msg.get("speaker", "")
                        content = msg["content"]
                        if msg["role"] == "user":
                            st.markdown(
                                f"<div class='conversation-bubble-recruiter'>"
                                f"<strong>🤖 Recruiter:</strong><br>{content}</div>",
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f"<div class='conversation-bubble-candidate'>"
                                f"<strong>👤 {speaker}:</strong><br>{content}</div>",
                                unsafe_allow_html=True,
                            )

        render_hitl_chat(ranked, jd, groq_client)

        st.divider()
        if st.button("📥 Go to Export →", type="primary"):
            st.session_state.page = "export"
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — EXPORT
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "export":
    if not st.session_state.ranked_candidates:
        st.warning("No ranked candidates to export yet.")
        if st.button("← Back to JD"):
            st.session_state.page = "home"
            st.rerun()
    else:
        ranked = st.session_state.ranked_candidates
        jd = st.session_state.parsed_jd

        st.title("📥 Export Shortlist")
        st.markdown(f"Role: **{jd.get('role_title', '—')}**")
        st.divider()

        # Summary table preview
        df_display = build_shortlist_dataframe(ranked)
        st.subheader("Shortlist Summary")
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        st.divider()

        # CSV download
        df_export = build_export_dataframe(ranked)
        csv_bytes = df_export.to_csv(index=False).encode("utf-8")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.download_button(
                label="⬇️ Download Full CSV",
                data=csv_bytes,
                file_name=f"shortlist_{jd.get('role_title', 'candidates').replace(' ', '_').lower()}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )

        with col2:
            # Top picks only
            top_picks = [c for c in ranked if c["tier"] in ["🔥 Top Pick", "⭐ Strong Fit"]]
            if top_picks:
                df_top = build_export_dataframe(top_picks)
                csv_top = df_top.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Top Picks Only CSV",
                    data=csv_top,
                    file_name=f"top_picks_{jd.get('role_title', 'candidates').replace(' ', '_').lower()}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                
            # PDF Report Export
            st.markdown("<br>", unsafe_allow_html=True)
            pdf_bytes = generate_pdf_report(ranked, jd.get('role_title', 'Role'))
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"shortlist_report_{jd.get('role_title', 'role').replace(' ', '_').lower()}.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="secondary"
            )

        with col3:
            # JSON export
            export_json = json.dumps(
                [{k: v for k, v in c.items() if k != "conversation"} for c in ranked],
                indent=2, default=str
            ).encode("utf-8")
            st.download_button(
                label="⬇️ Download JSON",
                data=export_json,
                file_name=f"shortlist_{jd.get('role_title', 'candidates').replace(' ', '_').lower()}.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()

        # Conversation transcripts export
        st.subheader("📝 Conversation Transcripts")
        st.caption("Full AI-to-AI outreach conversations per candidate")

        for c in ranked[:st.session_state.top_n]:
            if c.get("conversation"):
                with st.expander(f"#{c['rank']} {c['name']} — Combined: {c['combined_score']}"):
                    for msg in c["conversation"]:
                        role_label = "🤖 Recruiter" if msg["role"] == "user" else f"👤 {msg.get('speaker', c['name'])}"
                        st.markdown(f"**{role_label}:** {msg['content']}")
                        st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — AUDIT
# ══════════════════════════════════════════════════════════════════════════════
elif st.session_state.page == "audit":
    render_bias_audit(st.session_state.ranked_candidates)