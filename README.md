# 🎯 TalentScout AI — Catalyst Hackathon

🚀 **Live Demo:** [Play with TalentScout AI Here!](https://talentscoutai-afvn48jb9jjyr6mlojxmwn.streamlit.app/)

An **AI Talent Scouting & Engagement Agent** that parses a Job Description, discovers and scores candidates, simulates personalized outreach conversations, and outputs a ranked shortlist with explainable scores.

---

## What It Does

1. **Parse JD** — LLM extracts structured requirements (required skills, experience, seniority, domain) from raw job description text.
2. **Sourcing & Import** — Import profiles instantly from GitHub usernames, or upload PDF Resumes for automatic LLM-based parsing.
3. **Score Candidates** — Multi-factor scoring (skill overlap, experience, seniority) combined with Semantic Similarity (sentence-transformers). Visualized with interactive **Radar Charts**.
4. **Simulate Outreach** — AI-to-AI conversation: recruiter agent sends personalized message, candidate persona responds based on their profile, 3-turn dialogue assesses interest.
5. **Human-in-the-Loop (HITL)** — Step in as the recruiter to dynamically chat with candidate personas live.
6. **Fairness Audit** — Responsible AI module that scans the final shortlist for geographic or gender-proxy biases.
7. **Rank & Export** — Generates a final combined score and exports a beautiful PDF Shortlist Report.

---

## Architecture

```
JD Text Input
     │
     ▼
┌─────────────┐
│  JD Parser  │  ← Claude / OpenAI / Fallback rule-based
│ (jd_parser) │  → Extracts: skills, seniority, exp, domain
└──────┬──────┘
       │ parsed_jd
       ▼
┌─────────────┐
│   Matcher   │  ← sentence-transformers + skill overlap
│ (matcher)   │  → match_score (0-100) per candidate
└──────┬──────┘
       │ top N candidates
       ▼
┌─────────────┐
│  Outreach   │  ← Claude generates recruiter msg
│  Simulator  │  ← Claude plays candidate persona
│ (outreach)  │  → 3-turn conversation + interest_score
└──────┬──────┘
       │ candidates with scores
       ▼
┌─────────────┐
│   Ranker    │  combined = 0.6×match + 0.4×interest
│  (ranker)   │  → Ranked table, tiers, CSV export
└─────────────┘
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Groq Llama 3 (`llama-3.1-8b-instant`) (primary) / Claude / OpenAI |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| UI | Streamlit |
| Data | Mock candidates.json + Live GitHub API Import + PDF Resumes |
| Visualization & Export | Plotly (Radar Charts) & ReportLab (PDFs) |
| Deploy | Streamlit Community Cloud |

---

## How to Run Locally

### 1. Clone and set up

```bash
git clone https://github.com/YOUR_USERNAME/talent-scout-agent
cd talent-scout-agent
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Add API keys

```bash
mkdir -p .streamlit
# Create .streamlit/secrets.toml and add your API keys
# E.g., GROQ_API_KEY = "gsk_..."
```

### 3. Run

```bash
streamlit run app.py
```

---

## Deployment (Streamlit Cloud)

1. Push repo to GitHub (public)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo → set main file as `app.py`
4. Go to **Settings > Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
5. Click **Deploy** — live URL in ~2 minutes

---

## Scoring Methodology

### Match Score (0–100)

```
match_score = 0.40 × skill_score
            + 0.25 × experience_score
            + 0.20 × seniority_score
            + 0.15 × semantic_score
```

- **Skill Score**: Required skills weighted 70%, preferred 30%
- **Experience Score**: Full credit if within range; partial for ±1-2 years
- **Seniority Score**: Level-based alignment (Junior=1 to Principal=5)
- **Semantic Score**: Cosine similarity via sentence-transformers on bio + skills vs JD text

### Interest Score (0–100)

Derived from a 3-turn simulated outreach conversation analyzed by Claude. Signals include: enthusiasm, logistics flexibility, salary alignment, active search level.

### Combined Score (0–100)

```
combined_score = 0.60 × match_score + 0.40 × interest_score
```

### Tier Labels

| Tier | Score Range |
|---|---|
| 🔥 Top Pick | 80–100 |
| ⭐ Strong Fit | 65–79 |
| ✅ Good Match | 50–64 |
| 🔎 Consider | 35–49 |
| ⚪ Low Match | 0–34 |

---

## Sample Input

```
Senior Machine Learning Engineer

Required: Python, PyTorch, MLOps, Docker, Kubernetes, AWS
4+ years experience, FinTech domain, Bangalore Hybrid
```

## Sample Output

| Rank | Name | Match | Interest | Combined | Tier |
|---|---|---|---|---|---|
| 1 | Arjun Mehta | 91.2 | 84.5 | 88.5 | 🔥 Top Pick |
| 2 | Ananya Krishnan | 88.7 | 79.1 | 85.0 | 🔥 Top Pick |
| 3 | Meera Patel | 74.3 | 82.0 | 77.4 | ⭐ Strong Fit |

---

## APIs & Tools Used

- **Groq (Llama 3)** (`llama-3.1-8b-instant`) — JD parsing, outreach generation, candidate persona, interest scoring (Primary, Fast, Free)
- **Anthropic Claude / OpenAI** — Optional fallbacks
- **sentence-transformers** (`all-MiniLM-L6-v2`) — Semantic similarity scoring
- **scikit-learn** — Cosine similarity computation
- **Streamlit** — UI framework
- **pandas** — Data manipulation and CSV export
- **plotly** — Score visualizations

---

## Project Structure

```
talent-scout-agent/
├── app.py                  # Streamlit UI (3 pages)
├── agents/
│   ├── jd_parser.py        # JD → structured JSON
│   ├── matcher.py          # Multi-factor match scoring
│   ├── outreach.py         # Simulated outreach conversations
│   └── ranker.py           # Final ranking + export
├── data/
│   └── candidates.json     # 25 mock candidate profiles
├── .streamlit/
│   └── secrets.toml        # API keys (not committed)
├── requirements.txt
└── README.md
```
