# TalentScout AI: Architecture & Approach

## 1. Approach
The goal was to build an end-to-end AI Talent Scouting agent that can automate the most time-consuming parts of the recruiting funnel: discovering candidate fit and assessing preliminary candidate interest. 

We approached this by breaking the problem into three distinct intelligent agents:
- **JD Parsing Agent**: Extracts structured data (skills, seniority, domain) from unstructured text.
- **Match Scoring Engine**: A deterministic + semantic multi-factor scoring algorithm.
- **Outreach Simulator Agent**: An LLM-powered multi-turn conversation simulator that gauges interest signals from candidates before human intervention.

We prioritized **explainability** — every candidate score comes with a clear human-readable "Match Reason", and the simulated outreach generates a transparent "Interest Score Breakdown".

## 2. Architecture
The application is built using Streamlit for a fast, responsive UI, while the backend leverages a modular agent architecture.

```text
JD Text Input
     │
     ▼
┌─────────────┐
│  JD Parser  │  ← Claude / OpenAI / Fallback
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

### Core Components:
1. **JD Parser**: Uses **Groq (Llama 3.1)** with JSON mode to ensure the extracted requirements adhere strictly to a predefined schema. It includes a robust rule-based fallback if the API is unavailable.
2. **Matcher**: A custom scoring algorithm:
   - *Skill Overlap (40%)*: Checks required vs. preferred skill intersections.
   - *Experience Fit (25%)*: Penalty curves for being under-qualified or severely over-qualified.
   - *Seniority Alignment (20%)*: Level-matching based on current title.
   - *Semantic Similarity (15%)*: Uses `sentence-transformers` to compute cosine similarity between the JD and candidate bios/titles.
3. **Outreach Simulator**: A dual-agent setup where one LLM prompt acts as the "Recruiter" generating personalized messages, and another prompt acts as the "Candidate Persona" (seeded with their profile constraints) to simulate a 3-turn negotiation. A final LLM pass analyzes the transcript to extract an `interest_score`.
4. **Ranker**: A weighted aggregator (`0.6 * Match + 0.4 * Interest`) that assigns intuitive UI tiers (e.g., 🔥 Top Pick, ⭐ Strong Fit) and handles final CSV exports.

## 3. Trade-offs & Decisions
- **Groq/Llama 3.1 vs. OpenAI/Claude**: We opted for Groq as the primary LLM provider to ensure the app remains completely free and extremely fast. Because the free tier of Groq has a strict 6,000 Tokens Per Minute (TPM) limit that easily triggers `429 Too Many Requests` errors during the outreach loop, we implemented a robust **auto-retry and backoff mechanism** that pauses and resumes seamlessly.
- **Simulated vs. Real Outreach**: For the hackathon scope, we used a simulated AI candidate persona. In a production environment, the recruiter prompt would be hooked into an email or LinkedIn API, and the response parsing would act asynchronously on real replies.
- **Deterministic vs. LLM Match Scoring**: We deliberately chose a deterministic formula for the Match Score (augmented by embeddings) rather than asking an LLM to "score the candidate out of 100". This ensures the scoring is cheap, fast, reproducible, and easy to explain to recruiters, avoiding LLM hallucination in candidate ranking.

## 4. Run Instructions
1. `pip install -r requirements.txt`
2. Add your Groq key to `.streamlit/secrets.toml`
3. `streamlit run app.py`
