"""
Simulated Outreach Agent
Auto-falls back to OpenAI when Anthropic credits are unavailable.
"""

import re
import json
import streamlit as st
from typing import Dict, List, Tuple


def _call_llm(system: str, messages: List[Dict], max_tokens: int = 600, json_mode: bool = False) -> str:
    """Call Groq first, fall back to Claude, then OpenAI."""

    # Try Groq
    if st.secrets.get("GROQ_API_KEY"):
        import groq
        import time
        client = groq.Groq(api_key=st.secrets.get("GROQ_API_KEY"))
        oai_messages = [{"role": "system", "content": system}] + messages
        
        kwargs = {
            "model": "llama-3.1-8b-instant",
            "max_tokens": max_tokens,
            "messages": oai_messages,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
            
        for attempt in range(3):
            try:
                response = client.chat.completions.create(**kwargs)
                return response.choices[0].message.content.strip()
            except Exception as e:
                if "429" in str(e) and attempt < 2:
                    import re
                    m = re.search(r"try again in ([0-9.]+)s", str(e))
                    wait_time = float(m.group(1)) + 0.5 if m else 6.0
                    time.sleep(wait_time)
                    continue
                else:
                    st.warning(f"Groq API call failed: {e}")
                    break

    # Try Anthropic
    if st.secrets.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=st.secrets.get("ANTHROPIC_API_KEY"))
            response = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=max_tokens,
                system=system,
                messages=messages,
            )
            return response.content[0].text.strip()
        except Exception as e:
            # Silently fall through on credit/billing errors
            if not any(w in str(e).lower() for w in ["credit", "billing", "402", "400"]):
                raise

    # Try OpenAI
    if st.secrets.get("OPENAI_API_KEY"):
        try:
            import openai
            client = openai.OpenAI(api_key=st.secrets.get("OPENAI_API_KEY"))
            oai_messages = [{"role": "system", "content": system}] + messages
            
            kwargs = {
                "model": "gpt-4o-mini",
                "max_tokens": max_tokens,
                "messages": oai_messages,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
                
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content.strip()
        except Exception as e:
            raise RuntimeError(f"OpenAI call failed: {e}")

    raise RuntimeError("No API key available — add GROQ_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY to .streamlit/secrets.toml")


def generate_outreach_message(candidate: Dict, jd: Dict) -> str:
    system = (
        "You are an expert tech recruiter. Write a concise, personalized outreach message "
        "to a candidate. Keep it under 120 words. Be warm, specific, not salesy. "
        "Reference actual skills from their profile."
    )
    prompt = f"""Write a recruiter outreach message for this candidate and role.

Candidate: {candidate['name']}, {candidate['title']}, {candidate['years_experience']} yrs exp
Candidate Skills: {', '.join(candidate['skills'][:6])}
Candidate Bio: {candidate['bio']}

Role: {jd.get('role_title', 'Software Engineer')} ({jd.get('seniority', 'Senior')})
Required Skills: {', '.join(jd.get('required_skills', [])[:5])}
Domain: {jd.get('domain', 'Tech')}

Write only the message, no subject line."""

    try:
        return _call_llm(system, [{"role": "user", "content": prompt}])
    except Exception:
        return _fallback_outreach(candidate, jd)


def _fallback_outreach(candidate: Dict, jd: Dict) -> str:
    shared = set(s.lower() for s in candidate["skills"]) & set(
        s.lower() for s in jd.get("required_skills", [])
    )
    skill_str = ", ".join(list(shared)[:3]) if shared else candidate["skills"][0]
    return (
        f"Hi {candidate['name'].split()[0]},\n\n"
        f"I came across your profile and was impressed by your experience as a {candidate['title']}, "
        f"especially your skills in {skill_str}.\n\n"
        f"We're hiring a {jd.get('role_title', 'engineer')} and think you'd be a great fit. "
        f"Would you be open to a quick chat?\n\nBest,\nTalentScout AI"
    )


def simulate_candidate_response(
    candidate: Dict, jd: Dict, recruiter_message: str, conversation_so_far: List[Dict]
) -> str:
    system = f"""You are roleplaying as {candidate['name']}, a {candidate['title']} with
{candidate['years_experience']} years of experience.

Profile:
- Skills: {', '.join(candidate['skills'])}
- Location: {candidate['location']}
- Availability: {candidate['availability']}
- Salary expectation: {candidate['salary_expectation']}
- Bio: {candidate['bio']}

Respond naturally. Keep responses to 3-5 sentences. Stay in character."""

    messages = conversation_so_far + [{"role": "user", "content": recruiter_message}]
    try:
        return _call_llm(system, messages)
    except Exception:
        return _fallback_candidate_response(candidate)


def _fallback_candidate_response(candidate: Dict) -> str:
    import random
    return random.choice([
        f"Thanks for reaching out! The role sounds interesting — could you share more about the tech stack?",
        f"Hi, appreciate the message. I'm {candidate['availability'].lower()} — what does the day-to-day look like?",
        f"This sounds promising. I'm particularly interested in the technical challenges. Can we schedule a call?",
    ])


def generate_followup_question(turn: int, jd: Dict) -> str:
    questions = [
        f"Great to hear! Are you open to the {jd.get('remote_policy', 'hybrid')} work arrangement, and what's your current notice period?",
        f"On compensation — the role is budgeted at market rate for a {jd.get('seniority', 'Senior')} {jd.get('role_title', 'Engineer')}. Does that align with your expectations?",
        f"Last question — how actively are you exploring opportunities right now, and what would make this a clear yes for you?",
    ]
    return questions[min(turn, len(questions) - 1)]


def score_interest(conversation: List[Dict], candidate: Dict) -> Tuple[float, dict]:
    convo_text = "\n".join(
        f"{'Recruiter' if m['role'] == 'user' else candidate['name']}: {m['content']}"
        for m in conversation
    )
    system = "You analyze candidate interest signals in recruiting conversations. Return ONLY a JSON object."
    prompt = f"""Analyze this recruiting conversation and score candidate interest.

Conversation:
{convo_text}

Return ONLY this JSON (no markdown):
{{
  "interest_score": <integer 0-100>,
  "confidence": "high" | "medium" | "low",
  "signals": ["2-3 key signals observed"],
  "summary": "one sentence summary"
}}"""

    try:
        raw = _call_llm(system, [{"role": "user", "content": prompt}], max_tokens=300, json_mode=True)
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        data = json.loads(raw)
        return float(data["interest_score"]), data
    except Exception:
        return _fallback_interest_score(conversation, candidate)


def _fallback_interest_score(conversation: List[Dict], candidate: Dict) -> Tuple[float, dict]:
    positive = ["interested", "excited", "open", "yes", "definitely", "love", "great", "call", "chat", "sounds good"]
    negative = ["not looking", "not interested", "pass", "no thank"]
    text = " ".join(m["content"].lower() for m in conversation if m["role"] == "assistant")
    pos = sum(1 for w in positive if w in text)
    neg = sum(1 for w in negative if w in text)
    score = min(max(50 + pos * 8 - neg * 15, 10), 95)
    return float(score), {
        "interest_score": score, "confidence": "low",
        "signals": ["Keyword-based analysis (no API)"],
        "summary": "Interest estimated from conversation keywords.",
    }


def run_outreach_simulation(candidate: Dict, jd: Dict) -> Dict:
    """Run the full 3-turn outreach simulation for one candidate."""
    conversation = []

    msg1 = generate_outreach_message(candidate, jd)
    conversation.append({"role": "user", "content": msg1, "speaker": "Recruiter"})
    reply1 = simulate_candidate_response(candidate, jd, msg1, [])
    conversation.append({"role": "assistant", "content": reply1, "speaker": candidate["name"]})

    msg2 = generate_followup_question(0, jd)
    conversation.append({"role": "user", "content": msg2, "speaker": "Recruiter"})
    reply2 = simulate_candidate_response(candidate, jd, msg2,
        [{"role": m["role"], "content": m["content"]} for m in conversation[:-1]])
    conversation.append({"role": "assistant", "content": reply2, "speaker": candidate["name"]})

    msg3 = generate_followup_question(1, jd)
    conversation.append({"role": "user", "content": msg3, "speaker": "Recruiter"})
    reply3 = simulate_candidate_response(candidate, jd, msg3,
        [{"role": m["role"], "content": m["content"]} for m in conversation[:-1]])
    conversation.append({"role": "assistant", "content": reply3, "speaker": candidate["name"]})

    interest_score, interest_meta = score_interest(conversation, candidate)
    return {**candidate, "conversation": conversation,
            "interest_score": round(interest_score, 1), "interest_meta": interest_meta}