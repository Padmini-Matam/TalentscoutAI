"""
JD Parser Agent - with improved fallback and auto OpenAI fallback
"""
import json
import re
import streamlit as st


def parse_jd_with_claude(jd_text: str) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=st.secrets.get("ANTHROPIC_API_KEY", ""))
    message = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": f"""Parse this Job Description into structured JSON. Return ONLY valid JSON, no markdown, no explanation.

Job Description:
{jd_text}

Return this exact JSON structure:
{{
  "role_title": "string",
  "seniority": "Junior/Mid/Senior/Lead/Principal",
  "required_skills": ["list of must-have skills"],
  "preferred_skills": ["list of nice-to-have skills"],
  "min_experience_years": number,
  "max_experience_years": number or null,
  "key_responsibilities": ["list of 3-5 main responsibilities"],
  "domain": "string (e.g. FinTech, HealthTech, SaaS, etc.)",
  "team_size": "string or null",
  "remote_policy": "Remote/Hybrid/On-site/Not specified"
}}"""}]
    )
    raw = message.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def parse_jd_with_openai(jd_text: str) -> dict:
    import openai
    client = openai.OpenAI(api_key=st.secrets.get("OPENAI_API_KEY", ""))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a precise JD parser. Return only valid JSON, no markdown."},
            {"role": "user", "content": f"""Parse this Job Description into structured JSON.

Job Description:
{jd_text}

Return this exact JSON structure:
{{
  "role_title": "string",
  "seniority": "Junior/Mid/Senior/Lead/Principal",
  "required_skills": ["list of must-have skills"],
  "preferred_skills": ["list of nice-to-have skills"],
  "min_experience_years": number,
  "max_experience_years": number or null,
  "key_responsibilities": ["list of 3-5 main responsibilities"],
  "domain": "string",
  "team_size": "string or null",
  "remote_policy": "Remote/Hybrid/On-site/Not specified"
}}"""}
        ],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)


def parse_jd_with_groq(jd_text: str) -> dict:
    import groq
    import time
    client = groq.Groq(api_key=st.secrets.get("GROQ_API_KEY", ""))
    
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "You are a precise JD parser. Return only valid JSON, no markdown."},
                    {"role": "user", "content": f"""Parse this Job Description into structured JSON.
        
        Job Description:
        {jd_text}
        
        Return this exact JSON structure:
        {{
          "role_title": "string",
          "seniority": "Junior/Mid/Senior/Lead/Principal",
          "required_skills": ["list of must-have skills"],
          "preferred_skills": ["list of nice-to-have skills"],
          "min_experience_years": number,
          "max_experience_years": number or null,
          "key_responsibilities": ["list of 3-5 main responsibilities"],
          "domain": "string",
          "team_size": "string or null",
          "remote_policy": "Remote/Hybrid/On-site/Not specified"
        }}"""}
                ],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                import re
                m = re.search(r"try again in ([0-9.]+)s", str(e))
                wait_time = float(m.group(1)) + 0.5 if m else 6.0
                time.sleep(wait_time)
                continue
            raise e


def parse_jd_fallback(jd_text: str) -> dict:
    """Improved rule-based parser — scores skills by frequency and context."""
    jd_lower = jd_text.lower()

    # Comprehensive skill list with weights
    skill_groups = {
        "ML/AI": ["python", "tensorflow", "pytorch", "keras", "scikit-learn", "mlops",
                  "mlflow", "kubeflow", "machine learning", "deep learning", "nlp",
                  "llm", "langchain", "huggingface", "transformers", "cuda",
                  "feature engineering", "computer vision", "rlhf"],
        "Backend": ["django", "fastapi", "flask", "spring boot", "node.js", "express",
                    "rest api", "graphql", "microservices", "grpc"],
        "Data": ["spark", "kafka", "airflow", "dbt", "snowflake", "bigquery",
                 "pandas", "sql", "postgresql", "mysql", "mongodb", "redis",
                 "elasticsearch", "etl"],
        "Cloud/Infra": ["aws", "gcp", "azure", "docker", "kubernetes", "terraform",
                        "ci/cd", "jenkins", "ansible", "prometheus", "linux"],
        "Languages": ["python", "java", "javascript", "typescript", "go", "rust",
                      "c++", "c#", "ruby", "scala", "kotlin"],
        "Frontend": ["react", "vue", "angular", "css", "webpack", "figma"],
        "Process": ["agile", "scrum", "git"],
    }

    # Score each skill by how many times it appears
    skill_scores: dict = {}
    for skills in skill_groups.values():
        for skill in skills:
            count = jd_lower.count(skill.lower())
            if count > 0:
                # Boost if near "required" / "must"
                boost = 2 if any(
                    skill.lower() in line and any(
                        w in line for w in ["required", "must", "need", "essential", "experience in", "proficient"]
                    )
                    for line in jd_lower.split('\n')
                ) else 1
                canonical = skill.title()
                skill_scores[canonical] = skill_scores.get(canonical, 0) + count * boost

    sorted_skills = sorted(skill_scores.items(), key=lambda x: x[1], reverse=True)
    all_detected = [s for s, _ in sorted_skills]
    required_skills = all_detected[:7] if all_detected else ["Python", "SQL"]
    preferred_skills = all_detected[7:12] if len(all_detected) > 7 else []

    # Experience
    min_exp, max_exp = 2, None
    for pattern in [r'(\d+)\+\s*years?', r'(\d+)\s*[-–]\s*(\d+)\s*years?',
                    r'minimum\s+(\d+)\s*years?', r'at\s+least\s+(\d+)\s*years?',
                    r'(\d+)\s*years?\s+(?:of\s+)?(?:industry\s+)?experience']:
        m = re.search(pattern, jd_lower)
        if m:
            min_exp = int(m.group(1))
            if m.lastindex and m.lastindex >= 2 and m.group(2):
                max_exp = int(m.group(2))
            break

    # Seniority
    seniority = "Mid"
    for keyword, level in [
        ("principal", "Principal"), ("staff engineer", "Principal"),
        ("tech lead", "Lead"), ("lead", "Lead"),
        ("senior", "Senior"), ("sr.", "Senior"),
        ("junior", "Junior"), ("jr.", "Junior"), ("entry level", "Junior"),
    ]:
        if keyword in jd_lower:
            seniority = level
            break
    if seniority == "Mid":
        if min_exp >= 7: seniority = "Lead"
        elif min_exp >= 4: seniority = "Senior"
        elif min_exp <= 1: seniority = "Junior"

    # Role title: first short non-empty line
    role_title = "Software Engineer"
    for line in jd_text.strip().split('\n'):
        line = line.strip()
        if 5 < len(line) < 80 and not line.startswith(('http', '#', '---')):
            role_title = line
            break

    # Domain
    domain = "Technology"
    for d, keywords in {
        "FinTech": ["fintech", "finance", "banking", "payment", "fraud", "credit"],
        "HealthTech": ["health", "medical", "clinical", "hospital", "pharma"],
        "AI/ML": ["ai platform", "machine learning", "llm", "generative ai", "ml platform"],
        "E-commerce": ["ecommerce", "retail", "marketplace"],
        "SaaS": ["saas", "b2b", "enterprise software"],
        "EdTech": ["education", "learning", "edtech"],
    }.items():
        if any(k in jd_lower for k in keywords):
            domain = d
            break

    # Remote policy
    remote_policy = "Not specified"
    if "fully remote" in jd_lower or "100% remote" in jd_lower:
        remote_policy = "Remote"
    elif "hybrid" in jd_lower:
        remote_policy = "Hybrid"
    elif any(w in jd_lower for w in ["on-site", "onsite", "in office", "in-office"]):
        remote_policy = "On-site"
    elif "remote" in jd_lower:
        remote_policy = "Remote"

    # Responsibilities: extract bullet lines
    responsibilities = []
    for line in jd_text.split('\n'):
        line = line.strip()
        if line.startswith(('-', '•', '*', '–')) and len(line) > 15:
            clean = re.sub(r'^[-•*–]\s*', '', line).strip()
            if clean and len(responsibilities) < 5:
                responsibilities.append(clean)
    if not responsibilities:
        responsibilities = [
            "Design and build scalable software solutions",
            "Collaborate with cross-functional teams",
            "Write clean, well-tested code",
            "Participate in code reviews",
        ]

    return {
        "role_title": role_title,
        "seniority": seniority,
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "min_experience_years": min_exp,
        "max_experience_years": max_exp,
        "key_responsibilities": responsibilities,
        "domain": domain,
        "team_size": None,
        "remote_policy": remote_policy,
    }


def parse_jd(jd_text: str, api_provider: str = "claude") -> dict:
    """Main entry point. Tries Groq → Claude → OpenAI → rule-based fallback."""

    if api_provider == "groq" and st.secrets.get("GROQ_API_KEY"):
        try:
            return parse_jd_with_groq(jd_text)
        except Exception as e:
            st.warning(f"Groq parsing failed: {e}")

    if api_provider == "claude" and st.secrets.get("ANTHROPIC_API_KEY"):
        try:
            return parse_jd_with_claude(jd_text)
        except Exception as e:
            if "credit" not in str(e).lower():
                st.warning(f"Claude parsing failed: {e}")

    # Auto-try OpenAI if key present (fallback from Claude too)
    if st.secrets.get("OPENAI_API_KEY") and api_provider in ("claude", "openai"):
        try:
            return parse_jd_with_openai(jd_text)
        except Exception as e:
            st.warning(f"OpenAI parsing failed: {e}. Using rule-based parser.")

    return parse_jd_fallback(jd_text)