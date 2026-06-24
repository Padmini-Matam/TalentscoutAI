import json
import re
import streamlit as st

def parse_resume_fallback(resume_text: str) -> dict:
    """A simple fallback parser for resumes if LLMs fail."""
    text_lower = resume_text.lower()
    
    name = "Uploaded Candidate"
    lines = [line.strip() for line in resume_text.split('\n') if line.strip()]
    if lines:
        name = lines[0][:50]
        
    skills = []
    common_skills = ["python", "java", "c++", "javascript", "react", "node.js", "aws", "docker", "kubernetes", "sql", "machine learning", "pytorch", "tensorflow"]
    for s in common_skills:
        if s in text_lower:
            skills.append(s.title())
            
    years_experience = 0
    import re
    m = re.search(r'(\d+)\+?\s*years? of experience', text_lower)
    if m:
        years_experience = int(m.group(1))
        
    return {
        "id": 999,
        "name": name,
        "title": "Software Professional",
        "years_experience": years_experience,
        "skills": skills if skills else ["Python", "Problem Solving"],
        "location": "Remote",
        "bio": "Profile parsed from uploaded resume.",
        "availability": "Negotiable",
        "salary_expectation": "Negotiable",
        "education": "Not specified"
    }

def parse_resume(resume_text: str, api_provider: str = "groq") -> dict:
    """Parse raw resume text into a structured candidate profile."""
    prompt = f"""Parse the following resume text into a structured JSON candidate profile.
Return ONLY valid JSON, no markdown formatting.

Resume Text:
{resume_text[:4000]}

Return this exact JSON structure:
{{
  "id": 999,
  "name": "Candidate Full Name",
  "title": "Current or Most Recent Job Title",
  "years_experience": number (total years of experience),
  "skills": ["List", "Of", "Top 10 Technical Skills"],
  "location": "City, Country or Remote",
  "bio": "A 2-sentence professional summary.",
  "availability": "Immediate / 1 month notice / etc.",
  "salary_expectation": "Negotiable",
  "education": "Highest degree, University"
}}
"""
    try:
        if api_provider == "groq" and st.secrets.get("GROQ_API_KEY"):
            import groq
            client = groq.Groq(api_key=st.secrets.get("GROQ_API_KEY", ""))
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": "You are an expert HR parser. Return only JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
            
        elif api_provider == "claude" and st.secrets.get("ANTHROPIC_API_KEY"):
            import anthropic
            client = anthropic.Anthropic(api_key=st.secrets.get("ANTHROPIC_API_KEY", ""))
            message = client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}]
            )
            raw = message.content[0].text.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)
            
        elif st.secrets.get("OPENAI_API_KEY"):
            import openai
            client = openai.OpenAI(api_key=st.secrets.get("OPENAI_API_KEY", ""))
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert HR parser. Return only JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
    except Exception as e:
        st.warning(f"Failed to parse resume with LLM: {e}. Using fallback parser.")
        
    return parse_resume_fallback(resume_text)
