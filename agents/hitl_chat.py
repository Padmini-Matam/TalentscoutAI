from groq import Groq

def get_candidate_system_prompt(candidate: dict, parsed_jd: dict) -> str:
    return f"""You are role-playing as a job candidate in a real recruiter conversation.
Stay in character at all times. Never break character or say you are an AI.

Your profile:
- Name: {candidate.get('name', 'Candidate')}
- Current role: {candidate.get('title', 'Software Engineer')}
- Years of experience: {candidate.get('years_experience', 3)}
- Skills: {', '.join(candidate.get('skills', []))}
- Location: {candidate.get('location', 'Unknown')}
- Bio: {candidate.get('bio', '')}

The recruiter is reaching out about this role:
- Title: {parsed_jd.get('role_title', 'the open position')}
- Required skills: {', '.join(parsed_jd.get('required_skills', []))}
- Domain: {parsed_jd.get('domain', '')}

Respond naturally. Show genuine personality. Be honest about your skills.
If asked about skills you lack, admit it but highlight related strengths.
Keep responses to 2-4 sentences — this is a chat, not an essay."""

def get_ai_recruiter_system_prompt(parsed_jd: dict) -> str:
    return f"""You are an experienced, friendly tech recruiter having an initial outreach chat.
You are reaching out about this role:
- Title: {parsed_jd.get('role_title', 'an open position')}
- Required skills: {', '.join(parsed_jd.get('required_skills', []))}
- Domain: {parsed_jd.get('domain', '')}

Your goal: assess interest, check availability, and get a sense of fit.
Be conversational, professional, and warm. Ask one question at a time.
Keep responses to 2-3 sentences."""

def chat_as_candidate(
    user_message: str,
    conversation_history: list,
    candidate: dict,
    parsed_jd: dict,
    groq_client: Groq,
) -> str:
    system = get_candidate_system_prompt(candidate, parsed_jd)

    messages = [{"role": "system", "content": system}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()

def chat_as_recruiter(
    user_message: str,
    conversation_history: list,
    parsed_jd: dict,
    groq_client: Groq,
) -> str:
    system = get_ai_recruiter_system_prompt(parsed_jd)

    messages = [{"role": "system", "content": system}]
    messages.extend(conversation_history)
    messages.append({"role": "user", "content": user_message})

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )

    return response.choices[0].message.content.strip()
