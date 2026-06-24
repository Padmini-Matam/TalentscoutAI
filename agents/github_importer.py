import requests
import json
from groq import Groq

def fetch_github_profile(username: str) -> dict:
    """
    Fetches public GitHub data for a given username.
    Returns a dict with: bio, location, top_languages, repo_descriptions.
    Raises ValueError if the user is not found.
    """
    headers = {"Accept": "application/vnd.github+json"}

    # Basic profile
    profile_resp = requests.get(
        f"https://api.github.com/users/{username}", headers=headers, timeout=10
    )
    if profile_resp.status_code == 404:
        raise ValueError(f"GitHub user '{username}' not found.")
    profile_resp.raise_for_status()
    profile = profile_resp.json()

    # Top repos (sorted by stars, up to 6)
    repos_resp = requests.get(
        f"https://api.github.com/users/{username}/repos",
        headers=headers,
        params={"sort": "stars", "per_page": 6},
        timeout=10,
    )
    repos_resp.raise_for_status()
    repos = repos_resp.json()

    # Language breakdown across repos
    lang_counts: dict[str, int] = {}
    repo_descriptions = []

    for repo in repos:
        lang = repo.get("language")
        if lang:
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        desc = repo.get("description") or ""
        if desc:
            repo_descriptions.append(f"{repo['name']}: {desc}")

    top_languages = sorted(lang_counts, key=lang_counts.get, reverse=True)[:6]

    return {
        "username": username,
        "name": profile.get("name") or username,
        "bio": profile.get("bio") or "",
        "location": profile.get("location") or "Unknown",
        "company": profile.get("company") or "",
        "public_repos": profile.get("public_repos", 0),
        "followers": profile.get("followers", 0),
        "top_languages": top_languages,
        "repo_descriptions": repo_descriptions[:5],  # keep prompt short
    }

def generate_candidate_profile(github_data: dict, groq_client: Groq) -> dict:
    """
    Feeds raw GitHub data into Llama 3 and returns a structured candidate
    profile in the same JSON format as your candidates.json entries.
    """
    prompt = f"""
You are a recruitment AI. Based on the following GitHub profile data, generate
a structured candidate profile JSON. Return ONLY valid JSON, no markdown, no explanation.

GitHub Data:
- Username: {github_data['username']}
- Name: {github_data['name']}
- Bio: {github_data['bio']}
- Location: {github_data['location']}
- Company: {github_data['company']}
- Top Languages: {', '.join(github_data['top_languages'])}
- Public Repos: {github_data['public_repos']}
- Followers: {github_data['followers']}
- Notable Projects: {'; '.join(github_data['repo_descriptions'])}

Return this exact JSON structure:
{{
  "id": "github_{github_data['username']}",
  "name": "<full name or username>",
  "title": "<inferred current role>",
  "years_experience": <integer, infer from bio and repo count>,
  "location": "<city, country>",
  "skills": ["<skill1>", "<skill2>", ...],
  "bio": "<2-sentence professional summary>",
  "availability": "Negotiable",
  "salary_expectation": "Negotiable"
}}
"""

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=600,
    )

    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if model adds them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    return json.loads(raw)

def import_from_github(username: str, groq_client: Groq) -> dict:
    """
    Main entry point. Pass a GitHub username and your Groq client.
    Returns a candidate profile dict ready to pass into your matcher.
    """
    github_data = fetch_github_profile(username)
    candidate_profile = generate_candidate_profile(github_data, groq_client)
    return candidate_profile
