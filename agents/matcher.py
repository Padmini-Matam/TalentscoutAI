"""
Match Scoring Engine
Computes a Match Score (0-100) for each candidate against a parsed JD.
Uses skill overlap + experience fit + semantic embedding similarity.
"""

import numpy as np
from typing import List, Dict
import json
import os


def load_candidates() -> List[Dict]:
    """Load mock candidate dataset."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, "data", "candidates.json")
    with open(data_path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_skill_overlap(candidate_skills: List[str], required_skills: List[str], preferred_skills: List[str]) -> float:
    """Compute skill match score based on overlap."""
    candidate_lower = {s.lower() for s in candidate_skills}
    required_lower = {s.lower() for s in required_skills}
    preferred_lower = {s.lower() for s in preferred_skills}
    
    # Required skills match (weighted 70%)
    if required_lower:
        required_match = len(candidate_lower & required_lower) / len(required_lower)
    else:
        required_match = 0.5
    
    # Preferred skills match (weighted 30%)
    if preferred_lower:
        preferred_match = len(candidate_lower & preferred_lower) / len(preferred_lower)
    else:
        preferred_match = 0.5
    
    return (0.7 * required_match + 0.3 * preferred_match) * 100


def compute_experience_fit(candidate_years: int, min_exp: int, max_exp) -> float:
    """Compute experience fit score."""
    try:
        candidate_years = int(candidate_years) if candidate_years is not None else 0
    except (ValueError, TypeError):
        candidate_years = 0
        
    try:
        min_exp = int(min_exp) if min_exp is not None else 0
    except (ValueError, TypeError):
        min_exp = 0
        
    try:
        max_exp = int(max_exp) if max_exp is not None else None
    except (ValueError, TypeError):
        max_exp = None

    if candidate_years >= min_exp:
        if max_exp is None or candidate_years <= max_exp:
            return 100.0
        elif candidate_years <= max_exp + 3:
            return 80.0  # Slight overqualification
        else:
            return 60.0  # Significantly overqualified
    else:
        gap = min_exp - candidate_years
        if gap == 1:
            return 75.0  # 1 year short — acceptable
        elif gap == 2:
            return 50.0
        else:
            return max(20.0, 100 - gap * 20)


def compute_seniority_fit(candidate_title: str, required_seniority: str) -> float:
    """Compute seniority alignment score."""
    seniority_map = {
        "intern": 0, "junior": 1, "jr": 1, "associate": 1,
        "mid": 2, "intermediate": 2,
        "senior": 3, "sr": 3,
        "lead": 4, "staff": 4, "principal": 5, "architect": 5,
        "manager": 4, "director": 5, "head": 5, "vp": 6, "cto": 7
    }
    
    seniority_req_map = {
        "Junior": 1, "Mid": 2, "Senior": 3, "Lead": 4, "Principal": 5
    }
    
    title_lower = candidate_title.lower()
    candidate_level = 2  # default to mid
    for key, val in seniority_map.items():
        if key in title_lower:
            candidate_level = val
            break
    
    required_level = seniority_req_map.get(required_seniority, 2)
    diff = abs(candidate_level - required_level)
    
    if diff == 0:
        return 100.0
    elif diff == 1:
        return 80.0
    elif diff == 2:
        return 55.0
    else:
        return 30.0


def get_semantic_similarity(candidate: Dict, jd: Dict) -> float:
    """
    Compute semantic similarity using sentence-transformers (if available).
    Falls back to keyword-based similarity if library not installed.
    """
    candidate_text = f"{candidate['title']} {candidate['bio']} {' '.join(candidate['skills'])}"
    jd_text = f"{jd['role_title']} {' '.join(jd['required_skills'])} {' '.join(jd.get('preferred_skills', []))} {' '.join(jd.get('key_responsibilities', []))}"
    
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode([candidate_text, jd_text])
        sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        return float(sim) * 100
    except ImportError:
        # Fallback: simple token overlap
        cand_tokens = set(candidate_text.lower().split())
        jd_tokens = set(jd_text.lower().split())
        if not jd_tokens:
            return 50.0
        overlap = len(cand_tokens & jd_tokens) / len(jd_tokens)
        return min(overlap * 150, 100.0)  # scale up for keyword method


def generate_match_reason(candidate: Dict, jd: Dict, skill_score: float, exp_score: float) -> str:
    """Generate a human-readable match reason."""
    candidate_lower = {s.lower() for s in candidate['skills']}
    required_lower = {s.lower() for s in jd.get('required_skills', [])}
    matched = list(candidate_lower & required_lower)
    missing = list(required_lower - candidate_lower)
    
    reasons = []
    
    if matched:
        top_matched = [s.title() for s in matched[:3]]
        reasons.append(f"Matches key skills: {', '.join(top_matched)}")
    
    if exp_score >= 100:
        reasons.append(f"{candidate['years_experience']} yrs experience meets requirement")
    elif exp_score >= 75:
        reasons.append(f"Experience slightly below requirement but promising")
    
    if skill_score >= 80:
        reasons.append("Strong skill alignment with JD")
    elif skill_score >= 50:
        reasons.append("Partial skill match")
    
    if missing:
        top_missing = [s.title() for s in missing[:2]]
        reasons.append(f"Lacks: {', '.join(top_missing)}")
    
    return " · ".join(reasons) if reasons else "Moderate profile match"


def score_candidates(jd: Dict, use_semantic: bool = True, extra_candidates: List[Dict] = None) -> List[Dict]:
    """
    Score all candidates against a parsed JD.
    
    Args:
        jd: Parsed JD dict from jd_parser
        use_semantic: Whether to use semantic embeddings
        extra_candidates: Optional list of additional candidates (e.g. from uploaded resumes)
    
    Returns:
        List of candidates with match scores, sorted descending
    """
    candidates = load_candidates()
    if extra_candidates:
        candidates.extend(extra_candidates)
        
    scored = []
    
    for candidate in candidates:
        skill_score = compute_skill_overlap(
            candidate['skills'],
            jd.get('required_skills', []),
            jd.get('preferred_skills', [])
        )
        
        exp_score = compute_experience_fit(
            candidate['years_experience'],
            jd.get('min_experience_years', 0),
            jd.get('max_experience_years', None)
        )
        
        seniority_score = compute_seniority_fit(
            candidate['title'],
            jd.get('seniority', 'Mid')
        )
        
        if use_semantic:
            semantic_score = get_semantic_similarity(candidate, jd)
        else:
            semantic_score = (skill_score + exp_score) / 2  # simple fallback
        
        # Weighted composite score
        match_score = (
            0.40 * skill_score +
            0.25 * exp_score +
            0.20 * seniority_score +
            0.15 * semantic_score
        )
        
        match_score = round(min(max(match_score, 0), 100), 1)
        
        match_reason = generate_match_reason(candidate, jd, skill_score, exp_score)
        
        scored_candidate = {
            **candidate,
            "match_score": match_score,
            "skill_score": round(skill_score, 1),
            "exp_score": round(exp_score, 1),
            "seniority_score": round(seniority_score, 1),
            "semantic_score": round(semantic_score, 1),
            "match_reason": match_reason,
            "interest_score": None,
            "combined_score": None,
            "conversation": None
        }
        
        scored.append(scored_candidate)
    
    # Sort by match score descending
    scored.sort(key=lambda x: x['match_score'], reverse=True)
    return scored