"""
Ranker Agent
Combines Match Score + Interest Score into a final Combined Score
and produces a ranked shortlist ready for display and export.
"""

from typing import List, Dict
import pandas as pd


# Weights for final combined score
MATCH_WEIGHT = 0.6
INTEREST_WEIGHT = 0.4


def compute_combined_score(match_score: float, interest_score: float) -> float:
    """Compute weighted combined score."""
    return round(MATCH_WEIGHT * match_score + INTEREST_WEIGHT * interest_score, 1)


def assign_rank_tier(combined_score: float) -> str:
    """Assign a human-readable tier label."""
    if combined_score >= 80:
        return "🔥 Top Pick"
    elif combined_score >= 65:
        return "⭐ Strong Fit"
    elif combined_score >= 50:
        return "✅ Good Match"
    elif combined_score >= 35:
        return "🔎 Consider"
    else:
        return "⚪ Low Match"


def flag_uncertainty(interest_meta: dict) -> bool:
    """Flag if interest assessment has low confidence."""
    if not interest_meta:
        return True
    return interest_meta.get("confidence", "medium") == "low"


def rank_candidates(scored_candidates: List[Dict]) -> List[Dict]:
    """
    Final ranking step — applies combined score and tier labels.
    
    Args:
        scored_candidates: List of candidates that have BOTH match_score 
                           and interest_score populated.
    Returns:
        Ranked list with rank number, combined_score, tier, and uncertainty flag.
    """
    ranked = []

    for candidate in scored_candidates:
        match_score = candidate.get("match_score", 0)
        interest_score = candidate.get("interest_score", 50)  # default 50 if not run

        combined = compute_combined_score(match_score, interest_score)
        tier = assign_rank_tier(combined)
        uncertain = flag_uncertainty(candidate.get("interest_meta", {}))

        ranked.append({
            **candidate,
            "combined_score": combined,
            "tier": tier,
            "uncertain_interest": uncertain,
        })

    # Sort by combined score descending
    ranked.sort(key=lambda x: x["combined_score"], reverse=True)

    # Assign rank numbers
    for i, c in enumerate(ranked):
        c["rank"] = i + 1

    return ranked


def build_shortlist_dataframe(ranked_candidates: List[Dict]) -> pd.DataFrame:
    """
    Build a clean DataFrame for display in the Streamlit table.
    """
    rows = []
    for c in ranked_candidates:
        interest_meta = c.get("interest_meta", {})
        confidence = interest_meta.get("confidence", "—") if interest_meta else "—"
        summary = interest_meta.get("summary", "—") if interest_meta else "—"
        uncertain_flag = " ⚠️" if c.get("uncertain_interest") else ""

        rows.append({
            "Rank": c["rank"],
            "Tier": c["tier"],
            "Name": c["name"],
            "Title": c["title"],
            "Exp (yrs)": c["years_experience"],
            "Location": c["location"],
            "Match Score": c["match_score"],
            "Interest Score": f"{c['interest_score']}{uncertain_flag}",
            "Combined Score": c["combined_score"],
            "Match Reason": c["match_reason"],
            "Interest Summary": summary,
            "Confidence": confidence,
            "Availability": c["availability"],
            "Salary Expectation": c["salary_expectation"],
        })

    return pd.DataFrame(rows)


def build_export_dataframe(ranked_candidates: List[Dict]) -> pd.DataFrame:
    """
    Build a CSV-ready DataFrame with all relevant fields for export.
    """
    rows = []
    for c in ranked_candidates:
        interest_meta = c.get("interest_meta", {})
        signals = "; ".join(interest_meta.get("signals", [])) if interest_meta else ""

        rows.append({
            "Rank": c["rank"],
            "Tier": c["tier"],
            "Name": c["name"],
            "Title": c["title"],
            "Years Experience": c["years_experience"],
            "Location": c["location"],
            "Education": c.get("education", ""),
            "Skills": ", ".join(c["skills"]),
            "Availability": c["availability"],
            "Salary Expectation": c["salary_expectation"],
            "Match Score": c["match_score"],
            "Skill Score": c.get("skill_score", ""),
            "Experience Score": c.get("exp_score", ""),
            "Seniority Score": c.get("seniority_score", ""),
            "Semantic Score": c.get("semantic_score", ""),
            "Interest Score": c["interest_score"],
            "Interest Confidence": interest_meta.get("confidence", "") if interest_meta else "",
            "Interest Signals": signals,
            "Combined Score": c["combined_score"],
            "Match Reason": c["match_reason"],
            "Interest Summary": interest_meta.get("summary", "") if interest_meta else "",
        })

    return pd.DataFrame(rows)


def get_top_n(ranked_candidates: List[Dict], n: int = 10) -> List[Dict]:
    """Return top N candidates."""
    return ranked_candidates[:n]


def get_score_distribution(ranked_candidates: List[Dict]) -> Dict:
    """Return summary stats for display."""
    if not ranked_candidates:
        return {}

    combined_scores = [c["combined_score"] for c in ranked_candidates]
    match_scores = [c["match_score"] for c in ranked_candidates]

    return {
        "total_candidates": len(ranked_candidates),
        "top_picks": sum(1 for c in ranked_candidates if c["tier"] == "🔥 Top Pick"),
        "strong_fits": sum(1 for c in ranked_candidates if c["tier"] == "⭐ Strong Fit"),
        "avg_match": round(sum(match_scores) / len(match_scores), 1),
        "avg_combined": round(sum(combined_scores) / len(combined_scores), 1),
        "highest_score": max(combined_scores),
    }