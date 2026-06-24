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

def generate_pdf_report(ranked_candidates: List[Dict], role_title: str) -> bytes:
    """Generate a PDF shortlist report using reportlab."""
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    import io

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, rightMargin=30, leftMargin=30, topMargin=30, bottomMargin=30)
    elements = []
    
    styles = getSampleStyleSheet()
    title_style = styles['Heading1']
    title_style.alignment = 1  # Center
    
    h2_style = styles['Heading2']
    h3_style = styles['Heading3']
    normal_style = styles['Normal']
    
    elements.append(Paragraph(f"Candidate Shortlist: {role_title}", title_style))
    elements.append(Spacer(1, 20))
    
    for c in ranked_candidates:
        elements.append(Paragraph(f"#{c['rank']} - {c['name']} ({c['tier']})", h2_style))
        elements.append(Paragraph(f"<b>Title:</b> {c['title']} | <b>Exp:</b> {c['years_experience']} yrs | <b>Location:</b> {c['location']}", normal_style))
        elements.append(Paragraph(f"<b>Combined Score:</b> {c['combined_score']} | <b>Match:</b> {c['match_score']} | <b>Interest:</b> {c['interest_score']}", normal_style))
        elements.append(Spacer(1, 5))
        
        elements.append(Paragraph(f"<b>Top Skills:</b> {', '.join(c['skills'][:6])}", normal_style))
        elements.append(Paragraph(f"<b>Match Reason:</b> {c['match_reason']}", normal_style))
        
        interest_meta = c.get('interest_meta', {})
        if interest_meta:
            elements.append(Paragraph(f"<b>Interest Summary:</b> {interest_meta.get('summary', '')}", normal_style))
            
        elements.append(Spacer(1, 10))
        
        # Transcript
        if c.get("conversation"):
            elements.append(Paragraph("<b>Simulated Outreach Transcript:</b>", h3_style))
            for msg in c["conversation"]:
                role_label = "Recruiter" if msg["role"] == "user" else c["name"]
                elements.append(Paragraph(f"<b>{role_label}:</b> {msg['content']}", normal_style))
                elements.append(Spacer(1, 3))
                
        elements.append(Spacer(1, 20))
        
    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    
    return pdf_bytes

import plotly.graph_objects as go

def create_radar_chart(ranked_candidates: list) -> go.Figure:
    """
    Takes the top 3 candidates from your ranked list and returns
    a Plotly radar chart comparing their 4 scoring dimensions.
    """
    top3 = ranked_candidates[:3]
    categories = ["Skills", "Experience", "Seniority", "Semantic Fit", "Skills"]  # repeat first to close shape

    colors = ["#7F77DD", "#1D9E75", "#D85A30"]  # purple, teal, coral

    fig = go.Figure()

    for i, candidate in enumerate(top3):
        values = [
            candidate.get("skill_score", 0),
            candidate.get("experience_score", 0),
            candidate.get("seniority_score", 0),
            candidate.get("semantic_score", 0),
            candidate.get("skill_score", 0),  # close the polygon
        ]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",
            name=candidate.get("name", f"Candidate {i+1}"),
            line=dict(color=colors[i], width=2),
            fillcolor=colors[i],
            opacity=0.25,
        ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10),
                gridcolor="rgba(128,128,128,0.2)",
            ),
            angularaxis=dict(
                tickfont=dict(size=12),
                gridcolor="rgba(128,128,128,0.2)",
            ),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(size=12),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=40, b=60, l=60, r=60),
        title=dict(
            text="Top 3 Candidates — Score Breakdown",
            x=0.5,
            font=dict(size=14),
        ),
    )

    return fig