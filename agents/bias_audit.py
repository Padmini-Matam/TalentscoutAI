import statistics

FEMININE_NAMES = {
    "ananya", "meera", "priya", "neha", "divya", "pooja", "kavya", "shreya",
    "riya", "sanya", "aisha", "fatima", "sara", "lisa", "emma", "sophia",
    "jessica", "jennifer", "sarah", "emily", "ashley", "amanda", "rachel",
}
MASCULINE_NAMES = {
    "arjun", "rahul", "amit", "rohan", "vikram", "aditya", "karthik", "suresh",
    "ravi", "sanjay", "james", "john", "michael", "robert", "william", "david",
    "richard", "thomas", "charles", "daniel", "matthew", "anthony", "mark",
}

def infer_gender_proxy(name: str) -> str:
    first = name.strip().split()[0].lower()
    if first in FEMININE_NAMES:
        return "F"
    if first in MASCULINE_NAMES:
        return "M"
    return "Unknown"

TIER1_CITIES = {
    "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "chennai",
    "pune", "new york", "san francisco", "london", "singapore", "berlin",
    "amsterdam", "toronto", "sydney",
}

def infer_location_tier(location: str) -> str:
    loc_lower = location.lower()
    for city in TIER1_CITIES:
        if city in loc_lower:
            return "Tier 1"
    return "Tier 2+"

def run_bias_audit(ranked_candidates: list) -> dict:
    gender_groups: dict[str, list[float]] = {"M": [], "F": [], "Unknown": []}
    location_groups: dict[str, list[float]] = {"Tier 1": [], "Tier 2+": []}

    for c in ranked_candidates:
        score = c.get("combined_score", c.get("match_score", 0))
        gender = infer_gender_proxy(c.get("name", ""))
        location_tier = infer_location_tier(c.get("location", ""))
        gender_groups[gender].append(score)
        location_groups[location_tier].append(score)

    def group_stats(groups: dict) -> dict:
        return {
            group: {
                "count": len(scores),
                "avg_score": round(statistics.mean(scores), 1) if scores else 0,
                "scores": [round(s, 1) for s in scores],
            }
            for group, scores in groups.items()
            if scores
        }

    gender_audit = group_stats(gender_groups)
    location_audit = group_stats(location_groups)

    flags = []

    m_avg = gender_audit.get("M", {}).get("avg_score", None)
    f_avg = gender_audit.get("F", {}).get("avg_score", None)
    if m_avg is not None and f_avg is not None:
        gap = abs(m_avg - f_avg)
        if gap > 10:
            higher = "Male-proxy" if m_avg > f_avg else "Female-proxy"
            flags.append(
                f"Gender gap detected: {higher} names score ~{gap:.1f} pts higher on average. "
                f"Review whether required skills inadvertently favour one group."
            )

    t1_avg = location_audit.get("Tier 1", {}).get("avg_score", None)
    t2_avg = location_audit.get("Tier 2+", {}).get("avg_score", None)
    if t1_avg is not None and t2_avg is not None:
        gap = abs(t1_avg - t2_avg)
        if gap > 8:
            flags.append(
                f"Location gap detected: Tier 1 city candidates score ~{gap:.1f} pts higher. "
                f"Consider whether location is a genuine job requirement."
            )

    top5 = ranked_candidates[:5]
    top5_genders = [infer_gender_proxy(c.get("name", "")) for c in top5]
    top5_locations = [infer_location_tier(c.get("location", "")) for c in top5]

    m_in_top5 = top5_genders.count("M")
    f_in_top5 = top5_genders.count("F")
    if len(top5) >= 4 and (m_in_top5 == 0 or f_in_top5 == 0):
        flags.append(
            f"Top 5 shortlist has 0 candidates from one gender proxy group. "
            f"This may indicate an unintentional filter — check skill weighting."
        )

    t1_in_top5 = top5_locations.count("Tier 1")
    if len(top5) >= 4 and t1_in_top5 >= 4:
        flags.append(
            "Top 5 shortlist is dominated by Tier 1 city candidates. "
            "If the role allows remote work, consider relaxing location weighting."
        )

    summary = (
        "No significant bias signals detected."
        if not flags
        else f"{len(flags)} potential fairness issue(s) flagged — review recommended."
    )

    return {
        "gender_audit": gender_audit,
        "location_audit": location_audit,
        "flags": flags,
        "summary": summary,
    }
