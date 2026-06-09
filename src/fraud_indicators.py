"""
Rule-based fraud indicator detection for job postings.
"""

import re
from typing import Dict, List, Tuple

from src.config import SCAM_KEYWORDS


def parse_salary_value(salary_str: str) -> Tuple[float, float]:
    """
    Parse salary range string into min and max values.

    Args:
        salary_str: Salary text e.g. '$40,000 - $60,000'.

    Returns:
        Tuple of (min_salary, max_salary). Returns (0, 0) if unparseable.
    """
    if not salary_str or str(salary_str).lower() in ("nan", "none", ""):
        return 0.0, 0.0

    numbers = re.findall(r"[\d,]+", str(salary_str).replace(",", ""))
    nums = [float(n.replace(",", "")) for n in numbers if n.replace(",", "").isdigit()]

    if not nums:
        return 0.0, 0.0
    if len(nums) == 1:
        return nums[0], nums[0]
    return min(nums), max(nums)


def detect_scam_keywords(text: str) -> List[str]:
    """
    Find scam-related keywords present in text.

    Args:
        text: Job description or combined text.

    Returns:
        List of matched scam keywords.
    """
    if not text:
        return []
    text_lower = str(text).lower()
    return [kw for kw in SCAM_KEYWORDS if kw in text_lower]


def check_advance_payment(advance_requested: bool, payment_type: str) -> Dict:
    """
    Evaluate advance payment scam risk.

    Args:
        advance_requested: Whether user indicated advance payment.
        payment_type: Type of payment requested.

    Returns:
        Dict with risk flag and message.
    """
    risky_types = [
        "registration fee",
        "training fee",
        "security deposit",
        "visa fee",
        "other advance payment",
    ]
    payment_lower = str(payment_type).lower()

    if advance_requested or payment_lower in risky_types:
        return {
            "flag": True,
            "severity": "high",
            "message": "Advance payment request detected — common recruitment scam tactic.",
        }
    return {"flag": False, "severity": "low", "message": "No advance payment indicators."}


def check_missing_company(company_name: str, company_profile: str = "") -> Dict:
    """
    Flag missing or vague company information.

    Args:
        company_name: Company name from form.
        company_profile: Company profile text.

    Returns:
        Risk assessment dict.
    """
    name = str(company_name or "").strip()
    profile = str(company_profile or "").strip()

    if len(name) < 2 or name.lower() in ("n/a", "na", "unknown", "confidential"):
        return {
            "flag": True,
            "severity": "medium",
            "message": "Missing or vague company name.",
        }
    if len(profile) < 20 and len(name) < 5:
        return {
            "flag": True,
            "severity": "medium",
            "message": "Limited company details provided.",
        }
    return {"flag": False, "severity": "low", "message": "Company information present."}


def check_unrealistic_salary(salary_str: str, job_title: str = "") -> Dict:
    """
    Flag unusually high salaries for generic titles.

    Args:
        salary_str: Salary offered text.
        job_title: Job title.

    Returns:
        Risk assessment dict.
    """
    min_sal, max_sal = parse_salary_value(salary_str)
    if max_sal > 200000 and "intern" in str(job_title).lower():
        return {
            "flag": True,
            "severity": "high",
            "message": f"Unrealistic salary (${max_sal:,.0f}) for intern-level role.",
        }
    if max_sal > 500000:
        return {
            "flag": True,
            "severity": "medium",
            "message": f"Extremely high salary (${max_sal:,.0f}) — verify legitimacy.",
        }
    if min_sal > 0 and max_sal < 10000 and min_sal == max_sal:
        return {
            "flag": True,
            "severity": "low",
            "message": "Unusually low fixed salary — may indicate low-quality listing.",
        }
    return {"flag": False, "severity": "low", "message": "Salary range appears reasonable."}


def check_urgency_pressure(text: str) -> Dict:
    """
    Detect urgent hiring pressure tactics in text.

    Args:
        text: Combined job text.

    Returns:
        Risk assessment dict.
    """
    urgency_patterns = [
        r"urgent(?:ly)?\s+hiring",
        r"immediate(?:ly)?\s+start",
        r"limited\s+(?:slots|positions|openings)",
        r"act\s+now",
        r"apply\s+today",
        r"first\s+\d+\s+applicants",
    ]
    text_lower = str(text).lower()
    matches = [p for p in urgency_patterns if re.search(p, text_lower)]
    if matches:
        return {
            "flag": True,
            "severity": "medium",
            "message": "Urgent hiring pressure language detected.",
        }
    return {"flag": False, "severity": "low", "message": "No urgency pressure detected."}


def analyze_job_posting(
    job_title: str,
    company_name: str,
    description: str,
    salary: str,
    location: str = "",
    benefits: str = "",
    contact_info: str = "",
    advance_payment: bool = False,
    payment_type: str = "None",
    company_profile: str = "",
) -> Dict:
    """
    Run full rule-based fraud indicator analysis.

    Args:
        All job posting form fields.

    Returns:
        Complete analysis with indicators, risk score, and risk level.
    """
    combined = " ".join(
        filter(
            None,
            [job_title, company_name, description, benefits, location, contact_info, company_profile],
        )
    )

    indicators: List[Dict] = []

    # Advance payment
    adv = check_advance_payment(advance_payment, payment_type)
    if adv["flag"]:
        indicators.append({"type": "Advance Payment", **adv})

    # Company details
    comp = check_missing_company(company_name, company_profile or description[:200])
    if comp["flag"]:
        indicators.append({"type": "Company Info", **comp})

    # Salary
    sal = check_unrealistic_salary(salary, job_title)
    if sal["flag"]:
        indicators.append({"type": "Salary", **sal})

    # Scam keywords
    keywords = detect_scam_keywords(combined)
    if keywords:
        indicators.append(
            {
                "type": "Scam Keywords",
                "flag": True,
                "severity": "high" if len(keywords) >= 3 else "medium",
                "message": f"Suspicious keywords found: {', '.join(keywords[:5])}",
                "keywords": keywords,
            }
        )

    # Urgency
    urg = check_urgency_pressure(combined)
    if urg["flag"]:
        indicators.append({"type": "Urgency Tactics", **urg})

    # Contact-only email (personal domains sometimes used in scams)
    if contact_info and re.search(
        r"@(?:gmail|yahoo|hotmail|outlook)\.com", str(contact_info).lower()
    ):
        if not company_name or len(str(company_name)) < 3:
            indicators.append(
                {
                    "type": "Contact",
                    "flag": True,
                    "severity": "low",
                    "message": "Personal email used without clear company identity.",
                }
            )

    # Compute aggregate risk score (0-100)
    severity_weights = {"high": 30, "medium": 15, "low": 5}
    risk_score = min(100, sum(severity_weights.get(i.get("severity", "low"), 5) for i in indicators))

    if risk_score >= 60:
        risk_level = "High"
    elif risk_score >= 30:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "indicators": indicators,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "scam_keywords": keywords,
    }


def get_risk_color(risk_level: str) -> str:
    """Return hex color for risk level badge."""
    colors = {"High": "#e74c3c", "Medium": "#f39c12", "Low": "#27ae60"}
    return colors.get(risk_level, "#95a5a6")
