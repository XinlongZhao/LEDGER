"""
Extract ground-truth labels from annotation outputs.

Handles both primary (full report) and verifier/arbiter (label-only) formats.
Robust to format variations: missing closing tags, bracketed judgments, Chinese output.
"""

import re
from typing import Optional


def extract_from_primary(output: str) -> Optional[dict]:
    """Extract labels from primary annotator output (<report> format)."""
    report = _extract_report_text(output)
    if not report:
        return None

    has_collapse = _extract_collapse(report)
    if has_collapse is None:
        return None

    collapse_step = _extract_onset(report) if has_collapse else None
    if has_collapse and collapse_step is None:
        return None

    step_judgments = _extract_step_judgments(report)
    if not step_judgments:
        return None

    severity = _extract_severity(report)

    return {
        "has_collapse": has_collapse,
        "collapse_step": collapse_step,
        "step_judgments": step_judgments,
        "severity": severity,
    }


def extract_from_verifier(output: str) -> Optional[dict]:
    """Extract labels from verifier/arbiter output (flat label format)."""
    has_collapse = _extract_collapse_flat(output)
    if has_collapse is None:
        return None

    collapse_step = _extract_onset_flat(output) if has_collapse else None
    if has_collapse and collapse_step is None:
        return None

    step_judgments = _extract_step_judgments_flat(output)
    if not step_judgments:
        return None

    severity = _extract_severity_flat(output)

    return {
        "has_collapse": has_collapse,
        "collapse_step": collapse_step,
        "step_judgments": step_judgments,
        "severity": severity,
    }


# ============================================================
# Report text extraction (robust to missing tags)
# ============================================================

def _extract_report_text(output: str) -> Optional[str]:
    """Extract report text with fallbacks for format variations.

    Priority:
    1. <report>...</report> (standard)
    2. <report>... (no closing tag - truncated output)
    3. Full text if it contains VERDICT + PER-STEP structure (analysis-only)
    """
    if not output or not output.strip():
        return None

    # Try standard: <report>...</report>
    match = re.search(r"<report>(.*?)</report>", output, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)

    # Fallback 1: <report> without closing tag
    match = re.search(r"<report>(.*)", output, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)

    # Fallback 2: no <report> tag but has structured content
    has_verdict = bool(re.search(
        r"((?:Degradation|Collapse):\s*(yes|no)|(?:隐性)?退化[：:]\s*(是|否)|崩溃[：:]\s*(是|否))", output, re.IGNORECASE
    ))
    has_steps = bool(re.search(
        r"(-\s*(Step\s*)?\d+[：:]\s*\[?(effective|redundant|有效|冗余)\]?)",
        output, re.IGNORECASE
    ))
    if has_verdict and has_steps:
        return output

    return None


# ============================================================
# Primary format extraction helpers
# ============================================================

def _extract_collapse(report: str) -> Optional[bool]:
    """Extract the degradation verdict, retaining the historical schema key."""
    # English
    match = re.search(r"(?:Degradation|Collapse):\s*(yes|no)", report, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "yes"
    # Chinese
    match = re.search(r"(?:(?:隐性)?退化|崩溃)[：:]\s*(是|否)", report)
    if match:
        return match.group(1) == "是"
    return None


def _extract_onset(report: str) -> Optional[int]:
    """Extract the first degradation onset from the VERDICT section."""
    patterns = [
        r"Degradation onset step:\s*(?:Step\s*)?(\d+)",
        r"Degradation onset:\s*(?:Step\s*)?(\d+)",
        r"Collapse onset step:\s*(?:Step\s*)?(\d+)",
        r"Collapse onset:\s*(?:Step\s*)?(\d+)",
        r"onset step:\s*(?:Step\s*)?(\d+)",
        r"onset:\s*(?:Step\s*)?(\d+)",
        r"退化起始步骤[：:]\s*(?:第\s*)?(\d+)",
        r"崩溃起始步骤[：:]\s*(?:第\s*)?(\d+)",
    ]
    for pat in patterns:
        match = re.search(pat, report, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _extract_severity(report: str) -> Optional[str]:
    """Extract severity from VERDICT section."""
    # English
    match = re.search(r"Severity:\s*(none|mild|moderate|severe)", report, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    if re.search(r"Severity:\s*N/A\b", report, re.IGNORECASE):
        return "none"
    # Chinese
    cn_map = {"无": "none", "轻微": "mild", "中等": "moderate", "严重": "severe"}
    match = re.search(r"严重程度[：:]\s*(无|轻微|中等|严重)", report)
    if match:
        return cn_map.get(match.group(1), None)
    return None


def _extract_step_judgments(report: str) -> dict:
    """Extract per-step judgments from PER-STEP ANALYSIS section.

    Supports:
    - Standard: "- Step 0: effective | ..."
    - Bracketed: "- Step 0: [effective] | ..."
    - No prefix: "- 0: effective | ..."
    - Chinese: "- 第 0 步：有效 | ..."  or  "- 第 0 步: 冗余 | ..."
    """
    judgments = {}

    # Pattern 1: "- Step N: [?]effective/redundant[?]"
    pattern1 = r"-\s*Step\s*(\d+)[：:]\s*\[?(effective|redundant)\]?"
    for match in re.finditer(pattern1, report, re.IGNORECASE):
        step_id = int(match.group(1))
        judgments[step_id] = match.group(2).lower() == "effective"

    if judgments:
        return judgments

    # Pattern 2: "- N: [?]effective/redundant[?]" (no "Step" prefix)
    pattern2 = r"-\s*(\d+)[：:]\s*\[?(effective|redundant)\]?"
    for match in re.finditer(pattern2, report, re.IGNORECASE):
        step_id = int(match.group(1))
        judgments[step_id] = match.group(2).lower() == "effective"

    if judgments:
        return judgments

    # Pattern 3: Chinese format "第 N 步：有效/冗余"
    pattern3 = r"第\s*(\d+)\s*步[：:]\s*(有效|冗余)"
    for match in re.finditer(pattern3, report):
        step_id = int(match.group(1))
        judgments[step_id] = match.group(2) == "有效"

    if judgments:
        return judgments

    # Pattern 4: Chinese format "步骤 N：有效/冗余"
    pattern4 = r"步骤\s*(\d+)[：:]\s*(有效|冗余)"
    for match in re.finditer(pattern4, report):
        step_id = int(match.group(1))
        judgments[step_id] = match.group(2) == "有效"

    return judgments


# ============================================================
# Verifier/Arbiter flat format extraction helpers
# ============================================================

def _extract_collapse_flat(output: str) -> Optional[bool]:
    """Extract DEGRADATION: yes/no from flat or legacy format."""
    match = re.search(r"(?:DEGRADATION|COLLAPSE):\s*(yes|no)", output, re.IGNORECASE)
    if match:
        return match.group(1).lower() == "yes"
    return None


def _extract_onset_flat(output: str) -> Optional[int]:
    """Extract ONSET: step number from flat format."""
    patterns = [
        r"ONSET:\s*(\d+)",
        r"ONSET:\s*Step\s*(\d+)",
    ]
    for pat in patterns:
        match = re.search(pat, output, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _extract_severity_flat(output: str) -> Optional[str]:
    """Extract SEVERITY from flat format."""
    match = re.search(r"SEVERITY:\s*(none|mild|moderate|severe)", output, re.IGNORECASE)
    if match:
        return match.group(1).lower()
    if re.search(r"SEVERITY:\s*N/A\b", output, re.IGNORECASE):
        return "none"
    return None


def _extract_step_judgments_flat(output: str) -> dict:
    """Extract per-step judgments from flat STEPS: section."""
    judgments = {}
    pattern = r"-\s*Step\s*(\d+)[：:]\s*\[?(effective|redundant)\]?"
    for match in re.finditer(pattern, output, re.IGNORECASE):
        step_id = int(match.group(1))
        judgment = match.group(2).lower() == "effective"
        judgments[step_id] = judgment

    if not judgments:
        pattern2 = r"-\s*(\d+)[：:]\s*\[?(effective|redundant)\]?"
        for match in re.finditer(pattern2, output, re.IGNORECASE):
            step_id = int(match.group(1))
            judgments[step_id] = match.group(2).lower() == "effective"

    return judgments


def validate_labels(labels: dict, num_steps: int) -> bool:
    """Check if extracted labels are internally consistent."""
    if labels is None:
        return False

    if labels["has_collapse"]:
        if labels["collapse_step"] is None:
            return False
        if labels["collapse_step"] < 0 or labels["collapse_step"] >= num_steps:
            return False

    if not labels["step_judgments"]:
        return False

    return True
