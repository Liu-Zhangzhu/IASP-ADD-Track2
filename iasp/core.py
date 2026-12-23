import copy
import math
import re
import xml.etree.ElementTree as ET

FIELDS = ("Spectral", "Prosody", "Pronunciation", "Noise", "OtherAnomalies")


def dove(veri, pella, arena, anti):
    if not {veri, pella, arena, anti} <= {"real", "fake"}:
        raise ValueError("Expected lowercase real/fake labels")
    return pella if pella == arena == anti else veri


def parse(report):
    root = ET.fromstring("<report>" + report.strip() + "</report>")
    if [e.tag for e in root] != ["Evidence", "Decision"]:
        raise ValueError("Expected Evidence followed by Decision")
    evidence, decision = root
    if tuple(e.tag for e in evidence) != FIELDS or any(len(e) for e in evidence):
        raise ValueError("Invalid field structure")
    sections = [(e.text or "").strip() for e in evidence]
    label = (decision.text or "").strip()
    if not all(sections) or len(decision) or label not in ("Real", "Fake"):
        raise ValueError("Invalid text or decision")
    return sections, label


def candidates(base, donors):
    sections, label = parse(base)
    pool = [parse(x) for x in donors]
    for i, old in enumerate(sections):
        for new in sorted({s[i] for s, y in pool if y == label} - {old}):
            yield i, new


def edit(base, donors, score, threshold=0.0):
    """Request predicted gains only for substitutions of the same field."""
    best, chosen = threshold, None
    sections, _ = parse(base)
    for i, new in candidates(base, donors):
        gain = float(score(sections, i, new))
        if math.isfinite(gain) and gain > best:
            best, chosen = gain, (i, new)
    if chosen is None:
        return base
    root = ET.fromstring("<report>" + base + "</report>")
    i, new = chosen
    root[0][i].text = new
    return "".join(ET.tostring(e, encoding="unicode") for e in root)


def joint_score(rows):
    """Rows are (reference label, prediction, full-report BERTScore F1)."""
    groups = {"real": [], "fake": []}
    for truth, pred, similarity in rows:
        if pred not in groups or truth not in groups or not math.isfinite(similarity):
            raise ValueError("Invalid score row")
        groups[truth].append(similarity if truth == pred else 0.0)
    if not all(groups.values()):
        raise ValueError("Both reference classes are required")
    return 50 * sum(sum(v)/len(v) for v in groups.values())


def with_label(messages: list[dict], label: str) -> list[dict]:
    result = copy.deepcopy(messages)
    title = label.capitalize()
    result[-1]["content"] = (
        result[-1]["content"].rstrip()
        + f"\n\nReference decision for this audio: {title}.\n"
        + "Treat this decision as fixed. Generate all five evidence sections "
        + "consistently with it, and end with:\n"
        + f"<Decision>{title}</Decision>"
    )
    return result
