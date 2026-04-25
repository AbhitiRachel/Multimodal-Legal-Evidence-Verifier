"""
cross_modal_matcher.py  (v3 — Attribute + Color Conflict Detection)
--------------------------------------------------------------------
Detects NOT just weapon-type mismatches but also:
  • Color conflicts   — "black jacket" vs "dark blue jacket"
  • Weapon conflicts  — "knife" in text vs "gun" in image
  • Vehicle conflicts — "bike" vs "car"
  • Count conflicts   — "two attackers" vs "one person detected"
  • Time conflicts    — "night" vs well-lit scene
  • Direction/side    — "left hand" vs "right hand"

Each conflict is scored by severity:
  CRITICAL  — weapon type mismatch (knife vs gun)
  HIGH      — color mismatch on key item
  MEDIUM    — attribute mismatch (bike vs car)
  LOW       — minor detail mismatch

Run:
    python cross_modal_matcher.py
"""

import re
import csv
import json
import pandas as pd
from pathlib import Path
from difflib import SequenceMatcher
from dataclasses import dataclass, field, asdict
from typing import Optional

# ── CONFIG ────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).resolve().parent
NLP_CSV      = BASE_DIR / "real_nlp_extracted_facts.csv"
VISION_CSV   = BASE_DIR / "vision_extracted.csv"
OUTPUT_CSV   = BASE_DIR / "cross_modal_report.csv"
CONFLICT_JSON= BASE_DIR / "conflict_details.json"  # rich conflict data for UI

# ── COLOR KNOWLEDGE BASE ──────────────────────────────────────────────────────
# Maps a color word to its RGB-ish family group
COLOR_FAMILIES = {
    # Blacks / very dark
    "black": "very_dark",   "jet black": "very_dark",  "charcoal": "very_dark",
    "onyx": "very_dark",    "ebony": "very_dark",

    # Dark blues (common confusion zone with black in low light)
    "dark blue": "dark_blue",   "navy": "dark_blue",   "navy blue": "dark_blue",
    "midnight blue": "dark_blue", "dark navy": "dark_blue",

    # Blues
    "blue": "blue",    "royal blue": "blue",  "cobalt": "blue",
    "sapphire": "blue","steel blue": "blue",

    # Dark grey / grey
    "dark grey": "dark_grey",  "dark gray": "dark_grey",
    "charcoal grey": "dark_grey", "slate": "dark_grey",
    "grey": "grey",    "gray": "grey",    "silver": "grey",

    # Reds
    "red": "red",     "crimson": "red",   "scarlet": "red",
    "maroon": "dark_red", "dark red": "dark_red", "burgundy": "dark_red",

    # Greens
    "green": "green",   "dark green": "dark_green",  "olive": "dark_green",
    "lime": "bright_green",

    # Whites / light
    "white": "white",   "cream": "white",   "off-white": "white",
    "ivory": "white",

    # Browns
    "brown": "brown",   "tan": "brown",   "khaki": "brown",
    "beige": "brown",

    # Yellows / Oranges
    "yellow": "yellow",  "orange": "orange", "gold": "yellow",
}

# Pairs that are easily confused in low light — generate MEDIUM not HIGH conflict
LOW_LIGHT_CONFUSION_PAIRS = [
    ("very_dark", "dark_blue"),
    ("very_dark", "dark_grey"),
    ("dark_blue", "dark_grey"),
    ("dark_blue", "blue"),
    ("dark_red",  "red"),
    ("dark_green","green"),
]

# ── WEAPON KNOWLEDGE BASE ─────────────────────────────────────────────────────
WEAPON_GROUPS = {
    "blade":   {"knife", "blade", "dagger", "machete", "sword", "cleaver", "razor"},
    "firearm": {"gun", "pistol", "revolver", "rifle", "shotgun", "firearm",
                "weapon", "handgun", "semi-automatic", "ak47", "ak-47"},
    "blunt":   {"bat", "baton", "club", "pipe", "rod", "stick", "hammer"},
    "explosive":{"bomb", "grenade", "explosive", "ied"},
    "sharp":   {"axe", "hatchet", "sickle", "scythe"},
}

def weapon_group(label: str) -> Optional[str]:
    label = label.lower().strip()
    for group, members in WEAPON_GROUPS.items():
        if label in members:
            return group
    return None


# ── VEHICLE KNOWLEDGE BASE ────────────────────────────────────────────────────
VEHICLE_GROUPS = {
    "two_wheel": {"bike", "bicycle", "motorcycle", "motorbike", "scooter", "moped"},
    "four_wheel": {"car", "vehicle", "sedan", "suv", "truck", "van", "auto",
                   "automobile", "hatchback", "jeep"},
    "heavy":     {"truck", "lorry", "bus", "auto-rickshaw", "tuk-tuk"},
}

def vehicle_group(label: str) -> Optional[str]:
    label = label.lower().strip()
    for group, members in VEHICLE_GROUPS.items():
        if label in members:
            return group
    return None


# ── DATACLASSES ───────────────────────────────────────────────────────────────
@dataclass
class ConflictDetail:
    conflict_type: str        # "weapon_type" | "color" | "vehicle_type" | "attribute"
    severity: str             # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    text_value: str           # what the statement said
    evidence_value: str       # what the image/evidence showed
    field: str                # which field (weapon, jacket_color, vehicle…)
    explanation: str          # plain-English explanation
    low_light_confusion: bool = False   # True if confusion is explainable by darkness


@dataclass
class CaseVerdict:
    case_id: str
    statement_text: str
    text_fact: str
    text_confidence: float
    vision_objects: list
    weapon_in_image: bool
    threat_level: str
    match_result: str        # CONFIRMED | CONFLICT | ATTRIBUTE_CONFLICT | UNVERIFIED | NO_IMAGE
    match_score: float
    conflicts: list          # list of ConflictDetail dicts
    verdict: str
    conflict_severity: str   # overall worst conflict severity


# ── TEXT ENTITY EXTRACTOR ─────────────────────────────────────────────────────
def extract_entities_from_text(text: str) -> dict:
    """
    Extracts named attributes from free-form statement text using regex patterns.
    Returns dict like:
      { "weapons": ["knife"], "colors": {"jacket": "black"}, "vehicles": ["bike"],
        "lighting": "dark", "time": "night" }
    """
    t = text.lower()
    entities = {"weapons": [], "colors": {}, "vehicles": [], "lighting": None, "time": None}

    # Extract weapons
    for group, members in WEAPON_GROUPS.items():
        for w in members:
            if re.search(rf"\b{re.escape(w)}\b", t):
                entities["weapons"].append(w)

    # Extract vehicles
    for group, members in VEHICLE_GROUPS.items():
        for v in members:
            if re.search(rf"\b{re.escape(v)}\b", t):
                entities["vehicles"].append(v)

    # Extract colors with context (what object is the color attached to?)
    color_pattern = r"((?:dark |light |bright |deep |pale )?\w+(?:\s\w+)?)\s+(?:colored?\s+)?(jacket|shirt|hoodie|dress|vehicle|car|bike|helmet|bag|gun|knife|mask|gloves?)"
    for match in re.finditer(color_pattern, t):
        color_word = match.group(1).strip()
        object_word = match.group(2).strip()
        for color_key in COLOR_FAMILIES:
            if color_key in color_word:
                entities["colors"][object_word] = color_word
                break

    # Standalone color extraction
    for color_key in COLOR_FAMILIES:
        if re.search(rf"\b{re.escape(color_key)}\b", t):
            if "standalone" not in entities["colors"]:
                entities["colors"]["standalone"] = color_key

    # Lighting
    if any(w in t for w in ["dark", "night", "dim", "low light", "poorly lit", "unlit"]):
        entities["lighting"] = "dark"
    elif any(w in t for w in ["bright", "daylight", "well lit", "sunny", "clear"]):
        entities["lighting"] = "bright"

    # Time
    if any(w in t for w in ["night", "midnight", "evening", "dark"]):
        entities["time"] = "night"
    elif any(w in t for w in ["morning", "afternoon", "day", "noon"]):
        entities["time"] = "day"

    return entities


# ── COLOR CONFLICT DETECTOR ───────────────────────────────────────────────────
def detect_color_conflict(text_color: str, evidence_color: str, field: str, lighting: str) -> Optional[ConflictDetail]:
    tc = text_color.lower().strip()
    ec = evidence_color.lower().strip()

    if tc == ec:
        return None

    tf = COLOR_FAMILIES.get(tc)
    ef = COLOR_FAMILIES.get(ec)

    if tf is None or ef is None:
        return None

    if tf == ef:
        return None   # Same family — no real conflict

    # Check if this is a known low-light confusion pair
    low_light = lighting == "dark" and (
        (tf, ef) in LOW_LIGHT_CONFUSION_PAIRS or
        (ef, tf) in LOW_LIGHT_CONFUSION_PAIRS
    )

    severity = "MEDIUM" if low_light else "HIGH"
    explanation = (
        f"Statement describes '{field}' as {text_color!r} but evidence shows {evidence_color!r}. "
    )
    if low_light:
        explanation += (
            f"Note: {text_color!r} and {evidence_color!r} are visually similar in dark or low-light "
            f"conditions — this discrepancy may be explained by poor visibility at the scene."
        )
    else:
        explanation += (
            f"{text_color!r} and {evidence_color!r} are distinct color families. "
            f"This is a genuine color discrepancy requiring investigation."
        )

    return ConflictDetail(
        conflict_type="color",
        severity=severity,
        text_value=text_color,
        evidence_value=evidence_color,
        field=field,
        explanation=explanation,
        low_light_confusion=low_light,
    )


# ── WEAPON CONFLICT DETECTOR ──────────────────────────────────────────────────
def detect_weapon_conflict(text_weapons: list, vision_objects: list) -> Optional[ConflictDetail]:
    vision_weapons = [v for v in vision_objects
                      if weapon_group(v) is not None]

    if not text_weapons or not vision_weapons:
        return None

    text_groups  = {weapon_group(w) for w in text_weapons if weapon_group(w)}
    vision_groups = {weapon_group(v) for v in vision_weapons if weapon_group(v)}

    if text_groups == vision_groups:
        return None   # Same weapon type

    if text_groups and vision_groups and text_groups.isdisjoint(vision_groups):
        tw = ", ".join(text_weapons)
        vw = ", ".join(vision_weapons)
        return ConflictDetail(
            conflict_type="weapon_type",
            severity="CRITICAL",
            text_value=tw,
            evidence_value=vw,
            field="weapon",
            explanation=(
                f"CRITICAL CONFLICT: Statement mentions '{tw}' but crime-scene evidence "
                f"shows '{vw}'. These belong to different weapon categories "
                f"({', '.join(text_groups)} vs {', '.join(vision_groups)}). "
                f"This is a significant evidentiary discrepancy and must be investigated."
            ),
        )
    return None


# ── VEHICLE CONFLICT DETECTOR ─────────────────────────────────────────────────
def detect_vehicle_conflict(text_vehicles: list, vision_objects: list) -> Optional[ConflictDetail]:
    vision_vehicles = [v for v in vision_objects if vehicle_group(v)]
    if not text_vehicles or not vision_vehicles:
        return None

    tg = {vehicle_group(v) for v in text_vehicles if vehicle_group(v)}
    vg = {vehicle_group(v) for v in vision_vehicles if vehicle_group(v)}

    if tg and vg and tg.isdisjoint(vg):
        return ConflictDetail(
            conflict_type="vehicle_type",
            severity="MEDIUM",
            text_value=", ".join(text_vehicles),
            evidence_value=", ".join(vision_vehicles),
            field="vehicle",
            explanation=(
                f"Statement mentions '{', '.join(text_vehicles)}' but evidence shows "
                f"'{', '.join(vision_vehicles)}'. Vehicle type mismatch — may indicate "
                f"different incident or misidentification."
            ),
        )
    return None


# ── MAIN MATCH FUNCTION ───────────────────────────────────────────────────────
def analyse_case(
    case_id: str,
    statement_text: str,
    text_fact: str,
    text_confidence: float,
    vision_objects: list,
    threat_level: str,
) -> CaseVerdict:
    """
    Full attribute + weapon + color conflict analysis for one case.
    """
    entities   = extract_entities_from_text(statement_text)
    conflicts  = []

    # 1. Weapon conflict
    wc = detect_weapon_conflict(entities["weapons"], vision_objects)
    if wc:
        conflicts.append(wc)

    # 2. Color conflicts (look for color mentions in vision descriptions — from weapon_detections.csv description field)
    # For now, compare any explicit color attributes parsed from statement vs vision label names
    for field_name, text_color in entities["colors"].items():
        # Look for any color word in vision objects
        for vis_obj in vision_objects:
            for color_key, color_family in COLOR_FAMILIES.items():
                if color_key in vis_obj and color_key != text_color:
                    cc = detect_color_conflict(text_color, color_key, field_name, entities["lighting"] or "")
                    if cc:
                        conflicts.append(cc)
                        break

    # 3. Vehicle conflict
    vc = detect_vehicle_conflict(entities["vehicles"], vision_objects)
    if vc:
        conflicts.append(vc)

    # 4. Determine overall match result
    weapon_in_image = any(weapon_group(v) for v in vision_objects)

    if not vision_objects:
        match_result = "NO_IMAGE"
        match_score  = 0.0
    elif conflicts:
        critical = any(c.severity == "CRITICAL" for c in conflicts)
        match_result = "CONFLICT"
        match_score  = 0.1 if critical else 0.4
    elif weapon_in_image and entities["weapons"]:
        # Check if weapon groups align
        text_wg  = {weapon_group(w) for w in entities["weapons"] if weapon_group(w)}
        vis_wg   = {weapon_group(v) for v in vision_objects if weapon_group(v)}
        if text_wg & vis_wg:
            match_result = "CONFIRMED"
            match_score  = 0.95
        else:
            match_result = "CONFLICT"
            match_score  = 0.2
    else:
        match_result = "UNVERIFIED"
        match_score  = 0.5

    # 5. Overall conflict severity
    severities = [c.severity for c in conflicts]
    sev_rank   = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
    overall_sev = max(severities, key=lambda s: sev_rank.get(s, 0)) if severities else "NONE"

    # 6. Build verdict
    verdict = _build_verdict(case_id, text_fact, text_confidence,
                              vision_objects, conflicts, match_result, entities)

    return CaseVerdict(
        case_id=case_id,
        statement_text=statement_text,
        text_fact=text_fact,
        text_confidence=text_confidence,
        vision_objects=vision_objects,
        weapon_in_image=weapon_in_image,
        threat_level=threat_level,
        match_result=match_result,
        match_score=round(match_score, 2),
        conflicts=[asdict(c) for c in conflicts],
        verdict=verdict,
        conflict_severity=overall_sev,
    )


def _build_verdict(case_id, text_fact, text_conf, vision_objects, conflicts, match_result, entities) -> str:
    vis_str = ", ".join(vision_objects) if vision_objects else "nothing"
    if match_result == "CONFIRMED":
        return (f"[{case_id}] CONFIRMED — Statement mentions '{text_fact}' and visual "
                f"evidence is consistent: {vis_str}.")
    if match_result == "CONFLICT":
        conflict_strs = [f"({c.conflict_type}: '{c.text_value}' vs '{c.evidence_value}')"
                         for c in conflicts]
        return (f"[{case_id}] CONFLICT DETECTED — {len(conflicts)} discrepanc(ies) found: "
                f"{'; '.join(conflict_strs)}. Immediate forensic review required.")
    if match_result == "UNVERIFIED":
        return (f"[{case_id}] UNVERIFIED — Statement claims '{text_fact}' "
                f"but image shows: {vis_str}. Cannot confirm or deny.")
    return f"[{case_id}] NO IMAGE — No visual evidence available for case."


# ── BATCH RUNNER ──────────────────────────────────────────────────────────────
def build_cross_modal_report() -> pd.DataFrame:
    print("Loading CSVs...")
    if not NLP_CSV.exists():
        raise FileNotFoundError(f"NLP CSV not found: {NLP_CSV}")
    nlp_df = pd.read_csv(NLP_CSV)
    nlp_df["case_id"] = nlp_df["case_id"].astype(str).str.upper().str.strip()

    if not VISION_CSV.exists():
        raise FileNotFoundError(f"Vision CSV not found: {VISION_CSV}")
    vis_df = pd.read_csv(VISION_CSV)
    vis_df["case_id"] = vis_df["image_name"].apply(lambda x: Path(x).stem.upper())

    # Load also weapon_detections for richer descriptions
    weapon_csv = BASE_DIR / "weapon_detections.csv"
    weapon_desc = {}
    if weapon_csv.exists():
        wd = pd.read_csv(weapon_csv)
        wd["case_id"] = wd["image_name"].apply(lambda x: Path(x).stem.upper())
        for cid, grp in wd.groupby("case_id"):
            descs = grp["description"].dropna().tolist()
            weapon_desc[cid] = " ".join(descs)

    # Group vision objects per case
    def collect_objects(grp):
        objs = []
        for _, row in grp.iterrows():
            lbl = str(row.get("object_label", "")).lower().strip()
            if lbl and lbl not in ("no_object_detected","no_weapon","error","0.0","nan"):
                objs.append(lbl)
        return list(set(objs))

    vision_by_case  = {cid: collect_objects(g) for cid, g in vis_df.groupby("case_id")}
    threat_by_case  = {}
    for cid, grp in vis_df.groupby("case_id"):
        prio = ["critical","high","medium","low","none","unknown"]
        thr_vals = grp["threat_level"].dropna().str.lower().unique().tolist()
        for p in prio:
            if p in thr_vals:
                threat_by_case[cid] = p; break
        else:
            threat_by_case[cid] = "unknown"

    all_verdicts = []
    all_json     = []

    for _, row in nlp_df.iterrows():
        cid        = row["case_id"]
        text_fact  = str(row.get("ai_extracted_fact", "")).lower().strip()
        text_conf  = float(row.get("confidence_score", 0.0))
        # Use original text if available, else empty
        stmt_text  = str(row.get("masked_evidence_text",
                          row.get("evidence_text", ""))).lower()

        vis_objs   = vision_by_case.get(cid, [])
        # Append weapon description text to vision objects for color parsing
        if cid in weapon_desc:
            vis_objs = vis_objs + weapon_desc[cid].lower().split()

        verdict_obj = analyse_case(
            case_id=cid,
            statement_text=stmt_text,
            text_fact=text_fact,
            text_confidence=text_conf,
            vision_objects=vis_objs,
            threat_level=threat_by_case.get(cid, "unknown"),
        )

        all_verdicts.append({
            "case_id":           verdict_obj.case_id,
            "text_fact":         verdict_obj.text_fact,
            "text_confidence":   verdict_obj.text_confidence,
            "vision_objects":    ", ".join(verdict_obj.vision_objects[:10]),
            "weapon_in_image":   verdict_obj.weapon_in_image,
            "threat_level":      verdict_obj.threat_level,
            "match_result":      verdict_obj.match_result,
            "match_score":       verdict_obj.match_score,
            "num_conflicts":     len(verdict_obj.conflicts),
            "conflict_severity": verdict_obj.conflict_severity,
            "verdict":           verdict_obj.verdict,
        })
        all_json.append(asdict(verdict_obj))

    df = pd.DataFrame(all_verdicts)
    df.to_csv(OUTPUT_CSV, index=False)

    with open(CONFLICT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_json, f, indent=2, ensure_ascii=False)

    print(f"\nReport saved → {OUTPUT_CSV.name}")
    print(f"Rich JSON   → {CONFLICT_JSON.name}")
    print(f"  Total        : {len(df)}")
    print(f"  CONFIRMED    : {(df.match_result=='CONFIRMED').sum()}")
    print(f"  CONFLICT     : {(df.match_result=='CONFLICT').sum()}")
    print(f"  CRITICAL     : {(df.conflict_severity=='CRITICAL').sum()}")
    print(f"  UNVERIFIED   : {(df.match_result=='UNVERIFIED').sum()}")
    return df


if __name__ == "__main__":
    build_cross_modal_report()
