"""
Step 2 of ingestion: group page elements into sections.

Why group by section instead of cutting every N characters?
    A blind character split can cut a rule in half, or put the end of
    "Leave Entitlements" and the start of "Roles and Responsibilities" in the
    same chunk. Policies already have clean boundaries (numbered sections),
    so we use them. Each section also learns WHICH policy it belongs to
    (ID, version), even when the section continues onto the next page.

    That is how the Netherlands footnote (page 34) stays attached to the
    "Leave Entitlements" rule (page 33): both are in section 6 of HR-013.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .loader import PART_TITLE, POLICY_TITLE, SECTION_TITLE, PageElement

log = logging.getLogger(__name__)


@dataclass
class SectionUnit:
    """One section of one policy (or a non-policy page such as a Part overview)."""
    unit_type: str          # "policy_section" | "part_overview" | "general"
    title: str              # section heading, e.g. "Leave Entitlements"
    domain: str = ""        # business area, e.g. "Human Resources"
    policy_id: str = ""
    policy_title: str = ""
    version: str = ""
    section_number: int = 0  # 0 = the document control box before section 1
    elements: list[PageElement] = field(default_factory=list)

    @property
    def page_start(self) -> int:
        return min(e.page for e in self.elements)

    @property
    def page_end(self) -> int:
        return max(e.page for e in self.elements)


def parse_sections(elements: list[PageElement]) -> list[SectionUnit]:
    """Walk the elements top to bottom, opening a new unit at every heading."""
    units: list[SectionUnit] = []
    current: SectionUnit | None = None
    domain = ""
    policy: dict[str, str] = {}

    def start(unit: SectionUnit) -> SectionUnit:
        units.append(unit)
        return unit

    for el in elements:
        if el.kind == "big_title":
            part = PART_TITLE.match(el.text)
            if part:
                # "Part 3: Travel and Expenses" -> new business area
                domain = part.group(1)
                current = start(SectionUnit("part_overview", el.text, domain=domain))
            else:
                # e.g. "About this Compendium"
                current = start(SectionUnit("general", el.text))
            policy = {}

        elif el.kind == "policy_title":
            # "HR-013 Parental Leave (v3.1)" -> remember the policy context
            m = POLICY_TITLE.match(el.text)
            policy = {"policy_id": m.group(1), "policy_title": m.group(2), "version": m.group(3)}
            # Everything before "1. Purpose" is the document control box
            current = start(SectionUnit("policy_section", "Document Control", domain=domain,
                                        section_number=0, **policy))

        elif el.kind == "section_title" and policy:
            m = SECTION_TITLE.match(el.text)
            current = start(SectionUnit("policy_section", m.group(2), domain=domain,
                                        section_number=int(m.group(1)), **policy))

        elif current is not None:
            # Normal text or table: belongs to whatever section is open
            current.elements.append(el)

    # Drop units that only had a heading and no body
    units = [u for u in units if u.elements]
    log.info("Parsed %d section units from %d policies",
             len(units), len({(u.policy_id, u.version) for u in units if u.policy_id}))
    return units


def load_manifest(manifest_path: Path) -> dict[tuple[str, str], dict]:
    """
    Read the document register written by data_gen. In a real company this
    would be an export from the document management system. Keyed by
    (policy_id, version) because one ID can have several versions.
    """
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {(p["policy_id"], p["version"]): p for p in data["policies"]}
