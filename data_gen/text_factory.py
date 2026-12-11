"""
TextFactory: makes realistic-sounding policy sentences, tables and FAQs.

How it works:
    1. A sentence template has blanks, e.g.
           "The {role} must {action} all {object} {timing}."
    2. We fill each blank with a random word from the banks in vocab.py.
    3. Repeat with many templates -> lots of varied, believable text.

    Everything uses ONE seeded random generator, so the same seed always
    produces the same text. That is what keeps golden_qa.json in sync with
    the PDF.
"""

from __future__ import annotations

import random
from datetime import date, timedelta

from faker import Faker

from .vocab import COMMON, DOMAINS, REVISION_SUMMARIES

# --- Sentence templates -----------------------------------------------------
# A blank written as {Object} (capital first letter) means "same word, but
# capitalised" so the sentence can start with it.
SENTENCE_TEMPLATES = [
    "The {role} must {action} all {object} {timing}.",
    "All {object} must be {state} before any further processing takes place.",
    "Where {condition}, the {role} shall {action} the affected {object} and record the outcome in {system}.",
    "{Object} must be reviewed {frequency} by the {role} to confirm they remain accurate and complete.",
    "Any exception to this requirement must be approved in writing by the {approver} and retained as part of the {evidence}.",
    "Failure to comply with this section may result in {consequence}.",
    "The {role} is accountable for ensuring that {object} are {state} at all times.",
    "{Evidence} relating to {object} must be stored in {system} and retained in line with the Records Retention policy.",
    "If {condition}, the matter must be escalated to the {approver} {timing}.",
    "Employees must not {action} {object} on behalf of another person without prior authorisation from the {approver}.",
    "The {approver} may request additional {evidence} before approving changes to {object}.",
    "Requests to {action} {object} must be submitted through {system} and acknowledged {timing}.",
    "Managers are expected to lead by example and to support their teams in keeping {object} {state}.",
    "Local procedures may add requirements but must never lower the standard set out in this policy.",
]

STEP_TEMPLATES = [
    "Submit the request in {system} and attach all required {evidence}.",
    "The {role} checks the request for completeness {timing}.",
    "If {condition}, return the request to the requester with written comments.",
    "The {approver} reviews the request and approves or rejects it.",
    "Once approved, the {role} must {action} the relevant {object}.",
    "Record the decision and retain the {evidence} in {system}.",
    "Notify the requester of the outcome {timing}.",
    "Close the request and update the central policy register.",
]

FAQ_TEMPLATES = [
    ("How often must {object} be reviewed?",
     "{Object} must be reviewed {frequency} by the {role}."),
    ("What happens if {object} are not {state}?",
     "The {role} must escalate the issue to the {approver}. Repeated failures may lead to {consequence}."),
    ("Where should {evidence} be stored?",
     "{Evidence} must be stored in {system} so that they are available for audit."),
    ("Who can approve an exception to this policy?",
     "Only the {approver} can approve an exception, and it must be documented in {system}."),
    ("Who should I contact if I am unsure how this policy applies to me?",
     "Speak to your line manager first. If the question is still open, contact the {role}."),
]

DEFINITION_TEMPLATES = [
    "Any {object} created, received or maintained by the company in the course of {domain} activities.",
    "An item that falls within the scope of this policy and must be {state} before it is used.",
    "A record that the {role} is responsible for maintaining in {system}.",
]

SCOPE_ITEMS = [
    "All permanent and fixed-term employees of the company",
    "Contractors, agency workers and temporary staff",
    "Third parties acting on behalf of the company",
    "All subsidiaries and regional offices, unless a local addendum applies",
    "Interns and graduate trainees",
    "Members of the Board when acting in an executive capacity",
]


def _cap(text: str) -> str:
    """Capitalise only the first letter: 'line manager' -> 'Line manager'."""
    return text[:1].upper() + text[1:] if text else text


class TextFactory:
    """Generates text for one domain at a time, using a shared seeded RNG."""

    def __init__(self, seed: int) -> None:
        # One random generator for the whole run -> reproducible output.
        self.rng = random.Random(seed)
        # Faker makes realistic person names. Seed it too.
        self.fake = Faker("en_GB")
        self.fake.seed_instance(seed)

    # ----- basic helpers ---------------------------------------------------

    def pick(self, items: list):
        """Pick one random item."""
        return self.rng.choice(items)

    def person(self) -> str:
        """A realistic fake person name, e.g. 'Olivia Hughes'."""
        return f"{self.fake.first_name()} {self.fake.last_name()}"

    def date_between(self, start: date, end: date) -> date:
        """Random date in [start, end]."""
        return start + timedelta(days=self.rng.randint(0, (end - start).days))

    def _slots(self, domain_code: str) -> dict[str, str]:
        """
        Pick one random word for every blank a template might use, for the
        given domain. Also adds capitalised versions ({Object}, {Role} ...).
        """
        d = DOMAINS[domain_code]
        slots = {
            "role": self.pick(d["roles"]),
            "approver": self.pick(d["approvers"]),
            "object": self.pick(d["objects"]),
            "action": self.pick(d["actions"]),
            "state": self.pick(d["states"]),
            "domain": d["name"].lower(),
            **{key: self.pick(values) for key, values in COMMON.items()},
        }
        slots.update({_cap(k): _cap(v) for k, v in list(slots.items())})
        return slots

    def fill(self, template: str, domain_code: str) -> str:
        """Fill one template with random domain words."""
        return template.format(**self._slots(domain_code))

    # ----- text building blocks -------------------------------------------

    def sentence(self, domain_code: str) -> str:
        return self.fill(self.pick(SENTENCE_TEMPLATES), domain_code)

    def paragraph(self, domain_code: str, min_s: int = 3, max_s: int = 5) -> str:
        """Several sentences joined together, without repeating a template."""
        count = self.rng.randint(min_s, max_s)
        templates = self.rng.sample(SENTENCE_TEMPLATES, count)
        return " ".join(self.fill(t, domain_code) for t in templates)

    def purpose(self, domain_code: str, topic: str, company: str) -> str:
        """Opening 'Purpose' paragraph of a policy."""
        intro = (
            f"This policy sets out the requirements for {topic.lower()} at {company}. "
            f"It defines the minimum standards that apply across all locations and explains "
            f"who is responsible for each part of the process. "
        )
        return intro + self.paragraph(domain_code, 2, 3)

    def scope_items(self) -> list[str]:
        return self.rng.sample(SCOPE_ITEMS, self.rng.randint(3, 5))

    def rules(self, domain_code: str, low: int, high: int) -> list[str]:
        """Numbered policy rules, each 2-3 sentences long."""
        return [self.paragraph(domain_code, 2, 3) for _ in range(self.rng.randint(low, high))]

    def steps(self, domain_code: str) -> list[str]:
        """
        Procedure steps. We sample a subset of the templates but keep their
        original order, so the procedure still makes logical sense.
        """
        idx = sorted(self.rng.sample(range(len(STEP_TEMPLATES)), self.rng.randint(5, 8)))
        return [self.fill(STEP_TEMPLATES[i], domain_code) for i in idx]

    def faqs(self, domain_code: str, count: int = 4) -> list[tuple[str, str]]:
        """Question/answer pairs. Same slot values for Q and A so they match."""
        out = []
        for q_tpl, a_tpl in self.rng.sample(FAQ_TEMPLATES, count):
            slots = self._slots(domain_code)
            out.append((q_tpl.format(**slots), a_tpl.format(**slots)))
        return out

    # ----- tables ----------------------------------------------------------

    def definitions(self, domain_code: str) -> list[list[str]]:
        """Rows for a 'Term | Definition' table."""
        d = DOMAINS[domain_code]
        terms = self.rng.sample(d["objects"], 3) + self.rng.sample(d["roles"], 2)
        rows = []
        for term in terms:
            if term in d["roles"]:
                definition = (f"The person responsible for carrying out the activities "
                              f"assigned to the {term} in this policy.")
            else:
                definition = self.fill(self.pick(DEFINITION_TEMPLATES), domain_code)
            rows.append([term.title(), definition])
        return rows

    def responsibilities(self, domain_code: str) -> list[list[str]]:
        """Rows for a 'Role | Responsibility' table."""
        d = DOMAINS[domain_code]
        rows = [[d["owner"], "Owns this policy, approves changes and reports on compliance."]]
        for role in self.rng.sample(d["roles"], 3):
            rows.append([_cap(role), self.sentence(domain_code)])
        rows.append(["All employees",
                     "Read, understand and follow this policy, and report suspected breaches."])
        return rows

    def service_levels(self, domain_code: str) -> list[list[str]]:
        """
        Rows for a 'Activity | Target | Escalate to' table. Each activity is
        unique within the table, so a question about it has one clear answer.
        """
        d = DOMAINS[domain_code]
        pairs = [(a, o) for a in d["actions"] for o in d["objects"]]
        rows = []
        for action, obj in self.rng.sample(pairs, self.rng.randint(4, 6)):
            target = self.pick(["1 business day", "2 business days", "3 business days",
                                "5 business days", "10 business days", "24 hours",
                                "48 hours", "end of the calendar month"])
            rows.append([f"{_cap(action)} {obj}", target, self.pick(d["approvers"])])
        return rows

    def revision_history(self, current_version: str, effective: date) -> list[list[str]]:
        """
        Rows for a 'Version | Date | Author | Summary' table, ending at the
        current version and effective date (oldest first).
        """
        major = int(current_version.split(".")[0])
        versions = [f"{v}.0" for v in range(1, major + 1)]
        if current_version not in versions:
            versions.append(current_version)
        rows = []
        when = effective
        for i, version in enumerate(reversed(versions)):
            summary = "Initial release" if version == "1.0" else self.pick(REVISION_SUMMARIES[1:])
            rows.append([version, when.isoformat(), self.person(), summary])
            when -= timedelta(days=self.rng.randint(300, 500))
        return list(reversed(rows))
