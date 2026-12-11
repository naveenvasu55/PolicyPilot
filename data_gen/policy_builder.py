"""
PolicyBuilder: assembles full policies from TextFactory pieces.

Every policy follows the same 11-section layout that real corporate policies
use. A consistent layout matters for RAG later: headings like
"4. Policy Statements" become reliable split points and metadata.
"""

from __future__ import annotations

from datetime import date

from .config import GeneratorConfig
from .models import (
    FAQ, BulletList, Corpus, Domain, NumberedRule, NumberedSteps, Policy,
    Section, TableBlock, TextBlock,
)
from .text_factory import TextFactory
from .vocab import DOMAINS


class PolicyBuilder:
    def __init__(self, cfg: GeneratorConfig, tf: TextFactory) -> None:
        self.cfg = cfg
        self.tf = tf

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_corpus(self) -> Corpus:
        """Build every domain with its standard (randomly worded) policies."""
        corpus = Corpus(company_name=self.cfg.company_name)
        for code, spec in DOMAINS.items():
            domain = Domain(code=code, name=spec["name"])
            topics = spec["topics"][: self.cfg.policies_per_domain]
            for number, topic in enumerate(topics, start=1):
                domain.policies.append(
                    self.build_policy(code, topic, policy_id=f"{code}-{number:03d}")
                )
            corpus.domains.append(domain)
        return corpus

    def build_policy(
        self,
        domain_code: str,
        title: str,
        policy_id: str,
        version: str | None = None,
        status: str = "Current",
        effective_date: date | None = None,
        statements: list[str] | None = None,
        extra_sections: list[Section] | None = None,
    ) -> Policy:
        """
        Build one policy.

        Standard policies pass only domain/title/id and get random content.
        golden_cases.py passes `statements` and `extra_sections` to plant
        hand-written facts while keeping the same realistic layout.
        """
        tf = self.tf
        spec = DOMAINS[domain_code]

        # --- document control values (printed in the box under the title) ---
        version = version or f"{tf.rng.randint(1, 4)}.{tf.rng.randint(0, 3)}"
        effective_date = effective_date or tf.date_between(date(2022, 1, 1), date(2026, 10, 31))

        policy = Policy(
            policy_id=policy_id,
            title=title,
            domain_code=domain_code,
            version=version,
            status=status,
            effective_date=effective_date.isoformat(),
            owner=spec["owner"],
            approved_by=tf.person(),
        )

        # --- 1. Purpose ---
        sections = [Section("Purpose", [TextBlock(tf.purpose(domain_code, title, self.cfg.company_name))])]

        # --- 2. Scope ---
        sections.append(Section("Scope", [
            TextBlock("This policy applies to the following groups:"),
            BulletList(tf.scope_items()),
        ]))

        # --- 3. Definitions ---
        sections.append(Section("Definitions", [
            TableBlock("Key terms used in this policy", ["Term", "Definition"],
                       tf.definitions(domain_code), col_ratios=[0.28, 0.72]),
        ]))

        # --- 4. Policy Statements (the actual rules) ---
        # Planted policies put their hand-written rules first, then a few
        # random ones so they look like every other policy.
        rule_texts = list(statements or [])
        low, high = self.cfg.rules_per_policy
        if statements:
            low, high = 3, 5
        rule_texts += tf.rules(domain_code, low, high)
        sections.append(Section("Policy Statements", [NumberedRule(t) for t in rule_texts]))

        # --- 5. Procedures (two step-by-step procedures) ---
        objects = tf.rng.sample(spec["objects"], 2)
        sections.append(Section("Procedures", [
            TextBlock(tf.sentence(domain_code)),
            NumberedSteps(f"Procedure A: Request to {tf.pick(spec['actions'])} {objects[0]}",
                          tf.steps(domain_code)),
            NumberedSteps(f"Procedure B: Periodic review of {objects[1]}",
                          tf.steps(domain_code)),
        ]))

        # --- extra hand-written sections from golden_cases.py go here ---
        sections.extend(extra_sections or [])

        # --- Roles and Responsibilities ---
        sections.append(Section("Roles and Responsibilities", [
            TableBlock("Responsibility matrix", ["Role", "Responsibility"],
                       tf.responsibilities(domain_code), col_ratios=[0.3, 0.7]),
        ]))

        # --- Service levels (we also remember these rows as eval facts) ---
        sla_rows = tf.service_levels(domain_code)
        sections.append(Section("Service Levels and Timelines", [
            TextBlock("The following targets apply to activities under this policy."),
            TableBlock("Target turnaround times", ["Activity", "Target", "Escalate to"],
                       sla_rows, col_ratios=[0.45, 0.25, 0.3]),
        ]))
        for activity, target, escalate in sla_rows:
            policy.facts.append({"activity": activity, "target": target, "escalate_to": escalate})

        # --- Exceptions ---
        sections.append(Section("Exceptions", [
            TextBlock("Exceptions to this policy are only valid when approved in advance "
                      "and in writing. " + tf.paragraph(domain_code, 2, 3)),
        ]))

        # --- Compliance and Monitoring ---
        sections.append(Section("Compliance and Monitoring", [
            TextBlock(tf.paragraph(domain_code, 3, 4)),
        ]))

        # --- Frequently Asked Questions ---
        sections.append(Section("Frequently Asked Questions",
                                [FAQ(q, a) for q, a in tf.faqs(domain_code)]))

        # --- Revision History ---
        sections.append(Section("Revision History", [
            TableBlock("Document revisions", ["Version", "Date", "Author", "Summary of change"],
                       tf.revision_history(version, effective_date),
                       col_ratios=[0.12, 0.18, 0.25, 0.45]),
        ]))

        policy.sections = sections
        return policy
