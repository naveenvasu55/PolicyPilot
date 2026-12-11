"""
Planted "hard cases" + their golden (known-correct) answers.

Why this file matters for the project:
    A RAG demo that only answers easy questions proves nothing. Here we hide
    the kinds of traps real company documents have, and we record the right
    answer for each one. Later, LangSmith runs our RAG app against these
    questions and scores it, so we can say in an interview
    "faithfulness went from X% to Y%" with real numbers.

Traps planted:
    1. version_conflict         - Password policy v2.0 (superseded) AND v3.0 (current)
    2. table_lookup             - Flight class depends on grade x flight length
    3. table_lookup             - Purchase approval matrix by amount
    4. footnote                 - Country exception hidden in a footnote
    5. cross_document_conflict  - A Finance circular overrides a Travel policy
    6. multi_hop                - Breach reporting chain (24h, then 72h)
    7. unanswerable             - Questions the documents do NOT answer
    8. simple_fact              - Auto-made from the service-level tables
"""

from __future__ import annotations

from datetime import date

from .models import (
    BulletList, Corpus, Footnote, GoldenQA, Section, TableBlock, TextBlock,
)
from .policy_builder import PolicyBuilder


class GoldenCasePlanter:
    def __init__(self, corpus: Corpus, builder: PolicyBuilder) -> None:
        self.corpus = corpus
        self.builder = builder
        self.golden: list[GoldenQA] = []

    # ------------------------------------------------------------------
    def plant_all(self, table_fact_questions: int) -> list[GoldenQA]:
        """Insert every planted policy into the corpus and return the Q&A list."""
        self._password_versions()
        self._travel_class_table()
        self._purchase_approval_matrix()
        self._parental_leave_footnote()
        self._daily_allowance_conflict()
        self._breach_reporting_chain()
        self._unanswerable_questions()
        self._table_fact_questions(table_fact_questions)
        self._paraphrased_questions()   # last, so it doesn't change the random sequence
        return self.golden

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _add_qa(self, question, answer, category, sources, answerable=True) -> None:
        qa_id = f"Q{len(self.golden) + 1:03d}"
        self.golden.append(GoldenQA(qa_id, question, answer, category, sources, answerable))

    def _insert(self, domain_code: str, position: int, policy) -> None:
        """Put a planted policy at a chosen position inside its domain."""
        policies = self.corpus.domain(domain_code).policies
        policies.insert(min(position, len(policies)), policy)

    # ------------------------------------------------------------------
    # 1. Two versions of the same policy, far apart in the document
    # ------------------------------------------------------------------
    def _password_versions(self) -> None:
        title = "Password and Authentication Standard"
        v2 = self.builder.build_policy(
            "ITS", title, "ITS-013", version="2.0", status="Superseded",
            effective_date=date(2023, 1, 1),
            statements=[
                "Passwords for all user accounts must contain a minimum of 10 characters, "
                "including at least one uppercase letter, one number and one special character.",
                "Users must change their password every 90 days. The system prompts users "
                "14 days before the password expires.",
                "Accounts are locked after 5 consecutive failed login attempts and unlock "
                "automatically after 30 minutes.",
                "Multi-factor authentication is recommended but not mandatory for internal systems.",
                "Passwords must not be reused within the last 6 password changes.",
            ],
        )
        v3 = self.builder.build_policy(
            "ITS", title, "ITS-013", version="3.0", status="Current",
            effective_date=date(2025, 7, 1),
            statements=[
                "This version supersedes ITS-013 version 2.0 in full.",
                "Passwords for all user accounts must contain a minimum of 14 characters. "
                "Passphrases made of several unrelated words are encouraged, and character "
                "complexity rules are no longer enforced.",
                "Periodic password rotation is no longer required. A password must be changed "
                "immediately if there is any evidence or suspicion that it has been compromised.",
                "Accounts are locked after 8 consecutive failed login attempts. Users unlock their "
                "account through the HelixDesk self-service portal after identity verification.",
                "Multi-factor authentication is mandatory for remote access, email and all "
                "administrator accounts.",
                "New passwords are checked automatically against a list of known breached passwords.",
            ],
        )
        self._insert("ITS", 1, v2)   # early in the IT Security part
        self._insert("ITS", 10, v3)  # much later in the same part

        src = ["ITS-013"]
        self._add_qa("What is the minimum password length?",
                     "14 characters under ITS-013 v3.0 (current, effective 2025-07-01). "
                     "The 10-character rule belongs to v2.0, which is superseded.",
                     "version_conflict", src)
        self._add_qa("How often do I have to change my password?",
                     "No periodic rotation is required under ITS-013 v3.0. Change it immediately "
                     "if compromise is suspected. The 90-day rule in v2.0 is superseded.",
                     "version_conflict", src)
        self._add_qa("How many failed login attempts lock an account?",
                     "8 consecutive failed attempts (ITS-013 v3.0). v2.0 said 5 but is superseded.",
                     "version_conflict", src)
        self._add_qa("Is multi-factor authentication mandatory?",
                     "Yes, for remote access, email and all administrator accounts (ITS-013 v3.0).",
                     "version_conflict", src)

    # ------------------------------------------------------------------
    # 2. Answer only exists inside a 2-D table
    # ------------------------------------------------------------------
    def _travel_class_table(self) -> None:
        table = TableBlock(
            "Permitted class of air travel",
            ["Employee grade", "Flight up to 6 hours", "Flight 6 to 10 hours", "Flight over 10 hours"],
            [
                ["G1 to G3", "Economy", "Economy", "Premium Economy"],
                ["G4 to G5", "Economy", "Premium Economy", "Premium Economy"],
                ["G6 to G7", "Economy", "Premium Economy", "Business"],
                ["Executive (E1 to E3)", "Premium Economy", "Business", "Business"],
            ],
            col_ratios=[0.28, 0.24, 0.24, 0.24],
        )
        policy = self.builder.build_policy(
            "TRV", "Air Travel and Class of Service", "TRV-013", version="4.0",
            effective_date=date(2025, 4, 1),
            statements=[
                "All flights must be booked through the Travel Desk at least 14 days before departure "
                "unless the travel is urgent and approved by the Department Head.",
                "Flight duration means the scheduled duration of the longest single flight segment, "
                "not the total journey time including connections and layovers.",
                "Employees may pay personally to upgrade to a higher class, but the company will only "
                "reimburse the permitted class shown in the class of service table.",
            ],
            extra_sections=[Section("Class of Service", [
                TextBlock("The permitted class depends on the employee grade and the flight duration."),
                table,
            ])],
        )
        self._insert("TRV", 0, policy)

        src = ["TRV-013"]
        self._add_qa("Can a G5 employee fly business class on a 12-hour flight?",
                     "No. G4 to G5 employees may book Premium Economy for flights over 10 hours.",
                     "table_lookup", src)
        self._add_qa("What class can a G6 employee book for an 8-hour flight?",
                     "Premium Economy (G6 to G7, flight 6 to 10 hours).", "table_lookup", src)
        self._add_qa("I have two 5-hour flights with a layover, 11 hours in total. As a G7, can I fly business?",
                     "No. Duration is the longest single segment (5 hours), so the class is Economy.",
                     "table_lookup", src)

    # ------------------------------------------------------------------
    # 3. Approval matrix with money thresholds
    # ------------------------------------------------------------------
    def _purchase_approval_matrix(self) -> None:
        table = TableBlock(
            "Purchase approval authority (USD, excluding tax)",
            ["Purchase value", "Approver", "Quotes required"],
            [
                ["Up to 5,000", "Line Manager", "1"],
                ["5,000.01 to 25,000", "Department Head", "2"],
                ["25,000.01 to 100,000", "Finance Director", "3"],
                ["100,000.01 to 500,000", "Chief Financial Officer", "Formal tender"],
                ["Over 500,000", "Chief Executive Officer and Board Audit Committee", "Formal tender"],
            ],
            col_ratios=[0.3, 0.45, 0.25],
        )
        policy = self.builder.build_policy(
            "PRC", "Purchase Approval Authority Matrix", "PRC-013", version="2.2",
            effective_date=date(2024, 9, 1),
            statements=[
                "Every purchase must be approved according to the approval authority matrix "
                "before a purchase order is issued.",
                "Splitting a purchase into smaller orders to avoid a higher approval level is "
                "prohibited and will be treated as a disciplinary matter.",
            ],
            extra_sections=[Section("Approval Authority Matrix", [table])],
        )
        self._insert("PRC", 3, policy)

        src = ["PRC-013"]
        self._add_qa("Who approves a purchase of $50,000 and how many quotes are needed?",
                     "The Finance Director, with 3 quotes.", "table_lookup", src)
        self._add_qa("What is needed for a $300,000 purchase?",
                     "Approval by the Chief Financial Officer and a formal tender.", "table_lookup", src)
        self._add_qa("Can I split a $40,000 order into two $20,000 orders?",
                     "No. Splitting purchases to avoid a higher approval level is prohibited and "
                     "treated as a disciplinary matter.", "table_lookup", src)

    # ------------------------------------------------------------------
    # 4. The exception lives only in a footnote
    # ------------------------------------------------------------------
    def _parental_leave_footnote(self) -> None:
        policy = self.builder.build_policy(
            "HR", "Parental Leave", "HR-013", version="3.1",
            effective_date=date(2025, 1, 1),
            statements=[
                "Employees become eligible for paid parental leave after 6 months of continuous service.",
                "Parental leave must be requested through the PeopleHub HR portal at least 8 weeks "
                "before the expected start date, except in emergencies.",
            ],
            extra_sections=[Section("Leave Entitlements", [
                TextBlock("The primary caregiver is entitled to 16 weeks of parental leave at full pay. "
                          "The secondary caregiver is entitled to 4 weeks at full pay.",
                          footnote_marker="1"),
                Footnote("1", "Employees employed by the Netherlands entity, Halcyon Freight B.V., "
                              "receive 20 weeks of primary caregiver leave at full pay to align with the "
                              "local collective labour agreement."),
            ])],
        )
        self._insert("HR", 6, policy)

        src = ["HR-013"]
        self._add_qa("How many weeks of paid leave does a primary caregiver get?",
                     "16 weeks at full pay (20 weeks for employees of the Netherlands entity).",
                     "footnote", src)
        self._add_qa("I work for Halcyon Freight B.V. in the Netherlands. How long is my primary caregiver leave?",
                     "20 weeks at full pay (footnote 1 of HR-013).", "footnote", src)
        self._add_qa("When do I become eligible for parental leave?",
                     "After 6 months of continuous service.", "footnote", src)

    # ------------------------------------------------------------------
    # 5. A later document in ANOTHER part overrides an older one
    # ------------------------------------------------------------------
    def _daily_allowance_conflict(self) -> None:
        old = self.builder.build_policy(
            "TRV", "Meals and Daily Allowances", "TRV-014", version="1.3",
            effective_date=date(2024, 3, 1),
            statements=[
                "Employees travelling on business receive a daily meal allowance of USD 75 for "
                "domestic travel and USD 95 for international travel.",
                "The daily meal allowance is not paid when meals are provided by the host, the "
                "conference organiser or the airline on long-haul flights.",
            ],
        )
        new = self.builder.build_policy(
            "FIN", "Finance Circular FC-2025-07: Revised Daily Allowance Rates", "FIN-013",
            version="1.0", effective_date=date(2026, 1, 1),
            statements=[
                "With effect from 1 January 2026, the daily meal allowance is USD 85 for domestic "
                "travel and USD 110 for international travel.",
                "These rates supersede the rates in TRV-014 Meals and Daily Allowances, Section 4. "
                "All other parts of TRV-014 remain in force.",
            ],
        )
        self._insert("TRV", 7, old)
        self._insert("FIN", 4, new)

        src = ["TRV-014", "FIN-013"]
        self._add_qa("What is the daily meal allowance for domestic business travel?",
                     "USD 85 from 1 January 2026 (FIN-013). The USD 75 rate in TRV-014 is superseded.",
                     "cross_document_conflict", src)
        self._add_qa("What is the international daily meal allowance?",
                     "USD 110 from 1 January 2026 (FIN-013), replacing USD 95 in TRV-014.",
                     "cross_document_conflict", src)
        self._add_qa("Do I get the meal allowance if the conference provides lunch and dinner?",
                     "No. The allowance is not paid when meals are provided (TRV-014, still in force).",
                     "cross_document_conflict", src)

    # ------------------------------------------------------------------
    # 6. Answer needs two linked facts
    # ------------------------------------------------------------------
    def _breach_reporting_chain(self) -> None:
        policy = self.builder.build_policy(
            "DPR", "Personal Data Breach Response", "DPR-013", version="2.0",
            effective_date=date(2025, 5, 15),
            statements=[
                "Any employee who discovers or suspects a personal data breach must report it to the "
                "Data Protection Officer within 24 hours of discovery using the privacy form in the "
                "HelixDesk service portal.",
                "The Data Protection Officer assesses the breach and, where required by law, notifies "
                "the relevant supervisory authority within 72 hours of the company becoming aware of it.",
                "Affected individuals are informed without undue delay when the breach is likely to "
                "result in a high risk to their rights and freedoms.",
            ],
            extra_sections=[Section("What Counts as a Breach", [
                BulletList([
                    "Sending personal data to the wrong recipient",
                    "Loss or theft of an unencrypted device holding personal data",
                    "Unauthorised access to a system containing customer or employee records",
                    "Accidental deletion of personal data without a backup",
                ]),
            ])],
        )
        self._insert("DPR", 2, policy)

        self._add_qa("I found a personal data breach on Monday at 9am. Who do I tell, by when, and what is the regulator deadline?",
                     "Report to the Data Protection Officer within 24 hours (by Tuesday 9am) via the "
                     "HelixDesk privacy form. The DPO notifies the supervisory authority within 72 hours "
                     "of the company becoming aware, where required.", "multi_hop", ["DPR-013"])

    # ------------------------------------------------------------------
    # 7. Questions the documents do NOT answer -> the app must say so
    # ------------------------------------------------------------------
    def _unanswerable_questions(self) -> None:
        for q in [
            "Does the company provide pet insurance?",
            "Are interns eligible for stock options?",
            "What is the office Wi-Fi password?",
            "What is the company's revenue target for 2027?",
            "What are the opening hours of the on-site gym?",
        ]:
            self._add_qa(q, "Not covered in the policy documents.", "unanswerable", [], answerable=False)

    # ------------------------------------------------------------------
    # 9. Same facts, asked the way real employees ask: different words.
    #    Keyword search struggles here; vector search should not.
    # ------------------------------------------------------------------
    def _paraphrased_questions(self) -> None:
        for question, answer, sources in [
            ("My baby is due in spring. How much paid time off can I take as the main carer?",
             "16 weeks at full pay as primary caregiver (20 weeks for the Netherlands entity).", ["HR-013"]),
            ("How long does my login secret have to be these days?",
             "At least 14 characters (ITS-013 v3.0).", ["ITS-013"]),
            ("Am I allowed to sit up front in the expensive seats on a long-haul trip if I'm grade 5?",
             "No. G4 to G5 get Premium Economy on flights over 10 hours.", ["TRV-013"]),
            ("How much can I claim for food per day when I travel within the country?",
             "USD 85 per day from 1 January 2026 (FIN-013 replaced the USD 75 in TRV-014).",
             ["TRV-014", "FIN-013"]),
            ("Whose sign-off do I need to buy equipment worth fifty thousand dollars?",
             "The Finance Director, with 3 quotes.", ["PRC-013"]),
            ("I accidentally emailed a customer list to the wrong person. What do I do?",
             "Report it to the Data Protection Officer within 24 hours via the HelixDesk privacy form.",
             ["DPR-013"]),
            ("I typed my password wrong a few times and now I can't get in. How many tries do I get?",
             "8 failed attempts before lockout (ITS-013 v3.0); unlock via HelixDesk self-service.",
             ["ITS-013"]),
            ("Is it OK to break a big order into a few smaller ones so my manager can approve it?",
             "No. Splitting purchases to avoid a higher approval level is prohibited.", ["PRC-013"]),
        ]:
            self._add_qa(question, answer, "paraphrase", sources)

    # ------------------------------------------------------------------
    # 8. Simple facts picked from random service-level tables
    # ------------------------------------------------------------------
    def _table_fact_questions(self, count: int) -> None:
        rng = self.builder.tf.rng
        candidates = [(p, f) for p in self.corpus.all_policies() for f in p.facts]
        for policy, fact in rng.sample(candidates, min(count, len(candidates))):
            self._add_qa(
                f"According to {policy.policy_id} {policy.title}, what is the target time for "
                f"'{fact['activity'].lower()}', and who is it escalated to?",
                f"{fact['target']}, escalating to the {fact['escalate_to']}.",
                "simple_fact", [policy.policy_id],
            )
