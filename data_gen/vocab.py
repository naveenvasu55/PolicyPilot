"""
Word banks used by the text generator.

How it works:
    Real policy documents reuse the same vocabulary over and over: roles,
    systems, deadlines, consequences. We store that vocabulary here, and
    text_factory.py mixes it into sentence templates. The result is hundreds
    of pages that read like real policy text without being copy-paste.

IMPORTANT RULE:
    Do NOT add the "planted" topics to these banks: passwords, per diem /
    daily allowances, parental leave, purchase approval limits, flight class,
    data breach notification. Those facts are written by hand in
    golden_cases.py. If random text also mentioned them, it could contradict
    the known correct answers and break the evaluation.
"""

# Fictional internal systems (never use real product names in a fake company).
COMMON = {
    "timing": [
        "within 5 business days", "within 10 business days", "within 48 hours",
        "before the end of each month", "before the end of each quarter",
        "prior to go-live", "at the time of the request",
        "no later than the next working day",
    ],
    "frequency": [
        "at least annually", "every six months", "quarterly", "monthly",
        "at least once per financial year", "whenever there is a material change",
    ],
    "consequence": [
        "disciplinary action up to and including termination of employment",
        "suspension of system access", "a formal written warning",
        "escalation to the Internal Audit function",
        "withdrawal of delegated authority",
        "recovery of any costs incurred by the company",
    ],
    "condition": [
        "a deviation from this policy is identified",
        "information is incomplete or inconsistent",
        "a third party is involved",
        "the request is time-critical",
        "local law imposes stricter requirements",
        "the activity spans more than one business unit",
    ],
    "system": [
        "the PeopleHub HR portal", "the HelixDesk service portal",
        "the SpendWise expense system", "the Atlas ERP system",
        "the central policy register", "the Compliance Vault repository",
    ],
    "evidence": [
        "approval records", "supporting documentation", "audit trail entries",
        "signed checklists", "meeting minutes", "exception forms",
    ],
}

# One entry per business area. Each becomes a "Part" of the compendium.
# topics  -> policy titles (12 per domain)
# roles / approvers / objects / actions / states -> slots for the templates
DOMAINS = {
    "HR": {
        "name": "Human Resources",
        "owner": "Chief People Officer",
        "topics": [
            "Recruitment and Selection", "Employee Onboarding", "Probation Period",
            "Performance Management", "Learning and Development",
            "Flexible and Remote Work", "Code of Conduct", "Grievance Handling",
            "Disciplinary Procedure", "Annual Leave", "Employee Referral Programme",
            "Offboarding and Exit",
        ],
        "roles": ["HR Business Partner", "line manager", "Talent Acquisition Lead",
                  "HR Operations Analyst", "People Systems Administrator"],
        "approvers": ["Head of HR Operations", "Chief People Officer", "Regional HR Director"],
        "objects": ["employment contracts", "job requisitions", "performance reviews",
                    "training records", "personnel files", "offer letters",
                    "probation assessments"],
        "actions": ["review", "approve", "update", "verify", "archive", "document"],
        "states": ["signed by both parties", "complete and accurate", "approved",
                   "stored securely", "kept up to date"],
    },
    "ITS": {
        "name": "Information Security",
        "owner": "Chief Information Security Officer",
        "topics": [
            "Acceptable Use of IT Assets", "Endpoint Protection", "Network Access Control",
            "Patch Management", "Vulnerability Management", "Security Incident Response",
            "Backup and Recovery", "Encryption Standard", "Privileged Access Management",
            "Secure Software Development", "Cloud Security", "Removable Media",
        ],
        "roles": ["Security Operations Analyst", "system owner", "IT Service Desk agent",
                  "Infrastructure Engineer", "application owner"],
        "approvers": ["Head of IT Security", "Chief Information Security Officer",
                      "Change Advisory Board"],
        "objects": ["laptops", "servers", "firewall rules", "VPN profiles",
                    "security patches", "backup snapshots", "encryption keys",
                    "audit logs"],
        "actions": ["review", "inspect", "update", "verify", "decommission", "document"],
        "states": ["encrypted", "patched to the latest approved baseline",
                   "registered in the asset inventory", "monitored", "approved"],
    },
    "TRV": {
        "name": "Travel and Expenses",
        "owner": "Head of Corporate Services",
        "topics": [
            "Business Travel Booking", "Hotel Accommodation", "Ground Transportation",
            "Corporate Card Usage", "Travel Insurance", "Visa and Immigration Support",
            "Client Entertainment", "Mileage Reimbursement", "Travel Safety and Security",
            "Conference Attendance", "Expense Report Submission", "Travel Advances",
        ],
        "roles": ["traveller", "Travel Desk coordinator", "line manager",
                  "Expense Audit Analyst", "cardholder"],
        "approvers": ["Head of Corporate Services", "Finance Business Partner",
                      "Department Head"],
        "objects": ["hotel bookings", "corporate card statements", "receipts",
                    "itineraries", "rental car agreements", "travel requests",
                    "mileage logs"],
        "actions": ["review", "approve", "submit", "reconcile", "verify", "cancel"],
        "states": ["supported by itemised receipts", "approved in advance",
                   "reconciled", "booked through the Travel Desk", "complete"],
    },
    "PRC": {
        "name": "Procurement",
        "owner": "Chief Procurement Officer",
        "topics": [
            "Vendor Onboarding", "Competitive Bidding", "Contract Management",
            "Purchase Requisitions", "Supplier Performance Review",
            "Sole Source Justification", "Conflict of Interest in Purchasing",
            "Sustainable Sourcing", "Inventory Purchasing", "IT Procurement",
            "Purchase Order Changes", "Supplier Payment Terms",
        ],
        "roles": ["Category Manager", "Procurement Analyst", "requisitioner",
                  "Vendor Master Data Officer", "contract owner"],
        "approvers": ["Head of Procurement", "Chief Procurement Officer",
                      "Procurement Review Panel"],
        "objects": ["supplier contracts", "purchase requisitions", "vendor records",
                    "bid evaluations", "purchase orders", "supplier scorecards"],
        "actions": ["review", "approve", "evaluate", "verify", "renew", "document"],
        "states": ["approved", "evaluated against published criteria",
                   "registered in the vendor master", "signed", "complete"],
    },
    "FIN": {
        "name": "Finance and Accounting",
        "owner": "Chief Financial Officer",
        "topics": [
            "Accounts Payable", "Accounts Receivable", "Month-End Close", "Petty Cash",
            "Fixed Asset Management", "Budget Planning", "Revenue Recognition",
            "Intercompany Transactions", "Bank Account Management", "Tax Compliance",
            "Payroll Processing", "Audit Preparation",
        ],
        "roles": ["Financial Controller", "Accounts Payable Clerk", "Treasury Analyst",
                  "budget holder", "Management Accountant"],
        "approvers": ["Group Financial Controller", "Chief Financial Officer",
                      "Finance Director"],
        "objects": ["journal entries", "supplier invoices", "bank reconciliations",
                    "asset registers", "budget forecasts", "credit notes"],
        "actions": ["review", "approve", "reconcile", "post", "verify", "document"],
        "states": ["reconciled", "approved", "supported by evidence",
                   "posted to the correct period", "complete and accurate"],
    },
    "LEG": {
        "name": "Legal and Compliance",
        "owner": "General Counsel",
        "topics": [
            "Anti-Bribery and Corruption", "Gifts and Hospitality", "Whistleblowing",
            "Sanctions and Export Control", "Records Retention", "Contract Review",
            "Competition Law", "Intellectual Property", "Litigation Hold",
            "Regulatory Inspections", "Third-Party Due Diligence",
            "Social Media and Public Statements",
        ],
        "roles": ["Compliance Officer", "Legal Counsel", "business sponsor",
                  "Ethics Committee secretary", "contract owner"],
        "approvers": ["General Counsel", "Head of Compliance", "Ethics Committee"],
        "objects": ["third-party agreements", "gift registers", "due diligence files",
                    "legal hold notices", "regulatory filings", "screening results"],
        "actions": ["review", "approve", "screen", "verify", "retain", "document"],
        "states": ["screened against sanctions lists", "approved by Legal",
                   "recorded in the register", "retained", "complete"],
    },
    "HSE": {
        "name": "Health, Safety and Environment",
        "owner": "Head of Health, Safety and Environment",
        "topics": [
            "Workplace Safety", "Forklift Operation", "Manual Handling",
            "Hazardous Materials", "Fire Safety and Evacuation", "First Aid",
            "Incident and Near-Miss Reporting", "Personal Protective Equipment",
            "Driver Fatigue Management", "Environmental Waste", "Contractor Safety",
            "Ergonomics",
        ],
        "roles": ["site supervisor", "HSE Coordinator", "shift lead",
                  "trained first aider", "warehouse operative"],
        "approvers": ["Site General Manager", "Head of Health, Safety and Environment",
                      "Regional Operations Director"],
        "objects": ["risk assessments", "safety inspections", "equipment checklists",
                    "training certificates", "incident reports", "permits to work"],
        "actions": ["review", "inspect", "complete", "verify", "update", "document"],
        "states": ["completed before work starts", "signed off", "current",
                   "displayed on site", "kept up to date"],
    },
    "DPR": {
        "name": "Data Privacy",
        "owner": "Data Protection Officer",
        "topics": [
            "Data Classification", "Personal Data Processing", "Data Subject Requests",
            "Data Retention and Disposal", "Privacy by Design",
            "Cross-Border Data Transfers", "Cookies and Tracking",
            "Employee Monitoring", "Vendor Data Processing Agreements",
            "Privacy Impact Assessments", "Data Minimisation", "CCTV Usage",
        ],
        "roles": ["data owner", "Privacy Analyst", "data steward",
                  "system owner", "process owner"],
        "approvers": ["Data Protection Officer", "Privacy Steering Group",
                      "General Counsel"],
        "objects": ["records of processing", "consent records", "privacy notices",
                    "data sharing agreements", "retention schedules",
                    "assessment reports"],
        "actions": ["review", "approve", "update", "verify", "dispose of", "document"],
        "states": ["classified", "minimised to what is necessary",
                   "covered by a lawful basis", "kept up to date", "approved"],
    },
    "OPS": {
        "name": "Warehouse and Fleet Operations",
        "owner": "Chief Operating Officer",
        "topics": [
            "Warehouse Receiving", "Inventory Cycle Counting", "Order Picking and Packing",
            "Cold Chain Handling", "Fleet Maintenance", "Route Planning",
            "Proof of Delivery", "Returns Processing", "Dangerous Goods Shipping",
            "Yard Management", "Cross-Docking", "Customs Documentation",
        ],
        "roles": ["warehouse supervisor", "Fleet Manager", "dispatcher",
                  "inventory controller", "driver"],
        "approvers": ["Operations Manager", "Regional Operations Director",
                      "Chief Operating Officer"],
        "objects": ["delivery manifests", "inventory counts", "vehicle inspection logs",
                    "temperature records", "shipping labels", "customs declarations"],
        "actions": ["review", "inspect", "record", "verify", "reconcile", "document"],
        "states": ["scanned into the warehouse system", "reconciled", "signed",
                   "complete and legible", "verified"],
    },
    "CSV": {
        "name": "Customer Service",
        "owner": "Head of Customer Experience",
        "topics": [
            "Customer Complaint Handling", "Service Level Agreements",
            "Refunds and Credit Notes", "Call Quality Monitoring",
            "Escalation Management", "Customer Communication Standards",
            "Key Account Management", "Claims for Damaged Goods",
            "Customer Feedback Surveys", "Social Media Support",
            "Knowledge Base Maintenance", "Vulnerable Customer Support",
        ],
        "roles": ["Customer Service Agent", "Team Leader", "Key Account Manager",
                  "Quality Analyst", "Claims Handler"],
        "approvers": ["Customer Service Manager", "Head of Customer Experience",
                      "Commercial Director"],
        "objects": ["customer complaints", "case notes", "claims files",
                    "knowledge articles", "call recordings", "service reports"],
        "actions": ["review", "resolve", "update", "verify", "close", "document"],
        "states": ["logged in the CRM", "acknowledged", "resolved",
                   "reviewed for quality", "complete"],
    },
}

# Short phrases used in revision history tables.
REVISION_SUMMARIES = [
    "Initial release", "Annual review, no material changes",
    "Updated roles and responsibilities", "Aligned with new regional structure",
    "Clarified exception process", "Added procedure for third parties",
    "Updated system references", "Minor wording changes following audit",
]
