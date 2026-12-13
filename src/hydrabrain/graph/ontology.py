"""Enterprise Knowledge Graph Ontology for HydraBrain (SelfGraph + HydraDB)."""

from __future__ import annotations

from selfgraph import EntityType, PropertySpec, RelationEndpoint, RelationType, Schema


def build_enterprise_schema() -> Schema:
    """Return the typed enterprise Schema grounded on Salesforce/HERB workflows."""
    return Schema(
        name="hydrabrain_enterprise",
        version="1.0",
        entities=[
            EntityType(
                name="Person",
                description="Employee keyed strictly by immutable employee_id (eid_*) to prevent name collisions.",
                synonyms=["employee", "engineer", "author", "reviewer", "owner", "lead", "developer", "pm", "designer"],
                properties=[
                    PropertySpec(name="eid", type="string", required=True),
                    PropertySpec(name="role", type="string"),
                    PropertySpec(name="org", type="string"),
                    PropertySpec(name="location", type="string"),
                ],
            ),
            EntityType(
                name="Product",
                description="Enterprise software product namespace with codenames and aliases.",
                synonyms=["service", "app", "application", "project", "feature_area"],
                properties=[
                    PropertySpec(name="org", type="string"),
                    PropertySpec(name="subtype", type="string"),
                ],
            ),
            EntityType(
                name="Customer",
                description="Individual customer contact keyed by CUST-XXXX identifier.",
                synonyms=["client", "user", "reporter", "stakeholder"],
                properties=[
                    PropertySpec(name="customer_id", type="string", required=True),
                    PropertySpec(name="company", type="string"),
                    PropertySpec(name="role", type="string"),
                ],
            ),
            EntityType(
                name="Company",
                description="Enterprise customer organization linked via CUST-XXXX records.",
                synonyms=["organization", "account", "enterprise", "firm", "vendor", "competitor"],
            ),
            EntityType(
                name="Document",
                description="Versioned product specification, PRD, market research, architecture, or design doc.",
                synonyms=["doc", "spec", "prd", "report", "proposal", "design", "rfc"],
                properties=[
                    PropertySpec(name="doc_type", type="string"),
                    PropertySpec(name="version_stage", type="string"),
                    PropertySpec(name="date", type="string"),
                    PropertySpec(name="link", type="string"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="PR",
                description="GitHub Pull Request (internal Salesforce PR or external OSS reference PR).",
                synonyms=["pull request", "patch", "fix", "commit", "change", "code change"],
                properties=[
                    PropertySpec(name="number", type="integer"),
                    PropertySpec(name="link", type="string"),
                    PropertySpec(name="state", type="string"),
                    PropertySpec(name="merged", type="boolean"),
                    PropertySpec(name="is_internal", type="boolean"),
                    PropertySpec(name="is_revert", type="boolean"),
                    PropertySpec(name="reverts_pr_number", type="integer"),
                    PropertySpec(name="created_at", type="string"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="Bug",
                description="Tracked defect reported in bug-* channels with customer impact and lifecycle events.",
                synonyms=["defect", "issue", "incident", "regression", "ticket", "problem"],
                properties=[
                    PropertySpec(name="channel", type="string"),
                    PropertySpec(name="status", type="string"),
                    PropertySpec(name="reopened", type="boolean"),
                    PropertySpec(name="dismissed", type="boolean"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="BugEvent",
                description="Timestamped lifecycle event on a Bug (REPORTED, RESOLVED, REOPENED, DISMISSED).",
                synonyms=["lifecycle event", "reopen event", "resolution", "dismissal", "status change"],
                properties=[
                    PropertySpec(name="event_type", type="string", required=True),
                    PropertySpec(name="timestamp", type="string"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="Meeting",
                description="Recorded meeting transcript or planning chat with participants and date.",
                synonyms=["call", "sync", "review meeting", "standup", "transcript", "planning chat"],
                properties=[
                    PropertySpec(name="date", type="string"),
                    PropertySpec(name="document_type", type="string"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="URL",
                description="Shared external or internal link (competitor demo, previous-release demo, doc URL).",
                synonyms=["link", "demo", "demo url", "reference", "webpage"],
                properties=[
                    PropertySpec(name="link", type="string", required=True),
                    PropertySpec(name="category", type="string"),
                    PropertySpec(name="artifact_id", type="string"),
                ],
            ),
            EntityType(
                name="Topic",
                description="Product feature, component, or workstream referenced across channels and PRs.",
                synonyms=["feature", "component", "module", "workstream"],
            ),
        ],
        relations=[
            RelationType(type="BELONGS_TO", from_=RelationEndpoint(types=["Customer"]), to=RelationEndpoint(types=["Company"])),
            RelationType(type="WORKS_ON", from_=RelationEndpoint(types=["Person"]), to=RelationEndpoint(types=["Product"])),
            RelationType(type="AUTHORED", from_=RelationEndpoint(types=["Person"]), to=RelationEndpoint(types=["Document"])),
            RelationType(type="REVIEWED", from_=RelationEndpoint(types=["Person"]), to=RelationEndpoint(types=["Document", "PR"])),
            RelationType(type="SUPERSEDES", from_=RelationEndpoint(types=["Document"]), to=RelationEndpoint(types=["Document"])),
            RelationType(type="CURRENT_VERSION", from_=RelationEndpoint(types=["Product"]), to=RelationEndpoint(types=["Document"])),
            RelationType(type="OPENED", from_=RelationEndpoint(types=["Person"]), to=RelationEndpoint(types=["PR"])),
            RelationType(type="REVERTS", from_=RelationEndpoint(types=["PR"]), to=RelationEndpoint(types=["PR"])),
            RelationType(type="FIXES", from_=RelationEndpoint(types=["PR"]), to=RelationEndpoint(types=["Bug"])),
            RelationType(type="HAS_EVENT", from_=RelationEndpoint(types=["Bug"]), to=RelationEndpoint(types=["BugEvent"])),
            RelationType(type="IMPACTS", from_=RelationEndpoint(types=["Bug"]), to=RelationEndpoint(types=["Customer", "Company"])),
            RelationType(type="REPORTED_BY", from_=RelationEndpoint(types=["Bug"]), to=RelationEndpoint(types=["Person", "Customer"])),
            RelationType(type="ASSIGNED_TO", from_=RelationEndpoint(types=["Bug"]), to=RelationEndpoint(types=["Person"])),
            RelationType(type="DISCUSSED_IN", from_=RelationEndpoint(types=["Document", "Bug", "PR", "URL"]), to=RelationEndpoint(types=["Meeting"])),
            RelationType(type="ATTENDED", from_=RelationEndpoint(types=["Person"]), to=RelationEndpoint(types=["Meeting"])),
            RelationType(type="SHARED_URL", from_=RelationEndpoint(types=["Person", "Meeting"]), to=RelationEndpoint(types=["URL"])),
            RelationType(type="MENTIONED_IN", from_=RelationEndpoint(types=["Person", "Customer", "PR", "Bug", "URL"]), to=RelationEndpoint(types=["Document", "Meeting"])),
            RelationType(type="CURRENT_STATE", from_=RelationEndpoint(types=["Bug", "PR", "Document"]), to=RelationEndpoint(types=["Topic"]),),
        ],
    )
