# Enterprise Data Governance & Retention Policy

## Data Classification Tiers
All enterprise datasets must be labeled under one of four classification tiers before entering the analytical warehouse or vector knowledge index:
- **Public**: Press releases, public API documentation, and approved marketing materials.
- **Internal**: Architecture diagrams, engineering runbooks, and internal SOPs.
- **Confidential**: Customer contracts, financial forecasts, and proprietary source code.
- **Restricted**: Personally Identifiable Information (PII), payment card numbers, government IDs, and authentication secrets.

## PII Handling and Redaction Rules
Restricted fields such as email addresses, phone numbers, and Social Security Numbers must be redacted or tokenized during the ETL cleaning stage before documents are chunked, embedded, and stored in `document_chunks`. Raw source artifacts containing Restricted data may only reside in encrypted object storage with role-based access control (RBAC).

## Retention and Deletion Schedule
Operational logs and `ingestion_runs` audit records are retained for 18 months. Search `query_history` records are anonymized after 90 days and purged after 12 months unless flagged for compliance hold. Customer deletion requests under GDPR or CCPA must propagate through both PostgreSQL metadata tables and downstream pgvector indexes within 30 calendar days.

## Schema Integrity Standards
Every production table must enforce explicit `NOT NULL` constraints, foreign key relationships, `CHECK` constraints for enumerated statuses, and SHA-256 content hashes for idempotent deduplication. Unvalidated JSON blobs are prohibited; `JSONB` columns must verify object structure via `jsonb_typeof`.
