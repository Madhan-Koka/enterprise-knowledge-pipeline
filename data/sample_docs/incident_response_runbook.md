# Production Incident Response Runbook

## Severity Classification
Severity 1 (SEV-1) incidents represent a complete outage of a customer-facing API, payment processing failure, or confirmed data security breach. SEV-1 incidents require an immediate page to the on-call Site Reliability Engineer (SRE) within 5 minutes and executive status updates every 30 minutes until resolution.

Severity 2 (SEV-2) incidents indicate major degradation affecting more than 10% of requests or causing API latency above 2,000 ms for 15 consecutive minutes. The on-call engineer must acknowledge within 15 minutes and update stakeholders hourly.

Severity 3 (SEV-3) covers minor defects or non-critical internal ETL pipeline delays with an available workaround.

## Initial Triage Checklist
1. Confirm customer impact using the synthetic monitoring dashboard and error-rate alerts.
2. Verify recent deployments, database migrations, and configuration changes from the last 2 hours.
3. Open a dedicated incident channel and assign an Incident Commander (IC) and Communications Lead.
4. For PostgreSQL connection exhaustion, inspect `pg_stat_activity` for long-running queries and terminate idle-in-transaction sessions older than 10 minutes.

## Escalation Contacts
If a database failover fails or replication lag exceeds 60 seconds, escalate to the Database Reliability team via sre-escalation@example.com or call +1-415-555-0199. All escalation notes must be logged in the postmortem tracker.

## Postmortem Requirements
A blameless postmortem document is mandatory for every SEV-1 and SEV-2 incident within 48 business hours of closure. The postmortem must include a root-cause timeline, affected services, detection gap analysis, and owner-assigned preventive action items with target completion dates.
