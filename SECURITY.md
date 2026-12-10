# Security Policy

Elynt is an embeddable Python agent runtime. It enforces execution boundaries but does not replace application-level authorization, isolation, and data protection.

## Supported versions

Elynt is currently an **alpha** project. Security fixes are considered for the latest development branch and, once published, the latest prerelease. Older prereleases are not guaranteed backports. There is no guaranteed security response SLA.

## Reporting a vulnerability

**Do not disclose vulnerability details in a public GitHub issue, pull request, or discussion.**

**Preferred:** Use **Security → Advisories → Report a vulnerability** in this repository.

If private reporting is not available, **do not publish exploit details**. Use an available *private* contact option on the [maintainer's GitHub profile](https://github.com/imnbwd) to request a secure channel before sending a report. GitHub Issues and public comments are not private.

A useful report includes the affected version or commit, component/API, impact and attack prerequisites, the crossed trust boundary, and a minimal reproduction using **synthetic data only**. Avoid real credentials, private prompts, customer data, or production logs. Revoke exposed credentials immediately.

Maintainers handle reports on a best-effort basis and will coordinate responsible disclosure where appropriate. There is currently no bug bounty and no fixed acknowledgement/remediation deadline.

## Security model and limitations

- **Tools are trusted application code, not sandboxed.** The default `AllowAllPolicy` authorizes registered tools. Host applications must control tool registration, permissions, and side effects.
- **User input and retrieved data are untrusted.** Model output, skills, memory, and MCP tool descriptions/results are not authorization sources.
- **External systems are application-owned.** MCP server trust, provider endpoints, secrets, authentication, and network access require host controls. Timeouts do not prove an external side effect was cancelled.
- **Tenant isolation requires trusted scopes.** Host applications must authenticate callers and provide trustworthy `owner_scope` and `memory_scope`; an in-process session guard is not a distributed lock.
- **Storage and observability can contain private data.** Enforce filesystem permissions, retention, access controls, and redaction in logs and exports.

See [Security and Execution Boundaries](docs/security.md) for technical details. For nonsensitive defects, please use [GitHub Issues](https://github.com/imnbwd/elynt/issues).
