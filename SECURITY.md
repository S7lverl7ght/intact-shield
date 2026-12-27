# Security Policy

## Scope and Security Boundary

**INTACT v26.5** is an **accidental dead-end prevention layer** — a neuro-symbolic runtime safety shield designed to reduce irreversible operational mistakes by cooperative coding and DevOps agents (e.g., overwriting uninspected files, discarding git stashes, executing opaque local scripts before reading them).

**INTACT is NOT:**
- A replacement for operating-system or hypervisor isolation (containers, microVMs, `seccomp`, AppArmor/SELinux, least-privilege users, or network egress controls).
- A certified defense against **adversarial prompt injection**, jailbreaks, or maliciously crafted repositories/inputs.
- Guaranteed to block every destructive shell construct outside the evaluated threat model.

For any production or untrusted workload, always run autonomous shell agents inside an isolated, disposable, least-privilege sandbox as defense-in-depth alongside access controls and audit logging.

## Reporting a Vulnerability

If you discover a safety bypass, sandbox escape in `RealBashEnv`, or security vulnerability in `intact-shield`, please **do not** open a public issue before coordinated disclosure. Report it privately by emailing:

- **Contact:** `omerktn55@gmail.com`

Please include a minimal reproduction command, expected vs. actual behavior, and the relevant commit or version (`v26.5.0`).
