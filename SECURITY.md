# Security Policy

## Reporting a Vulnerability

If you discover a security or privacy flaw in `zrkv` (for example, a residual KV surface that is not scrubbed, a PII logging leak, or a soundness issue in suffix repair), please open a private security advisory on GitHub rather than posting a public issue containing exploit details.

## Scope & Limitations

`zrkv` is a research prototype demonstrating software-level selective KV-cache scrubbing for multi-tenant LLM inference.

- **In scope:** KV-arena rows (K/V across all layers), compaction scratch buffers, and host copies created by `zrkv`.
- **Out of scope:** Forward-pass activation workspaces and intermediate buffers, model weights, OS swap, driver-level memory remanence, and physical hardware attacks.
- **Disclaimer:** Software overwrite is not a guaranteed forensic erasure against physical attacks.

## CI Runner Security

The self-hosted GPU validation workflow (`.github/workflows/gpu-validation.yml`) only runs on manual `workflow_dispatch` and weekly scheduled runs — never on pull requests from forks.
