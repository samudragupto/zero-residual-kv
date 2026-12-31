# Contributing to `zero-residual-kv`

Thank you for contributing! Please follow these rules strictly:

1. **No real personal data.** Every test fixture, prompt, and identifier must be synthetic and labelled `SYNTHETIC`.
2. **Never log raw prompts containing PII at INFO level.** Always redact or SHA-256 hash them.
3. **Preserve determinism.** Seed `random`, `numpy`, `torch`, and `torch.cuda` and record seeds in every result artifact.
4. **Hot-path discipline.** `evict()` must not allocate new device tensors and must not synchronize the host before timing stops.
5. **Conventional Commits.** Use `feat:`, `fix:`, `test:`, `docs:`, `ci:`, or `chore:`.
6. **Checks before opening a PR:**
   - `make lint` (`ruff`, `black --check`, `mypy`)
   - `make test` (CPU tests, coverage >= 80%)
   - `make test-gpu` (when modifying CUDA kernels, policies, or Qwen2 forward)
