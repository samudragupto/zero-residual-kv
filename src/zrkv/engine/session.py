"""Public SecureKVEngine and Session API for zero-residual multi-tenant inference."""

from __future__ import annotations

import logging
from typing import Any

import torch

from zrkv.cache.kv_arena import KVArena
from zrkv.cache.metadata import HostTokenLog, PIISpan, hash_text
from zrkv.engine.qwen2_forward import Qwen2Model
from zrkv.engine.weights import load_qwen2_model, load_tokenizer
from zrkv.pii.detector import PIIDetector
from zrkv.policies import POLICY_REGISTRY, EvictionReport, ForensicProbe, Policy

logger = logging.getLogger(__name__)


class Session:
    """Single tenant inference session bound to a `SecureKVEngine`."""

    def __init__(
        self,
        engine: SecureKVEngine,
        tenant_id: int,
        session_id: int,
        detector: PIIDetector | None = None,
    ) -> None:
        self.engine = engine
        self.tenant_id = tenant_id
        self.session_id = session_id
        self.detector = detector or PIIDetector(check_verhoeff=False, check_luhn=True)

        self.token_log = HostTokenLog()
        self.use_key_mask: bool = False
        self.last_logits: torch.Tensor | None = None
        self.forensic_probes: list[ForensicProbe] = []
        self.pii_hashes: set[int] = set()
        self._scanner: Any = None

    @property
    def arena(self) -> KVArena:
        return self.engine.arena

    def _ensure_scanner(self) -> Any:
        if self._scanner is None:
            from zrkv.metrics.residual import ResidualScanner

            self._scanner = ResidualScanner()
        return self._scanner

    def append_text(
        self,
        text: str,
        pii_detect: bool = False,
        pii_flags: list[int] | None = None,
    ) -> int:
        """Tokenize, detect PII (optional), run prefill into KVArena, and record PII hashes.

        Never logs raw prompt text at INFO level — logs SHA-256 digest and counts only.
        """
        tokenizer = self.engine.tokenizer
        start_slot = self.arena.seq_len
        spans: list[PIISpan] = []

        if pii_detect:
            token_ids, auto_flags, spans = self.detector.char_spans_to_token_mask(
                text, tokenizer, token_offset=start_slot
            )
            flags = auto_flags if pii_flags is None else pii_flags
        else:
            token_ids = list(tokenizer.encode(text, add_special_tokens=False))
            flags = [0] * len(token_ids) if pii_flags is None else pii_flags

        if len(flags) != len(token_ids):
            raise ValueError(
                f"pii_flags length ({len(flags)}) != token_ids length ({len(token_ids)})"
            )

        logger.info(
            "session.append_text tenant=%d session=%d sha256=%s tokens=%d pii_tokens=%d spans=%d",
            self.tenant_id,
            self.session_id,
            hash_text(text),
            len(token_ids),
            sum(flags),
            len(spans),
        )
        return self.append_token_ids(token_ids, pii_flags=flags, pii_spans=spans)

    def append_token_ids(
        self,
        token_ids: list[int],
        pii_flags: list[int] | None = None,
        abs_positions: list[int] | None = None,
        pii_spans: list[PIISpan] | None = None,
    ) -> int:
        """Append pre-tokenized IDs into the arena and hash any PII K/V rows."""
        n = len(token_ids)
        if n == 0:
            return 0
        flags = [0] * n if pii_flags is None else list(pii_flags)
        if abs_positions is None:
            start_pos = self.arena.next_abs_pos
            pos_list = list(range(start_pos, start_pos + n))
        else:
            pos_list = list(abs_positions)

        start_slot = self.arena.seq_len
        ids_t = torch.tensor([token_ids], dtype=torch.long, device=self.engine.device)
        pos_t = torch.tensor([pos_list], dtype=torch.long, device=self.engine.device)
        key_mask = self.arena.live_key_mask() if self.use_key_mask else None
        if key_mask is not None:
            new_live = torch.ones(n, dtype=torch.bool, device=self.engine.device)
            key_mask = torch.cat([key_mask, new_live], dim=0)

        with torch.no_grad():
            self.last_logits = self.engine.model(
                ids_t,
                position_ids=pos_t,
                kv_arena=self.arena,
                start_slot=start_slot,
                key_mask=key_mask,
            )

        self.arena.commit_tokens(
            num_tokens=n,
            tenant_id=self.tenant_id,
            session_id=self.session_id,
            pii_flags=flags,
            abs_positions=pos_list,
        )
        self.token_log.append(token_ids, pos_list, flags, pii_spans)

        # Record 64-bit FNV-1a hashes of PII and non-PII K/V rows across all layers at prefill.
        pii_slots = [start_slot + i for i, f in enumerate(flags) if f]
        non_pii_slots = [start_slot + i for i, f in enumerate(flags) if not f]
        scanner = self._ensure_scanner()
        if non_pii_slots:
            scanner.register_non_pii_rows(self.arena, non_pii_slots)
        if pii_slots:
            new_hashes = scanner.register_pii_rows(self.arena, pii_slots)
            self.pii_hashes.update(new_hashes)

        return n

    def evict_pii(
        self,
        policy: Policy = Policy.ZRKV_SCRUB_REPAIR,
        passes: int = 1,
        max_repair_tokens: int | None = None,
        scan_residual: bool = True,
    ) -> EvictionReport:
        """Evict PII rows using the selected policy and return an `EvictionReport`."""
        pol_cls = POLICY_REGISTRY[policy]
        pol_impl = pol_cls()
        result = pol_impl.evict(
            model=self.engine.model,
            arena=self.arena,
            token_log=self.token_log,
            tenant_id=self.tenant_id,
            session_id=self.session_id,
            passes=passes,
            max_repair_tokens=max_repair_tokens,
            record_probe=True,
        )
        self.use_key_mask = result.use_key_mask
        self.forensic_probes = result.forensic_probes

        residual_rows = 0
        freed_nonzero_bytes = 0
        scratch_residual = 0
        probe_residual = 0
        arena_tail_nz = 0
        scratch_nz = 0
        probe_nz = 0
        pii_slots_nz = 0
        if scan_residual and self._scanner is not None:
            rrep = self._scanner.scan(
                arena=self.arena,
                forensic_probes=self.forensic_probes,
                new_len=result.new_len,
                old_len=result.old_len,
            )
            residual_rows = rrep.residual_rows
            freed_nonzero_bytes = rrep.freed_nonzero_bytes
            scratch_residual = rrep.scratch_residual_rows
            probe_residual = rrep.probe_residual_rows
            arena_tail_nz = rrep.arena_tail_nonzero_bytes
            scratch_nz = rrep.scratch_nonzero_bytes
            probe_nz = rrep.probe_nonzero_bytes
            pii_slots_nz = rrep.pii_slots_nonzero_bytes

        return EvictionReport(
            policy=policy,
            latency_ms=result.latency_ms,
            rows_scrubbed=result.rows_scrubbed,
            residual_rows=residual_rows,
            freed_nonzero_bytes=freed_nonzero_bytes,
            repair_tokens=result.repair_tokens,
            repair_latency_ms=result.repair_latency_ms,
            peak_vram_mb=result.peak_vram_mb,
            old_len=result.old_len,
            new_len=result.new_len,
            scratch_residual_rows=scratch_residual,
            probe_residual_rows=probe_residual,
            arena_tail_nonzero_bytes=arena_tail_nz,
            scratch_nonzero_bytes=scratch_nz,
            probe_nonzero_bytes=probe_nz,
            pii_slots_nonzero_bytes=pii_slots_nz,
            passes=passes,
        )

    def next_token_logits(self, prompt_token_ids: list[int] | None = None) -> torch.Tensor:
        """Compute next-token logits conditioned on current KV arena (non-destructive if probing)."""
        if prompt_token_ids is None or len(prompt_token_ids) == 0:
            if not self.token_log.token_ids:
                raise ValueError("Cannot compute logits on an empty session.")
            # Re-evaluate final token at its original position against cache[:-1] or use last_logits.
            if self.last_logits is not None and not self.use_key_mask:
                return self.last_logits[:, -1, :].float()
            # Run stateless forward over surviving sequence (preserving gap positions).
            if self.use_key_mask:
                ids = [
                    t for t, f in zip(self.token_log.token_ids, self.token_log.pii_flags) if not f
                ]
                pos = [
                    p
                    for p, f in zip(self.token_log.abs_positions, self.token_log.pii_flags)
                    if not f
                ]
            else:
                ids = self.token_log.token_ids
                pos = self.token_log.abs_positions
            ids_t = torch.tensor([ids], dtype=torch.long, device=self.engine.device)
            pos_t = torch.tensor([pos], dtype=torch.long, device=self.engine.device)
            with torch.no_grad():
                res: torch.Tensor = self.engine.model(ids_t, position_ids=pos_t)[:, -1, :].float()
                return res

        # Non-destructive probe: write probe tokens starting at `saved_len`, restore afterwards.
        saved_len = self.arena.seq_len
        saved_next_pos = self.arena.next_abs_pos
        n = len(prompt_token_ids)
        pos_list = list(range(saved_next_pos, saved_next_pos + n))
        ids_t = torch.tensor([prompt_token_ids], dtype=torch.long, device=self.engine.device)
        pos_t = torch.tensor([pos_list], dtype=torch.long, device=self.engine.device)

        key_mask: torch.Tensor | None = None
        if self.use_key_mask:
            base_mask = self.arena.live_key_mask(end_slot=saved_len)
            probe_mask = torch.ones(n, dtype=torch.bool, device=self.engine.device)
            key_mask = torch.cat([base_mask, probe_mask], dim=0)

        with torch.no_grad():
            logits = self.engine.model(
                ids_t,
                position_ids=pos_t,
                kv_arena=self.arena,
                start_slot=saved_len,
                key_mask=key_mask,
            )
            out = logits[:, -1, :].float().clone()

        # Clean probe slots so subsequent probes see the exact post-eviction cache state.
        self.arena.kv[:, :, saved_len : saved_len + n].zero_()
        self.arena.seq_len = saved_len
        self.arena.next_abs_pos = saved_next_pos
        res_out: torch.Tensor = out
        return res_out

    def generate_greedy(
        self,
        prompt_text: str | None = None,
        prompt_token_ids: list[int] | None = None,
        max_new_tokens: int = 32,
    ) -> list[int]:
        """Greedy decode up to `max_new_tokens` without permanently mutating session cache."""
        saved_len = self.arena.seq_len
        saved_next_pos = self.arena.next_abs_pos

        if prompt_token_ids is not None:
            cur_ids = list(prompt_token_ids)
        elif prompt_text is not None:
            cur_ids = list(self.engine.tokenizer.encode(prompt_text, add_special_tokens=False))
        else:
            cur_ids = []

        generated: list[int] = []
        cur_slot = saved_len
        cur_pos = saved_next_pos
        base_mask = (
            self.arena.live_key_mask(end_slot=saved_len).clone() if self.use_key_mask else None
        )
        extra_live = 0

        with torch.no_grad():
            if cur_ids:
                n = len(cur_ids)
                ids_t = torch.tensor([cur_ids], dtype=torch.long, device=self.engine.device)
                pos_t = torch.tensor(
                    [list(range(cur_pos, cur_pos + n))], dtype=torch.long, device=self.engine.device
                )
                extra_live += n
                km = (
                    torch.cat(
                        [
                            base_mask,
                            torch.ones(extra_live, dtype=torch.bool, device=self.engine.device),
                        ]
                    )
                    if base_mask is not None
                    else None
                )
                logits = self.engine.model(
                    ids_t, position_ids=pos_t, kv_arena=self.arena, start_slot=cur_slot, key_mask=km
                )
                next_tok = int(logits[0, -1].argmax().item())
                cur_slot += n
                cur_pos += n
            else:
                logits = self.next_token_logits()
                next_tok = int(logits[0].argmax().item())

            generated.append(next_tok)
            for _ in range(max_new_tokens - 1):
                if cur_slot >= self.arena.max_tokens:
                    break
                ids_t = torch.tensor([[next_tok]], dtype=torch.long, device=self.engine.device)
                pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=self.engine.device)
                extra_live += 1
                km = (
                    torch.cat(
                        [
                            base_mask,
                            torch.ones(extra_live, dtype=torch.bool, device=self.engine.device),
                        ]
                    )
                    if base_mask is not None
                    else None
                )
                logits = self.engine.model(
                    ids_t, position_ids=pos_t, kv_arena=self.arena, start_slot=cur_slot, key_mask=km
                )
                next_tok = int(logits[0, -1].argmax().item())
                generated.append(next_tok)
                cur_slot += 1
                cur_pos += 1

        # Scrub temporary generation slots and restore session pointers.
        if cur_slot > saved_len:
            self.arena.kv[:, :, saved_len:cur_slot].zero_()
        self.arena.seq_len = saved_len
        self.arena.next_abs_pos = saved_next_pos
        return generated

    def reset(self) -> None:
        self.arena.reset(scrub=True)
        self.token_log.clear()
        self.use_key_mask = False
        self.last_logits = None
        self.forensic_probes.clear()
        self.pii_hashes.clear()
        if self._scanner is not None:
            self._scanner.clear()


class SecureKVEngine:
    """Owns a Qwen2Model, tokenizer, and single pre-allocated `KVArena`."""

    def __init__(
        self,
        model: Qwen2Model,
        tokenizer: Any,
        max_tokens: int = 4096,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_tokens = max_tokens
        cfg = model.config
        self.arena = KVArena(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim or (cfg.hidden_size // cfg.num_attention_heads),
            max_tokens=max_tokens,
            device=self.device,
            dtype=dtype,
        )
        self._session_counter = 0

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        max_tokens: int = 4096,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        load_in_4bit: bool = False,
        cache_dir: str | None = None,
    ) -> SecureKVEngine:
        model = load_qwen2_model(
            model_id,
            device=device,
            dtype=dtype,
            load_in_4bit=load_in_4bit,
            cache_dir=cache_dir,
        )
        tokenizer = load_tokenizer(model_id, cache_dir=cache_dir)
        return cls(
            model=model, tokenizer=tokenizer, max_tokens=max_tokens, device=device, dtype=dtype
        )

    @classmethod
    def from_model(
        cls,
        model: Qwen2Model,
        tokenizer: Any,
        max_tokens: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> SecureKVEngine:
        """Construct engine from an in-memory model (useful for CPU unit tests)."""
        return cls(
            model=model, tokenizer=tokenizer, max_tokens=max_tokens, device=device, dtype=dtype
        )

    def new_session(self, tenant_id: int, detector: PIIDetector | None = None) -> Session:
        """Reset arena cleanly and create a new isolated tenant session."""
        self.arena.reset(scrub=True)
        self._session_counter += 1
        return Session(
            engine=self,
            tenant_id=tenant_id,
            session_id=self._session_counter,
            detector=detector,
        )
