"""Five KV-cache eviction policies (P0 through P4)."""

from zrkv.policies.base import BasePolicy, EvictionReport, ForensicProbe, Policy, PolicyResult
from zrkv.policies.naive_delete import NaiveDeletePolicy
from zrkv.policies.naive_mask import NaiveMaskPolicy
from zrkv.policies.oracle import OraclePolicy
from zrkv.policies.zrkv_repair import ZRKVRepairPolicy
from zrkv.policies.zrkv_scrub import ZRKVScrubPolicy

POLICY_REGISTRY: dict[Policy, type[BasePolicy]] = {
    Policy.NAIVE_MASK: NaiveMaskPolicy,
    Policy.NAIVE_DELETE: NaiveDeletePolicy,
    Policy.ZRKV_SCRUB: ZRKVScrubPolicy,
    Policy.ZRKV_SCRUB_REPAIR: ZRKVRepairPolicy,
    Policy.ORACLE: OraclePolicy,
}

__all__ = [
    "BasePolicy",
    "EvictionReport",
    "ForensicProbe",
    "NaiveDeletePolicy",
    "NaiveMaskPolicy",
    "OraclePolicy",
    "POLICY_REGISTRY",
    "Policy",
    "PolicyResult",
    "ZRKVRepairPolicy",
    "ZRKVScrubPolicy",
]
