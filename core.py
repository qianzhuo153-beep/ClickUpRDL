from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class MarketFeature:
    change_pct: float
    volume_ratio: float
    volume_shrink: bool


class BayesianUpdater:
    """贝叶斯信念更新器。"""

    @staticmethod
    def clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
        return max(lower, min(upper, value))

    def dynamic_likelihood(self, feature: MarketFeature) -> float:
        # 强势: 涨幅 > 2% 且量比 > 1.5
        if feature.change_pct > 2 and feature.volume_ratio > 1.5:
            return 0.8
        # 弱势: 跌幅超过 2% 且量能萎缩
        if feature.change_pct < -2 and feature.volume_shrink:
            return 0.3
        # 横盘震荡: 中性
        return 0.5

    def update_belief(self, prior: float, likelihood: float, evidence: float) -> float:
        """
        贝叶斯公式: P(H|D) = P(D|H) * P(H) / P(D)
        - prior: 先验概率 P(H)
        - likelihood: 似然 P(D|H)
        - evidence: 证据概率 P(D)
        """
        evidence = evidence if evidence > 1e-9 else 1e-9
        posterior = (likelihood * prior) / evidence
        return self.clamp(posterior)


class LMSRMarket:
    """LMSR 对数市场评分规则。"""

    def __init__(self, b: float) -> None:
        self.b = b

    def cost(self, q_yes: float, q_no: float) -> float:
        return self.b * math.log(math.exp(q_yes / self.b) + math.exp(q_no / self.b))

    def implied_probability(self, q_yes: float, q_no: float) -> float:
        # LMSR 在二元市场下的 yes 概率
        numerator = math.exp(q_yes / self.b)
        denominator = numerator + math.exp(q_no / self.b)
        return numerator / denominator

    def alpha(self, belief: float, implied_prob: float) -> float:
        return belief - implied_prob
