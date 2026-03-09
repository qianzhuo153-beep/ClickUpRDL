from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PositionState:
    entry_price: float = 0.0
    highest_price: float = 0.0
    minutes_since_entry: int = 0
    atr: float = 0.0


class StrategyEngine:
    def generate_signal(
        self,
        belief: float,
        alpha: float,
        cash_ratio: float,
        current_price: float,
        state: PositionState,
    ) -> dict:
        reasons = []

        # 动态止损（ATR * 1.5）
        if state.entry_price > 0 and state.atr > 0:
            trailing_stop = state.highest_price - 1.5 * state.atr
            if current_price < trailing_stop:
                return {
                    "action": "SELL",
                    "confidence": round(1 - belief, 4),
                    "reason": f"动态止损触发: 现价<{trailing_stop:.2f}",
                }

        # 时间止损：3 分钟不涨
        if state.entry_price > 0 and state.minutes_since_entry >= 3 and current_price <= state.entry_price:
            return {
                "action": "SELL",
                "confidence": round(1 - belief, 4),
                "reason": "时间止损触发: 3分钟不涨",
            }

        # 硬止损：亏损 7%
        if state.entry_price > 0 and (current_price - state.entry_price) / state.entry_price < -0.07:
            return {
                "action": "SELL",
                "confidence": round(1 - belief, 4),
                "reason": "硬止损触发: 回撤超过7%",
            }

        # 概率驱动的买卖决策
        if belief > 0.65 and cash_ratio > 0.2 and alpha > 0.1:
            reasons.append("belief>0.65")
            reasons.append("cash_ratio>0.2")
            reasons.append("alpha>0.1 市场低估")
            return {"action": "BUY", "confidence": round(belief, 4), "reason": " | ".join(reasons)}

        if belief < 0.35 or alpha < -0.1:
            reasons.append("belief<0.35 或 alpha<-0.1 市场高估")
            return {"action": "SELL", "confidence": round(1 - belief, 4), "reason": " | ".join(reasons)}

        return {"action": "HOLD", "confidence": round(belief, 4), "reason": "概率与赔率未形成优势"}
