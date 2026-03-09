from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path
from typing import Dict

import aiohttp
import numpy as np
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.live import Live
from rich.table import Table

from config import load_config
from core import BayesianUpdater, LMSRMarket, MarketFeature
from data_feed import DataFeed
from strategy import PositionState, StrategyEngine

DB_PATH = Path(__file__).resolve().parent / "belief_history.db"


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS belief_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts INTEGER NOT NULL,
            symbol TEXT NOT NULL,
            belief REAL NOT NULL,
            likelihood REAL NOT NULL,
            implied_prob REAL NOT NULL,
            alpha REAL NOT NULL,
            reason TEXT
        )
        """
    )
    conn.commit()
    return conn


def estimate_atr(price_series: list[float], period: int = 14) -> float:
    if len(price_series) < 2:
        return 0.0
    s = pd.Series(price_series)
    tr = s.diff().abs().fillna(0)
    return float(tr.rolling(period, min_periods=1).mean().iloc[-1])


def belief_bar(prob: float) -> str:
    blocks = int(prob * 10)
    return "█" * blocks + "░" * (10 - blocks)


async def run() -> None:
    config = load_config()
    conn = init_db()
    updater = BayesianUpdater()
    lmsr = LMSRMarket(config.market_params.lmsr_b)
    strategy = StrategyEngine()
    feed = DataFeed(config.market_params.update_interval, config.market_params.max_retries)

    console = Console()

    beliefs: Dict[str, float] = {s.symbol: s.initial_belief for s in config.stocks}
    thresholds = {s.symbol: (s.threshold_buy, s.threshold_sell) for s in config.stocks}
    names = {s.symbol: s.name for s in config.stocks}
    prices_history: Dict[str, list[float]] = {s.symbol: [] for s in config.stocks}
    states: Dict[str, PositionState] = {s.symbol: PositionState() for s in config.stocks}
    holdings_yes: Dict[str, float] = {s.symbol: 0.0 for s in config.stocks}
    holdings_no: Dict[str, float] = {s.symbol: 0.0 for s in config.stocks}
    cash_ratio = 1.0

    async with aiohttp.ClientSession() as session:
        with Live(console=console, refresh_per_second=4) as live:
            while True:
                quotes = await feed.poll(list(names.keys()))

                news_tasks = [feed.fetch_news_stub(session, q["symbol"]) for q in quotes]
                _ = await asyncio.gather(*news_tasks, return_exceptions=True)

                table = Table(title="BayesTrader - 贝叶斯实时量化交易引擎")
                table.add_column("股票")
                table.add_column("价格")
                table.add_column("涨跌幅")
                table.add_column("信念")
                table.add_column("LMSR偏差")
                table.add_column("信号")

                for q in quotes:
                    symbol = q["symbol"]
                    price = q["price"]
                    change_pct = q["change_pct"]
                    volume = q["volume"]

                    history = prices_history[symbol]
                    history.append(price)
                    history[:] = history[-60:]

                    avg_volume = np.mean([x for x in [volume] if x > 0]) if volume > 0 else 1
                    volume_ratio = float(volume / avg_volume) if avg_volume > 0 else 1
                    feature = MarketFeature(
                        change_pct=change_pct,
                        volume_ratio=volume_ratio,
                        volume_shrink=change_pct < 0 and volume_ratio < 1,
                    )

                    prior = beliefs[symbol]
                    likelihood = updater.dynamic_likelihood(feature)
                    evidence = 0.5
                    posterior = updater.update_belief(prior, likelihood, evidence)
                    beliefs[symbol] = posterior

                    implied_prob = lmsr.implied_probability(holdings_yes[symbol], holdings_no[symbol])
                    alpha = lmsr.alpha(posterior, implied_prob)

                    state = states[symbol]
                    state.atr = estimate_atr(history)
                    if state.entry_price > 0:
                        state.highest_price = max(state.highest_price, price)
                        state.minutes_since_entry += max(1, config.market_params.update_interval // 60)

                    signal = strategy.generate_signal(
                        belief=posterior,
                        alpha=alpha,
                        cash_ratio=cash_ratio,
                        current_price=price,
                        state=state,
                    )

                    if signal["action"] == "BUY" and state.entry_price == 0:
                        state.entry_price = price
                        state.highest_price = price
                        state.minutes_since_entry = 0
                        holdings_yes[symbol] += 1
                        cash_ratio = max(0.0, cash_ratio - 0.1)
                    elif signal["action"] == "SELL" and state.entry_price > 0:
                        state = PositionState()
                        states[symbol] = state
                        holdings_no[symbol] += 1
                        cash_ratio = min(1.0, cash_ratio + 0.1)

                    # 信念大幅波动日志
                    if abs(posterior - prior) > 0.10:
                        logger.info(
                            f"{symbol} 信念大幅波动: {prior:.2f} -> {posterior:.2f}, "
                            f"likelihood={likelihood:.2f}, alpha={alpha:.2f}, reason={signal['reason']}"
                        )

                    conn.execute(
                        """
                        INSERT INTO belief_history(ts, symbol, belief, likelihood, implied_prob, alpha, reason)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (int(time.time()), symbol, posterior, likelihood, implied_prob, alpha, signal["reason"]),
                    )

                    buy_th, sell_th = thresholds[symbol]
                    up_down = "↑" if change_pct >= 0 else "↓"
                    style = "green" if signal["action"] == "BUY" else "red" if signal["action"] == "SELL" else "white"
                    signal_text = f"[{style}]{signal['action']}({signal['confidence']:.2f})[/{style}]"
                    table.add_row(
                        f"{names[symbol]}({symbol})",
                        f"{price:.2f}",
                        f"{change_pct:.2f}% {up_down}",
                        f"{belief_bar(posterior)} {posterior:.0%} (B>{buy_th:.0%}/S<{sell_th:.0%})",
                        f"{alpha:+.3f}",
                        signal_text,
                    )

                conn.commit()
                live.update(table)
                await asyncio.sleep(config.market_params.update_interval)


if __name__ == "__main__":
    logger.add("bayestrader.log", rotation="5 MB", encoding="utf-8")
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("BayesTrader 已手动停止。")
