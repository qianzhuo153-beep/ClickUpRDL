from __future__ import annotations

import asyncio
import random
from typing import Dict, List

import aiohttp
from loguru import logger


class DataFeed:
    def __init__(self, update_interval: int = 3, max_retries: int = 3) -> None:
        self.update_interval = update_interval
        self.max_retries = max_retries

    async def _fetch_akshare_rows(self) -> List[dict]:
        """在线程池中执行 akshare 调用，避免阻塞事件循环。"""

        def _blocking_call() -> List[dict]:
            import akshare as ak

            df = ak.stock_zh_a_spot_em()
            rows = df.to_dict(orient="records")
            return rows

        return await asyncio.to_thread(_blocking_call)

    async def _mock_rows(self, symbols: List[str]) -> List[dict]:
        await asyncio.sleep(0.05)
        rows = []
        for symbol in symbols:
            base_price = random.uniform(8, 35)
            change_pct = random.uniform(-3.5, 3.5)
            rows.append(
                {
                    "代码": symbol,
                    "最新价": round(base_price, 2),
                    "涨跌幅": round(change_pct, 2),
                    "成交量": random.randint(1_000_000, 50_000_000),
                    "成交额": random.randint(10_000_000, 500_000_000),
                }
            )
        return rows

    async def fetch_news_stub(self, session: aiohttp.ClientSession, symbol: str) -> dict:
        """保留 aiohttp 异步抓取位点，方便未来接新闻/公告接口。"""
        await asyncio.sleep(0.01)
        return {"symbol": symbol, "headline": "N/A"}

    @staticmethod
    def _normalize_row(row: dict) -> dict:
        return {
            "symbol": str(row.get("代码", "")),
            "price": float(row.get("最新价", 0.0) or 0.0),
            "change_pct": float(row.get("涨跌幅", 0.0) or 0.0),
            "volume": float(row.get("成交量", 0.0) or 0.0),
            "turnover": float(row.get("成交额", 0.0) or 0.0),
        }

    async def poll(self, symbols: List[str]) -> List[Dict]:
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                rows = await self._fetch_akshare_rows()
                filtered = [self._normalize_row(r) for r in rows if str(r.get("代码", "")) in symbols]
                if filtered:
                    return filtered
                raise RuntimeError("akshare 返回为空或目标股票未命中")
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                logger.warning(f"akshare 获取失败，第 {attempt}/{self.max_retries} 次重试: {exc}")
                await asyncio.sleep(0.3 * attempt)

        logger.warning(f"启用本地 Mock 数据兜底: {last_error}")
        mock_rows = await self._mock_rows(symbols)
        return [self._normalize_row(r) for r in mock_rows]
