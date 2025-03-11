"""
Polymarket API client with WebSocket and REST support.
Handles real-time price monitoring and order execution.
"""
import asyncio
import json
import time
import hmac
import hashlib
from typing import Optional, Callable, Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import aiohttp
import websockets
from websockets.exceptions import ConnectionClosed

from config import config, APIConfig


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    GTC = "GTC"  # Good Till Cancelled


@dataclass
class Market:
    """Represents a Polymarket market."""
    condition_id: str
    question: str
    tokens: List[Dict[str, Any]]
    end_date: Optional[datetime] = None
    active: bool = True
    
    @property
    def yes_token_id(self) -> Optional[str]:
        for token in self.tokens:
            if token.get("outcome", "").upper() == "YES":
                return token.get("token_id")
        return self.tokens[0].get("token_id") if self.tokens else None
    
    @property
    def no_token_id(self) -> Optional[str]:
        for token in self.tokens:
            if token.get("outcome", "").upper() == "NO":
                return token.get("token_id")
        return self.tokens[1].get("token_id") if len(self.tokens) > 1 else None


@dataclass
class PriceUpdate:
    """Real-time price update from WebSocket."""
    token_id: str
    price: float
    timestamp: datetime
    bid: float = 0.0
    ask: float = 0.0
    volume: float = 0.0


@dataclass
class Order:
    """Represents an order."""
    order_id: str
    token_id: str
    side: OrderSide
    size: float
    price: float
    status: str = "pending"
    filled_size: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)


class RateLimiter:
    """Token bucket rate limiter."""
    
    def __init__(self, max_requests: int, period: float):
        self.max_requests = max_requests
        self.period = period
        self.tokens = max_requests
        self.last_update = time.monotonic()
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.tokens = min(self.max_requests, self.tokens + elapsed * (self.max_requests / self.period))
            self.last_update = now
            
            if self.tokens < 1:
                wait_time = (1 - self.tokens) * (self.period / self.max_requests)
                await asyncio.sleep(wait_time)
                self.tokens = 0
            else:
                self.tokens -= 1


class PolymarketClient:
    """
    Async Polymarket API client with WebSocket support.
    Handles authentication, rate limiting, and order execution.
    """
    
    def __init__(self, api_config: Optional[APIConfig] = None):
        self.config = api_config or config.api
        self._session: Optional[aiohttp.ClientSession] = None
        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._ws_connected = False
        self._price_callbacks: List[Callable[[PriceUpdate], None]] = []
        self._price_history: Dict[str, List[PriceUpdate]] = {}
        self._rate_limiter = RateLimiter(
            self.config.rate_limit_requests,
            self.config.rate_limit_period
        )
        self._ws_task: Optional[asyncio.Task] = None
        self._running = False
    
    async def start(self):
        """Initialize the client and establish connections."""
        self._running = True
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=self.config.request_timeout)
        )
    
    async def stop(self):
        """Clean up connections."""
        self._running = False
        if self._ws_task:
            self._ws_task.cancel()
            try:
                await self._ws_task
            except asyncio.CancelledError:
                pass
        if self._ws:
            await self._ws.close()
        if self._session:
            await self._session.close()
    
    def _generate_signature(self, timestamp: str, method: str, path: str, body: str = "") -> str:
        """Generate HMAC signature for authenticated requests."""
        message = f"{timestamp}{method}{path}{body}"
        signature = hmac.new(
            self.config.api_secret.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        return signature
    
    def _get_auth_headers(self, method: str, path: str, body: str = "") -> Dict[str, str]:
        """Generate authentication headers."""
        timestamp = str(int(time.time() * 1000))
        signature = self._generate_signature(timestamp, method, path, body)
        return {
            "POLY_API_KEY": self.config.api_key,
            "POLY_TIMESTAMP": timestamp,
            "POLY_SIGNATURE": signature,
            "Content-Type": "application/json"
        }
    
    async def _request(
        self,
        method: str,
        path: str,
        data: Optional[Dict] = None,
        authenticated: bool = False,
        retries: int = 0
    ) -> Dict[str, Any]:
        """Make an HTTP request with rate limiting and retries."""
        await self._rate_limiter.acquire()
        
        url = f"{self.config.rest_base_url}{path}"
        body = json.dumps(data) if data else ""
        headers = self._get_auth_headers(method, path, body) if authenticated else {}
        
        try:
            async with self._session.request(method, url, json=data, headers=headers) as resp:
                if resp.status == 429:  # Rate limited
                    retry_after = float(resp.headers.get("Retry-After", self.config.retry_delay))
                    await asyncio.sleep(retry_after * (2 ** retries))  # Exponential backoff
                    if retries < self.config.max_retries:
                        return await self._request(method, path, data, authenticated, retries + 1)
                    raise Exception("Rate limit exceeded after max retries")
                
                if resp.status >= 400:
                    error_text = await resp.text()
                    raise Exception(f"API error {resp.status}: {error_text}")
                
                return await resp.json()
        
        except aiohttp.ClientError as e:
            if retries < self.config.max_retries:
                await asyncio.sleep(self.config.retry_delay * (2 ** retries))
                return await self._request(method, path, data, authenticated, retries + 1)
            raise Exception(f"Request failed after retries: {e}")
    
    async def get_markets(self, slug_filter: Optional[str] = None) -> List[Market]:
        """Fetch available markets, optionally filtered by slug."""
        url = f"{self.config.gamma_url}/markets"
        
        async with self._session.get(url) as resp:
            if resp.status != 200:
                raise Exception(f"Failed to fetch markets: {resp.status}")
            data = await resp.json()
        
        markets = []
        for item in data:
            if slug_filter and slug_filter.lower() not in item.get("slug", "").lower():
                continue
            
            market = Market(
                condition_id=item.get("conditionId", item.get("condition_id", "")),
                question=item.get("question", ""),
                tokens=item.get("tokens", []),
                end_date=datetime.fromisoformat(item["endDate"].replace("Z", "+00:00")) if item.get("endDate") else None,
                active=item.get("active", True)
            )
            markets.append(market)
        
        return markets
    
    async def get_bitcoin_5min_markets(self) -> List[Market]:
        """Get Bitcoin 5-minute prediction markets."""
        return await self.get_markets("bitcoin")
    
    async def get_orderbook(self, token_id: str) -> Dict[str, Any]:
        """Fetch the order book for a token."""
        return await self._request("GET", f"/book?token_id={token_id}")
    
    async def get_price(self, token_id: str) -> float:
        """Get current mid-market price for a token."""
        book = await self.get_orderbook(token_id)
        bids = book.get("bids", [])
        asks = book.get("asks", [])
        
        if not bids or not asks:
            return 0.5  # Default to 50% if no liquidity
        
        best_bid = float(bids[0]["price"])
        best_ask = float(asks[0]["price"])
        return (best_bid + best_ask) / 2
    
    async def place_order(
        self,
        token_id: str,
        side: OrderSide,
        size: float,
        price: Optional[float] = None,
        order_type: OrderType = OrderType.MARKET
    ) -> Order:
        """Place an order on Polymarket."""
        if config.paper_trade:
            return self._simulate_order(token_id, side, size, price)
        
        order_data = {
            "tokenID": token_id,
            "side": side.value,
            "size": str(size),
            "type": order_type.value
        }
        if price is not None:
            order_data["price"] = str(price)
        
        result = await self._request("POST", "/order", order_data, authenticated=True)
        
        return Order(
            order_id=result.get("orderID", result.get("order_id", "")),
            token_id=token_id,
            side=side,
            size=size,
            price=price or float(result.get("price", 0)),
            status=result.get("status", "pending")
        )
    
    def _simulate_order(self, token_id: str, side: OrderSide, size: float, price: Optional[float]) -> Order:
        """Simulate an order for paper trading."""
        simulated_price = price or 0.5
        return Order(
            order_id=f"paper_{int(time.time() * 1000)}",
            token_id=token_id,
            side=side,
            size=size,
            price=simulated_price,
            status="filled",
            filled_size=size
        )
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an existing order."""
        if config.paper_trade:
            return True
        
        try:
            await self._request("DELETE", f"/order/{order_id}", authenticated=True)
            return True
        except Exception:
            return False
    
    def register_price_callback(self, callback: Callable[[PriceUpdate], None]):
        """Register a callback for price updates."""
        self._price_callbacks.append(callback)
    
    async def subscribe_to_prices(self, token_ids: List[str]):
        """Subscribe to real-time price updates via WebSocket."""
        self._ws_task = asyncio.create_task(self._ws_loop(token_ids))
    
    async def _ws_loop(self, token_ids: List[str]):
        """WebSocket connection loop with reconnection logic."""
        while self._running:
            try:
                async with websockets.connect(self.config.ws_url) as ws:
                    self._ws = ws
                    self._ws_connected = True
                    
                    # Subscribe to token price feeds
                    for token_id in token_ids:
                        subscribe_msg = {
                            "type": "subscribe",
                            "channel": "price",
                            "token_id": token_id
                        }
                        await ws.send(json.dumps(subscribe_msg))
                    
                    # Listen for updates
                    async for message in ws:
                        try:
                            data = json.loads(message)
                            await self._handle_ws_message(data)
                        except json.JSONDecodeError:
                            continue
            
            except ConnectionClosed:
                self._ws_connected = False
                if self._running:
                    await asyncio.sleep(1)  # Reconnect delay
            except Exception as e:
                self._ws_connected = False
                if self._running:
                    await asyncio.sleep(5)  # Longer delay on error
    
    async def _handle_ws_message(self, data: Dict[str, Any]):
        """Process incoming WebSocket messages."""
        msg_type = data.get("type", "")
        
        if msg_type in ("price", "trade", "book_update"):
            update = PriceUpdate(
                token_id=data.get("token_id", data.get("asset_id", "")),
                price=float(data.get("price", data.get("mid", 0))),
                timestamp=datetime.now(),
                bid=float(data.get("bid", data.get("best_bid", 0))),
                ask=float(data.get("ask", data.get("best_ask", 0))),
                volume=float(data.get("volume", 0))
            )
            
            # Store in history
            if update.token_id not in self._price_history:
                self._price_history[update.token_id] = []
            self._price_history[update.token_id].append(update)
            
            # Keep only last 10 minutes of data
            cutoff = datetime.now().timestamp() - 600
            self._price_history[update.token_id] = [
                p for p in self._price_history[update.token_id]
                if p.timestamp.timestamp() > cutoff
            ]
            
            # Notify callbacks
            for callback in self._price_callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(update)
                    else:
                        callback(update)
                except Exception:
                    pass
    
    def get_price_history(self, token_id: str, seconds: int = 300) -> List[PriceUpdate]:
        """Get price history for a token within the specified time window."""
        if token_id not in self._price_history:
            return []
        
        cutoff = datetime.now().timestamp() - seconds
        return [
            p for p in self._price_history[token_id]
            if p.timestamp.timestamp() > cutoff
        ]
    
    @property
    def is_connected(self) -> bool:
        """Check if WebSocket is connected."""
        return self._ws_connected
