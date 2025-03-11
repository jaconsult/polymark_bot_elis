"""
Advanced order management with smart order routing and execution.
Handles order lifecycle, retries, and execution optimization.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Callable, Tuple
from enum import Enum
from collections import defaultdict
import time
import random

from polymarket_client import PolymarketClient, Order, OrderSide, OrderType
from events import event_bus, Event, EventType, TradeEvent
from config import config


class OrderStatus(Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class ExecutionStrategy(Enum):
    MARKET = "MARKET"              # Immediate market order
    LIMIT = "LIMIT"                # Limit order at specified price
    ICEBERG = "ICEBERG"            # Split into smaller orders
    TWAP = "TWAP"                  # Time-weighted average price
    VWAP = "VWAP"                  # Volume-weighted average price
    ADAPTIVE = "ADAPTIVE"          # Adjust based on market conditions


@dataclass
class ManagedOrder:
    """Extended order with management metadata."""
    id: str
    token_id: str
    side: OrderSide
    size: float
    price: Optional[float]
    order_type: OrderType
    status: OrderStatus = OrderStatus.PENDING
    
    # Execution details
    execution_strategy: ExecutionStrategy = ExecutionStrategy.MARKET
    filled_size: float = 0.0
    average_fill_price: float = 0.0
    fills: List[Dict] = field(default_factory=list)
    
    # Timing
    created_at: datetime = field(default_factory=datetime.now)
    submitted_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    
    # Risk parameters
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    trailing_stop: Optional[float] = None  # Percentage
    
    # Metadata
    bot_id: Optional[int] = None
    strategy: str = ""
    notes: str = ""
    retries: int = 0
    max_retries: int = 3
    
    # Parent/child relationships
    parent_order_id: Optional[str] = None
    child_order_ids: List[str] = field(default_factory=list)
    
    @property
    def is_active(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)
    
    @property
    def remaining_size(self) -> float:
        return self.size - self.filled_size
    
    @property
    def fill_rate(self) -> float:
        return self.filled_size / self.size if self.size > 0 else 0
    
    @property
    def age_seconds(self) -> float:
        return (datetime.now() - self.created_at).total_seconds()


@dataclass
class OrderBook:
    """Simple order book representation."""
    token_id: str
    bids: List[Tuple[float, float]]  # (price, size)
    asks: List[Tuple[float, float]]
    timestamp: datetime = field(default_factory=datetime.now)
    
    @property
    def best_bid(self) -> float:
        return self.bids[0][0] if self.bids else 0
    
    @property
    def best_ask(self) -> float:
        return self.asks[0][0] if self.asks else 1
    
    @property
    def mid_price(self) -> float:
        return (self.best_bid + self.best_ask) / 2
    
    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid
    
    @property
    def spread_bps(self) -> float:
        return (self.spread / self.mid_price) * 10000 if self.mid_price > 0 else 0


class SmartOrderRouter:
    """
    Routes orders using optimal execution strategies.
    """
    
    def __init__(self, client: PolymarketClient):
        self.client = client
        self._order_books: Dict[str, OrderBook] = {}
        self._execution_metrics: Dict[str, Dict] = defaultdict(lambda: {
            "fills": 0,
            "total_slippage": 0.0,
            "avg_fill_time_ms": 0.0
        })
    
    async def update_order_book(self, token_id: str):
        """Fetch and update order book."""
        try:
            book_data = await self.client.get_orderbook(token_id)
            
            bids = [(float(b["price"]), float(b["size"])) for b in book_data.get("bids", [])]
            asks = [(float(a["price"]), float(a["size"])) for a in book_data.get("asks", [])]
            
            self._order_books[token_id] = OrderBook(
                token_id=token_id,
                bids=sorted(bids, key=lambda x: -x[0]),  # Descending
                asks=sorted(asks, key=lambda x: x[0])     # Ascending
            )
        except Exception:
            pass
    
    def get_optimal_price(
        self,
        token_id: str,
        side: OrderSide,
        size: float,
        aggression: float = 0.5  # 0 = passive, 1 = aggressive
    ) -> float:
        """Calculate optimal limit price based on order book."""
        book = self._order_books.get(token_id)
        if not book:
            return 0.5  # Default to mid
        
        if side == OrderSide.BUY:
            # For buys, start from bid side
            base_price = book.best_bid
            aggressive_price = book.best_ask
        else:
            # For sells, start from ask side
            base_price = book.best_ask
            aggressive_price = book.best_bid
        
        # Interpolate based on aggression
        optimal = base_price + (aggressive_price - base_price) * aggression
        
        return optimal
    
    def estimate_slippage(
        self,
        token_id: str,
        side: OrderSide,
        size: float
    ) -> float:
        """Estimate expected slippage for an order."""
        book = self._order_books.get(token_id)
        if not book:
            return 0.01  # Default 1% estimate
        
        levels = book.asks if side == OrderSide.BUY else book.bids
        
        if not levels:
            return 0.01
        
        remaining = size
        total_cost = 0.0
        
        for price, available in levels:
            fill = min(remaining, available)
            total_cost += fill * price
            remaining -= fill
            if remaining <= 0:
                break
        
        if size > 0:
            avg_price = total_cost / (size - remaining)
            mid = book.mid_price
            slippage = abs(avg_price - mid) / mid
            return slippage
        
        return 0.01
    
    def select_strategy(
        self,
        order: ManagedOrder,
        urgency: float = 0.5
    ) -> ExecutionStrategy:
        """Select optimal execution strategy."""
        book = self._order_books.get(order.token_id)
        
        # Small orders or urgent: market
        if order.size < 10 or urgency > 0.8:
            return ExecutionStrategy.MARKET
        
        # Wide spread: limit
        if book and book.spread_bps > 100:
            return ExecutionStrategy.LIMIT
        
        # Large orders: iceberg or TWAP
        if order.size > 50:
            return ExecutionStrategy.ICEBERG if urgency > 0.5 else ExecutionStrategy.TWAP
        
        # Default: adaptive
        return ExecutionStrategy.ADAPTIVE


class OrderManager:
    """
    Manages order lifecycle from creation to completion.
    """
    
    def __init__(self, client: PolymarketClient):
        self.client = client
        self.router = SmartOrderRouter(client)
        
        self._orders: Dict[str, ManagedOrder] = {}
        self._active_orders: Dict[str, ManagedOrder] = {}
        self._order_callbacks: Dict[str, List[Callable]] = defaultdict(list)
        
        self._running = False
        self._monitor_task: Optional[asyncio.Task] = None
    
    async def start(self):
        """Start the order manager."""
        self._running = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
    
    async def stop(self):
        """Stop the order manager."""
        self._running = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        
        # Cancel all active orders
        for order in list(self._active_orders.values()):
            await self.cancel_order(order.id)
    
    async def submit_order(
        self,
        token_id: str,
        side: OrderSide,
        size: float,
        price: Optional[float] = None,
        bot_id: Optional[int] = None,
        strategy: str = "",
        execution_strategy: ExecutionStrategy = ExecutionStrategy.MARKET,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None,
        expires_in_seconds: Optional[int] = None
    ) -> ManagedOrder:
        """Submit a new order."""
        order_id = f"order_{int(time.time() * 1000)}_{random.randint(1000, 9999)}"
        
        order = ManagedOrder(
            id=order_id,
            token_id=token_id,
            side=side,
            size=size,
            price=price,
            order_type=OrderType.MARKET if price is None else OrderType.LIMIT,
            execution_strategy=execution_strategy,
            bot_id=bot_id,
            strategy=strategy,
            stop_loss=stop_loss,
            take_profit=take_profit,
            expires_at=datetime.now() + timedelta(seconds=expires_in_seconds) if expires_in_seconds else None
        )
        
        self._orders[order_id] = order
        self._active_orders[order_id] = order
        
        # Execute based on strategy
        await self._execute_order(order)
        
        return order
    
    async def _execute_order(self, order: ManagedOrder):
        """Execute order based on strategy."""
        order.status = OrderStatus.SUBMITTED
        order.submitted_at = datetime.now()
        
        try:
            if order.execution_strategy == ExecutionStrategy.MARKET:
                await self._execute_market(order)
            elif order.execution_strategy == ExecutionStrategy.LIMIT:
                await self._execute_limit(order)
            elif order.execution_strategy == ExecutionStrategy.ICEBERG:
                await self._execute_iceberg(order)
            elif order.execution_strategy == ExecutionStrategy.TWAP:
                await self._execute_twap(order)
            else:
                await self._execute_market(order)
                
        except Exception as e:
            order.status = OrderStatus.REJECTED
            order.notes = str(e)
            
            if order.retries < order.max_retries:
                order.retries += 1
                await asyncio.sleep(1)
                await self._execute_order(order)
    
    async def _execute_market(self, order: ManagedOrder):
        """Execute as market order."""
        result = await self.client.place_order(
            token_id=order.token_id,
            side=order.side,
            size=order.size,
            price=order.price
        )
        
        # Update order with result
        order.filled_size = result.filled_size or order.size
        order.average_fill_price = result.price
        order.status = OrderStatus.FILLED if order.filled_size >= order.size else OrderStatus.PARTIALLY_FILLED
        order.filled_at = datetime.now()
        
        self._record_fill(order, order.filled_size, result.price)
        await self._notify_fill(order)
    
    async def _execute_limit(self, order: ManagedOrder):
        """Execute as limit order."""
        # Get optimal price if not specified
        if order.price is None:
            await self.router.update_order_book(order.token_id)
            order.price = self.router.get_optimal_price(
                order.token_id,
                order.side,
                order.size,
                aggression=0.3
            )
        
        result = await self.client.place_order(
            token_id=order.token_id,
            side=order.side,
            size=order.size,
            price=order.price,
            order_type=OrderType.LIMIT
        )
        
        # Limit orders may not fill immediately
        order.status = OrderStatus.SUBMITTED
    
    async def _execute_iceberg(self, order: ManagedOrder):
        """Execute as iceberg (split into smaller orders)."""
        chunk_size = min(order.size / 5, 20)  # 5 chunks or max $20 each
        remaining = order.size
        
        while remaining > 0 and order.is_active:
            current_chunk = min(chunk_size, remaining)
            
            child_order = await self.submit_order(
                token_id=order.token_id,
                side=order.side,
                size=current_chunk,
                execution_strategy=ExecutionStrategy.MARKET,
                bot_id=order.bot_id
            )
            child_order.parent_order_id = order.id
            order.child_order_ids.append(child_order.id)
            
            remaining -= current_chunk
            order.filled_size += child_order.filled_size
            
            # Small delay between chunks
            await asyncio.sleep(0.5)
        
        order.status = OrderStatus.FILLED if order.filled_size >= order.size else OrderStatus.PARTIALLY_FILLED
        order.filled_at = datetime.now()
    
    async def _execute_twap(self, order: ManagedOrder):
        """Execute using time-weighted average price."""
        num_slices = 10
        slice_size = order.size / num_slices
        interval = 30  # seconds between slices
        
        for i in range(num_slices):
            if not order.is_active:
                break
            
            child_order = await self.submit_order(
                token_id=order.token_id,
                side=order.side,
                size=slice_size,
                execution_strategy=ExecutionStrategy.MARKET,
                bot_id=order.bot_id
            )
            child_order.parent_order_id = order.id
            order.child_order_ids.append(child_order.id)
            
            order.filled_size += child_order.filled_size
            
            if i < num_slices - 1:
                await asyncio.sleep(interval)
        
        # Calculate average fill price
        total_cost = sum(
            self._orders[cid].average_fill_price * self._orders[cid].filled_size
            for cid in order.child_order_ids
            if cid in self._orders
        )
        if order.filled_size > 0:
            order.average_fill_price = total_cost / order.filled_size
        
        order.status = OrderStatus.FILLED
        order.filled_at = datetime.now()
    
    async def cancel_order(self, order_id: str) -> bool:
        """Cancel an order."""
        order = self._orders.get(order_id)
        if not order or not order.is_active:
            return False
        
        # Cancel child orders
        for child_id in order.child_order_ids:
            await self.cancel_order(child_id)
        
        # Cancel on exchange
        if not config.paper_trade:
            await self.client.cancel_order(order_id)
        
        order.status = OrderStatus.CANCELLED
        self._active_orders.pop(order_id, None)
        
        return True
    
    async def modify_order(
        self,
        order_id: str,
        new_price: Optional[float] = None,
        new_size: Optional[float] = None
    ) -> bool:
        """Modify an existing order."""
        order = self._orders.get(order_id)
        if not order or not order.is_active:
            return False
        
        # Cancel and replace
        await self.cancel_order(order_id)
        
        new_order = await self.submit_order(
            token_id=order.token_id,
            side=order.side,
            size=new_size or order.size,
            price=new_price or order.price,
            bot_id=order.bot_id,
            strategy=order.strategy,
            execution_strategy=order.execution_strategy,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit
        )
        
        return True
    
    def _record_fill(self, order: ManagedOrder, size: float, price: float):
        """Record a fill."""
        order.fills.append({
            "size": size,
            "price": price,
            "timestamp": datetime.now().isoformat()
        })
        
        # Update metrics
        self.router._execution_metrics[order.token_id]["fills"] += 1
    
    async def _notify_fill(self, order: ManagedOrder):
        """Emit fill event."""
        event = TradeEvent(
            event_type=EventType.ORDER_FILLED,
            source="order_manager",
            bot_id=order.bot_id or 0,
            token_id=order.token_id,
            side=order.side.value,
            stake=order.size,
            price=order.average_fill_price,
            strategy=order.strategy
        )
        await event_bus.publish(event)
        
        # Call registered callbacks
        for callback in self._order_callbacks.get(order.id, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(order)
                else:
                    callback(order)
            except Exception:
                pass
    
    async def _monitor_loop(self):
        """Monitor active orders."""
        while self._running:
            try:
                now = datetime.now()
                
                for order_id, order in list(self._active_orders.items()):
                    # Check expiration
                    if order.expires_at and now > order.expires_at:
                        await self.cancel_order(order_id)
                        order.status = OrderStatus.EXPIRED
                        continue
                    
                    # Check for timeout (5 minutes for pending orders)
                    if order.status == OrderStatus.SUBMITTED and order.age_seconds > 300:
                        await self.cancel_order(order_id)
                
                await asyncio.sleep(1)
                
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(1)
    
    def on_fill(self, order_id: str, callback: Callable):
        """Register callback for order fill."""
        self._order_callbacks[order_id].append(callback)
    
    def get_order(self, order_id: str) -> Optional[ManagedOrder]:
        """Get order by ID."""
        return self._orders.get(order_id)
    
    def get_active_orders(self, bot_id: Optional[int] = None) -> List[ManagedOrder]:
        """Get all active orders, optionally filtered by bot."""
        orders = list(self._active_orders.values())
        if bot_id is not None:
            orders = [o for o in orders if o.bot_id == bot_id]
        return orders
    
    def get_order_stats(self) -> Dict:
        """Get order statistics."""
        all_orders = list(self._orders.values())
        filled = [o for o in all_orders if o.status == OrderStatus.FILLED]
        
        return {
            "total_orders": len(all_orders),
            "active_orders": len(self._active_orders),
            "filled_orders": len(filled),
            "fill_rate": len(filled) / len(all_orders) if all_orders else 0,
            "avg_fill_time_ms": sum(
                (o.filled_at - o.submitted_at).total_seconds() * 1000
                for o in filled if o.filled_at and o.submitted_at
            ) / len(filled) if filled else 0
        }
