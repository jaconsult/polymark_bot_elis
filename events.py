"""
Event-driven architecture for decoupled system components.
Implements publish-subscribe pattern for system events.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Any, Optional, Set
from enum import Enum, auto
from collections import defaultdict
import json
import logging


class EventType(Enum):
    """Types of system events."""
    # Market events
    PRICE_UPDATE = auto()
    MARKET_OPEN = auto()
    MARKET_CLOSE = auto()
    VOLATILITY_SPIKE = auto()
    
    # Trading events
    SIGNAL_GENERATED = auto()
    ORDER_PLACED = auto()
    ORDER_FILLED = auto()
    ORDER_CANCELLED = auto()
    POSITION_OPENED = auto()
    POSITION_CLOSED = auto()
    
    # Bot events
    BOT_STARTED = auto()
    BOT_STOPPED = auto()
    BOT_ERROR = auto()
    STREAK_UPDATE = auto()
    
    # Risk events
    RISK_WARNING = auto()
    RISK_CRITICAL = auto()
    KILL_SWITCH_ACTIVATED = auto()
    KILL_SWITCH_RESET = auto()
    DAILY_LIMIT_REACHED = auto()
    
    # System events
    SYSTEM_STARTUP = auto()
    SYSTEM_SHUTDOWN = auto()
    CONFIG_CHANGED = auto()
    HEARTBEAT = auto()
    
    # Analytics events
    STRATEGY_PERFORMANCE = auto()
    DAILY_SUMMARY = auto()


@dataclass
class Event:
    """Base event class."""
    event_type: EventType
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    priority: int = 5  # 1 = highest, 10 = lowest
    
    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type.name,
            "timestamp": self.timestamp.isoformat(),
            "source": self.source,
            "data": self.data,
            "priority": self.priority
        }
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class PriceUpdateEvent(Event):
    """Price update event with market data."""
    token_id: str = ""
    price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    volume: float = 0.0
    
    def __post_init__(self):
        self.event_type = EventType.PRICE_UPDATE
        self.data = {
            "token_id": self.token_id,
            "price": self.price,
            "bid": self.bid,
            "ask": self.ask,
            "volume": self.volume
        }


@dataclass
class TradeEvent(Event):
    """Trade-related event."""
    bot_id: int = 0
    token_id: str = ""
    side: str = ""
    stake: float = 0.0
    price: float = 0.0
    pnl: float = 0.0
    strategy: str = ""
    
    def __post_init__(self):
        self.data = {
            "bot_id": self.bot_id,
            "token_id": self.token_id,
            "side": self.side,
            "stake": self.stake,
            "price": self.price,
            "pnl": self.pnl,
            "strategy": self.strategy
        }


@dataclass
class RiskEvent(Event):
    """Risk-related event."""
    risk_level: str = "OK"
    exposure: float = 0.0
    daily_pnl: float = 0.0
    message: str = ""
    
    def __post_init__(self):
        self.data = {
            "risk_level": self.risk_level,
            "exposure": self.exposure,
            "daily_pnl": self.daily_pnl,
            "message": self.message
        }


EventHandler = Callable[[Event], Any]


class EventBus:
    """
    Central event bus for publish-subscribe communication.
    Thread-safe and supports async handlers.
    """
    
    _instance: Optional['EventBus'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        
        self._subscribers: Dict[EventType, List[EventHandler]] = defaultdict(list)
        self._global_subscribers: List[EventHandler] = []
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._history: List[Event] = []
        self._max_history = 1000
        self._running = False
        self._processor_task: Optional[asyncio.Task] = None
        self._logger = logging.getLogger("event_bus")
        self._initialized = True
    
    def subscribe(self, event_type: EventType, handler: EventHandler):
        """Subscribe to a specific event type."""
        self._subscribers[event_type].append(handler)
        self._logger.debug(f"Subscribed to {event_type.name}")
    
    def subscribe_all(self, handler: EventHandler):
        """Subscribe to all events."""
        self._global_subscribers.append(handler)
    
    def unsubscribe(self, event_type: EventType, handler: EventHandler):
        """Unsubscribe from an event type."""
        if handler in self._subscribers[event_type]:
            self._subscribers[event_type].remove(handler)
    
    async def publish(self, event: Event):
        """Publish an event to the bus."""
        await self._event_queue.put(event)
    
    def publish_sync(self, event: Event):
        """Synchronously publish an event (creates task)."""
        asyncio.create_task(self.publish(event))
    
    async def start(self):
        """Start the event processor."""
        self._running = True
        self._processor_task = asyncio.create_task(self._process_events())
        self._logger.info("Event bus started")
    
    async def stop(self):
        """Stop the event processor."""
        self._running = False
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
        self._logger.info("Event bus stopped")
    
    async def _process_events(self):
        """Process events from the queue."""
        while self._running:
            try:
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=1.0
                )
                
                await self._dispatch(event)
                self._record_event(event)
                
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                break
            except Exception as e:
                self._logger.error(f"Event processing error: {e}")
    
    async def _dispatch(self, event: Event):
        """Dispatch event to subscribers."""
        handlers = self._subscribers[event.event_type] + self._global_subscribers
        
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception as e:
                self._logger.error(f"Handler error for {event.event_type.name}: {e}")
    
    def _record_event(self, event: Event):
        """Record event in history."""
        self._history.append(event)
        if len(self._history) > self._max_history:
            self._history.pop(0)
    
    def get_history(
        self,
        event_type: Optional[EventType] = None,
        limit: int = 100
    ) -> List[Event]:
        """Get event history, optionally filtered by type."""
        events = self._history
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events[-limit:]
    
    def clear_history(self):
        """Clear event history."""
        self._history.clear()


class EventAggregator:
    """
    Aggregates related events for batch processing.
    Useful for reducing event noise and batching updates.
    """
    
    def __init__(
        self,
        event_bus: EventBus,
        event_types: Set[EventType],
        window_seconds: float = 1.0,
        handler: EventHandler = None
    ):
        self.event_bus = event_bus
        self.event_types = event_types
        self.window_seconds = window_seconds
        self.handler = handler
        
        self._buffer: List[Event] = []
        self._last_flush = datetime.now()
        self._running = False
        self._task: Optional[asyncio.Task] = None
        
        # Subscribe to events
        for event_type in event_types:
            event_bus.subscribe(event_type, self._on_event)
    
    async def start(self):
        """Start the aggregator."""
        self._running = True
        self._task = asyncio.create_task(self._flush_loop())
    
    async def stop(self):
        """Stop the aggregator."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        
        # Final flush
        if self._buffer:
            await self._flush()
    
    async def _on_event(self, event: Event):
        """Buffer incoming events."""
        self._buffer.append(event)
    
    async def _flush_loop(self):
        """Periodically flush the buffer."""
        while self._running:
            await asyncio.sleep(self.window_seconds)
            
            if self._buffer:
                await self._flush()
    
    async def _flush(self):
        """Process buffered events."""
        if not self._buffer:
            return
        
        events = self._buffer.copy()
        self._buffer.clear()
        self._last_flush = datetime.now()
        
        if self.handler:
            try:
                if asyncio.iscoroutinefunction(self.handler):
                    await self.handler(events)
                else:
                    self.handler(events)
            except Exception as e:
                logging.error(f"Aggregator handler error: {e}")


class EventFilter:
    """
    Filters events based on conditions before passing to handler.
    """
    
    def __init__(
        self,
        event_bus: EventBus,
        event_type: EventType,
        handler: EventHandler,
        condition: Callable[[Event], bool]
    ):
        self.event_bus = event_bus
        self.event_type = event_type
        self.handler = handler
        self.condition = condition
        
        event_bus.subscribe(event_type, self._filtered_handler)
    
    async def _filtered_handler(self, event: Event):
        """Handle event only if condition is met."""
        if self.condition(event):
            if asyncio.iscoroutinefunction(self.handler):
                await self.handler(event)
            else:
                self.handler(event)


class EventLogger:
    """
    Logs all events to file for debugging and audit.
    """
    
    def __init__(self, event_bus: EventBus, log_file: str = "logs/events.jsonl"):
        self.event_bus = event_bus
        self.log_file = log_file
        self._file = None
        
        event_bus.subscribe_all(self._log_event)
    
    async def start(self):
        """Start logging."""
        from pathlib import Path
        Path(self.log_file).parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.log_file, "a")
    
    async def stop(self):
        """Stop logging."""
        if self._file:
            self._file.close()
    
    def _log_event(self, event: Event):
        """Log event to file."""
        if self._file:
            self._file.write(event.to_json() + "\n")
            self._file.flush()


# Global event bus instance
event_bus = EventBus()


# Convenience functions
async def emit(event: Event):
    """Emit an event to the global bus."""
    await event_bus.publish(event)


def emit_sync(event: Event):
    """Synchronously emit an event."""
    event_bus.publish_sync(event)


def on(event_type: EventType):
    """Decorator for event handlers."""
    def decorator(func: EventHandler):
        event_bus.subscribe(event_type, func)
        return func
    return decorator
