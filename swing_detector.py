"""
Swing detection module for identifying price dips and spikes.
Detects 10-15% price movements within 5-minute windows.
"""
import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Callable
from enum import Enum

from polymarket_client import PriceUpdate, PolymarketClient
from config import config, SwingConfig


class SwingType(Enum):
    DIP = "DIP"       # Price dropped significantly - potential buy opportunity
    SPIKE = "SPIKE"   # Price increased significantly - potential sell opportunity
    NONE = "NONE"


@dataclass
class SwingSignal:
    """Represents a detected price swing."""
    token_id: str
    swing_type: SwingType
    current_price: float
    reference_price: float
    swing_percent: float
    timestamp: datetime
    confidence: float  # 0.0 to 1.0
    
    @property
    def is_actionable(self) -> bool:
        """Check if swing is within actionable range."""
        return (
            config.swing.min_swing_percent <= abs(self.swing_percent) <= config.swing.max_swing_percent
            and self.confidence >= config.swing.reversion_threshold
        )
    
    @property
    def recommended_action(self) -> str:
        """Get recommended trading action."""
        if not self.is_actionable:
            return "HOLD"
        return "BUY" if self.swing_type == SwingType.DIP else "SELL"


class SwingDetector:
    """
    Detects price swings by analyzing historical price data.
    Identifies reversion opportunities in 5-minute Bitcoin markets.
    """
    
    def __init__(
        self,
        client: PolymarketClient,
        swing_config: Optional[SwingConfig] = None
    ):
        self.client = client
        self.config = swing_config or config.swing
        self._signal_callbacks: List[Callable[[SwingSignal], None]] = []
        self._last_signals: dict[str, SwingSignal] = {}
        self._monitoring = False
        self._monitor_task: Optional[asyncio.Task] = None
    
    def register_signal_callback(self, callback: Callable[[SwingSignal], None]):
        """Register a callback for swing signals."""
        self._signal_callbacks.append(callback)
    
    def analyze_prices(self, token_id: str) -> Optional[SwingSignal]:
        """
        Analyze price history for a token and detect swings.
        
        Returns a SwingSignal if a significant price movement is detected.
        """
        history = self.client.get_price_history(token_id, self.config.lookback_seconds)
        
        if len(history) < 2:
            return None
        
        current_price = history[-1].price
        
        # Calculate price range in lookback window
        prices = [p.price for p in history]
        min_price = min(prices)
        max_price = max(prices)
        avg_price = sum(prices) / len(prices)
        
        # Detect swing from average
        price_change = ((current_price - avg_price) / avg_price) * 100 if avg_price > 0 else 0
        
        swing_type = SwingType.NONE
        reference_price = avg_price
        
        if price_change <= -self.config.min_swing_percent:
            swing_type = SwingType.DIP
            reference_price = max_price  # Reference from recent high
            price_change = ((current_price - reference_price) / reference_price) * 100
        elif price_change >= self.config.min_swing_percent:
            swing_type = SwingType.SPIKE
            reference_price = min_price  # Reference from recent low
            price_change = ((current_price - reference_price) / reference_price) * 100
        
        if swing_type == SwingType.NONE:
            return None
        
        # Calculate confidence based on swing magnitude and consistency
        confidence = self._calculate_confidence(history, swing_type, abs(price_change))
        
        signal = SwingSignal(
            token_id=token_id,
            swing_type=swing_type,
            current_price=current_price,
            reference_price=reference_price,
            swing_percent=price_change,
            timestamp=datetime.now(),
            confidence=confidence
        )
        
        self._last_signals[token_id] = signal
        return signal
    
    def _calculate_confidence(
        self,
        history: List[PriceUpdate],
        swing_type: SwingType,
        swing_magnitude: float
    ) -> float:
        """
        Calculate confidence score for reversion probability.
        
        Factors:
        - Swing magnitude (larger swings more likely to revert)
        - Price velocity (rapid moves more likely to revert)
        - Historical reversion patterns
        """
        if len(history) < 3:
            return 0.5
        
        # Base confidence from swing magnitude
        # Swings between 10-15% have higher reversion probability
        if swing_magnitude < self.config.min_swing_percent:
            magnitude_score = 0.3
        elif swing_magnitude <= self.config.max_swing_percent:
            # Peak confidence at mid-range
            mid = (self.config.min_swing_percent + self.config.max_swing_percent) / 2
            distance_from_mid = abs(swing_magnitude - mid)
            range_half = (self.config.max_swing_percent - self.config.min_swing_percent) / 2
            magnitude_score = 0.7 + 0.2 * (1 - distance_from_mid / range_half)
        else:
            # Very large swings might not revert quickly
            magnitude_score = 0.5
        
        # Velocity factor - how fast did the price move?
        prices = [p.price for p in history]
        first_half_avg = sum(prices[:len(prices)//2]) / (len(prices)//2)
        second_half_avg = sum(prices[len(prices)//2:]) / (len(prices) - len(prices)//2)
        
        velocity = abs(second_half_avg - first_half_avg) / first_half_avg if first_half_avg > 0 else 0
        velocity_score = min(1.0, velocity * 10)  # Scale velocity
        
        # Check for reversal signs (price starting to move back)
        recent_prices = prices[-3:]
        if swing_type == SwingType.DIP:
            # For dips, check if price is starting to recover
            reversal_score = 0.6 if recent_prices[-1] > recent_prices[-2] else 0.4
        else:
            # For spikes, check if price is starting to drop
            reversal_score = 0.6 if recent_prices[-1] < recent_prices[-2] else 0.4
        
        # Weighted combination
        confidence = (
            magnitude_score * 0.5 +
            velocity_score * 0.25 +
            reversal_score * 0.25
        )
        
        return min(1.0, max(0.0, confidence))
    
    async def start_monitoring(self, token_ids: List[str], interval: float = 1.0):
        """Start continuous monitoring of tokens for swing detection."""
        self._monitoring = True
        self._monitor_task = asyncio.create_task(
            self._monitoring_loop(token_ids, interval)
        )
    
    async def stop_monitoring(self):
        """Stop the monitoring loop."""
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
    
    async def _monitoring_loop(self, token_ids: List[str], interval: float):
        """Continuous monitoring loop for swing detection."""
        while self._monitoring:
            for token_id in token_ids:
                signal = self.analyze_prices(token_id)
                
                if signal and signal.is_actionable:
                    await self._emit_signal(signal)
            
            await asyncio.sleep(interval)
    
    async def _emit_signal(self, signal: SwingSignal):
        """Notify all registered callbacks of a new signal."""
        for callback in self._signal_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(signal)
                else:
                    callback(signal)
            except Exception:
                pass
    
    def get_last_signal(self, token_id: str) -> Optional[SwingSignal]:
        """Get the most recent signal for a token."""
        return self._last_signals.get(token_id)
    
    def get_market_sentiment(self, token_id: str) -> str:
        """
        Get overall market sentiment based on recent price action.
        
        Returns: 'BULLISH', 'BEARISH', or 'NEUTRAL'
        """
        history = self.client.get_price_history(token_id, self.config.lookback_seconds)
        
        if len(history) < 5:
            return "NEUTRAL"
        
        prices = [p.price for p in history]
        start_price = prices[0]
        end_price = prices[-1]
        
        change_percent = ((end_price - start_price) / start_price) * 100 if start_price > 0 else 0
        
        if change_percent > 3:
            return "BULLISH"
        elif change_percent < -3:
            return "BEARISH"
        return "NEUTRAL"
