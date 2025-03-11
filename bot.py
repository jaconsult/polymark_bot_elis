"""
Individual trading bot implementation.
Each bot operates autonomously with its own stake and streak tracking.
"""
import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, List
from enum import Enum

from config import config, BotConfig
from polymarket_client import PolymarketClient, Order, OrderSide, Market
from swing_detector import SwingDetector, SwingSignal, SwingType
from risk_manager import RiskManager
from trade_logger import TradeLogger, TradeRecord, TradeAction, TradeResult


class BotState(Enum):
    IDLE = "IDLE"
    MONITORING = "MONITORING"
    TRADING = "TRADING"
    WAITING_RESULT = "WAITING_RESULT"
    STOPPED = "STOPPED"


@dataclass
class BotStats:
    """Statistics for a single bot."""
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    current_streak: int = 0
    best_streak: int = 0
    total_profit: float = 0.0
    total_wagered: float = 0.0
    
    @property
    def win_rate(self) -> float:
        if self.total_trades == 0:
            return 0.0
        return (self.wins / self.total_trades) * 100


@dataclass
class Position:
    """Represents an open position."""
    order: Order
    entry_price: float
    stake: float
    token_id: str
    side: str  # "YES" or "NO"
    opened_at: datetime = field(default_factory=datetime.now)
    
    @property
    def age_seconds(self) -> float:
        return (datetime.now() - self.opened_at).total_seconds()


class TradingBot:
    """
    Individual trading bot that monitors markets and executes trades.
    
    Strategy:
    - Monitor for 10-15% price swings in last 5 minutes
    - Bet on reversion (buy dips, sell spikes)
    - Double stake on wins, reset on loss
    - Cap at 4-win streak, pocket profits
    """
    
    def __init__(
        self,
        bot_id: int,
        client: PolymarketClient,
        swing_detector: SwingDetector,
        risk_manager: RiskManager,
        logger: TradeLogger,
        bot_config: Optional[BotConfig] = None
    ):
        self.bot_id = bot_id
        self.client = client
        self.swing_detector = swing_detector
        self.risk_manager = risk_manager
        self.logger = logger
        self.config = bot_config or config.bot
        
        self._state = BotState.IDLE
        self._current_stake = self.config.start_stake
        self._current_streak = 0
        self._position: Optional[Position] = None
        self._stats = BotStats()
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._assigned_token: Optional[str] = None
    
    @property
    def state(self) -> BotState:
        return self._state
    
    @property
    def current_stake(self) -> float:
        return self._current_stake
    
    @property
    def current_streak(self) -> int:
        return self._current_streak
    
    @property
    def stats(self) -> BotStats:
        return self._stats
    
    @property
    def has_position(self) -> bool:
        return self._position is not None
    
    def assign_token(self, token_id: str):
        """Assign a specific token for this bot to monitor."""
        self._assigned_token = token_id
    
    async def start(self):
        """Start the bot's trading loop."""
        self._running = True
        self._state = BotState.MONITORING
        self._task = asyncio.create_task(self._trading_loop())
        self.logger.logger.info(f"Bot {self.bot_id} started")
    
    async def stop(self):
        """Stop the bot gracefully."""
        self._running = False
        self._state = BotState.STOPPED
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.logger.logger.info(f"Bot {self.bot_id} stopped")
    
    async def _trading_loop(self):
        """Main trading loop."""
        while self._running:
            try:
                if self.risk_manager.is_killed:
                    self._state = BotState.STOPPED
                    await asyncio.sleep(5)
                    continue
                
                if self._position:
                    await self._monitor_position()
                else:
                    await self._look_for_opportunity()
                
                await asyncio.sleep(0.5)  # 500ms polling
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.logger.error(f"Bot {self.bot_id} error: {e}")
                await asyncio.sleep(1)
    
    async def _look_for_opportunity(self):
        """Look for trading opportunities."""
        if not self._assigned_token:
            return
        
        self._state = BotState.MONITORING
        
        # Check for swing signals
        signal = self.swing_detector.analyze_prices(self._assigned_token)
        
        if signal and signal.is_actionable:
            await self._execute_trade(signal)
    
    async def _execute_trade(self, signal: SwingSignal):
        """Execute a trade based on the swing signal."""
        self._state = BotState.TRADING
        
        # Check if we can place this bet
        allowed, reason = await self.risk_manager.can_place_bet(
            self.bot_id,
            self._current_stake
        )
        
        if not allowed:
            self.logger.logger.warning(
                f"Bot {self.bot_id}: Trade blocked - {reason}"
            )
            return
        
        # Determine trade direction
        # DIP = price dropped, expect reversion UP = buy YES
        # SPIKE = price spiked, expect reversion DOWN = buy NO
        if signal.swing_type == SwingType.DIP:
            side = OrderSide.BUY
            token_id = signal.token_id  # Buy YES token
            position_side = "YES"
        else:
            side = OrderSide.BUY
            # In a binary market, we'd buy the opposite token
            # For simplicity, we're still using the same token
            token_id = signal.token_id
            position_side = "NO"
        
        try:
            # Place the order
            order = await self.client.place_order(
                token_id=token_id,
                side=side,
                size=self._current_stake,
                price=signal.current_price
            )
            
            # Register with risk manager
            await self.risk_manager.register_bet(self.bot_id, self._current_stake)
            
            # Create position
            self._position = Position(
                order=order,
                entry_price=signal.current_price,
                stake=self._current_stake,
                token_id=token_id,
                side=position_side
            )
            
            self._state = BotState.WAITING_RESULT
            self._stats.total_trades += 1
            self._stats.total_wagered += self._current_stake
            
            # Log the trade
            record = TradeRecord(
                timestamp=datetime.now().isoformat(),
                bot_id=self.bot_id,
                event_id="",
                token_id=token_id,
                action=TradeAction.BUY.value,
                stake=self._current_stake,
                price=signal.current_price,
                result=TradeResult.PENDING.value,
                streak=self._current_streak,
                daily_pnl=self.risk_manager.daily_pnl,
                notes=f"Swing: {signal.swing_type.value} {signal.swing_percent:.1f}%"
            )
            await self.logger.log_trade_async(record)
            
            self.logger.logger.info(
                f"Bot {self.bot_id}: Opened {position_side} position "
                f"@ ${self._current_stake:.2f} (streak: {self._current_streak})"
            )
            
        except Exception as e:
            self.logger.logger.error(f"Bot {self.bot_id}: Trade execution failed - {e}")
            self._state = BotState.MONITORING
    
    async def _monitor_position(self):
        """Monitor open position for exit conditions."""
        if not self._position:
            return
        
        self._state = BotState.WAITING_RESULT
        
        # Check position timeout
        if self._position.age_seconds > config.risk.position_timeout_seconds:
            await self._close_position(timed_out=True)
            return
        
        # Get current price
        try:
            current_price = await self.client.get_price(self._position.token_id)
        except Exception:
            return
        
        # Determine if we won
        # For paper trading, simulate outcome based on price movement
        if config.paper_trade:
            await self._simulate_outcome(current_price)
        else:
            # In live trading, we'd check order status
            # and market settlement
            pass
    
    async def _simulate_outcome(self, current_price: float):
        """Simulate trade outcome for paper trading."""
        if not self._position:
            return
        
        entry = self._position.entry_price
        time_elapsed = self._position.age_seconds
        
        # Simulate outcome after minimum hold time (30 seconds)
        if time_elapsed < 30:
            return
        
        # Simple simulation: if price moved favorably, we win
        price_change = (current_price - entry) / entry if entry > 0 else 0
        
        # For YES position: win if price went up
        # For NO position: win if price went down
        if self._position.side == "YES":
            won = price_change > 0.02  # 2% favorable move
        else:
            won = price_change < -0.02
        
        # Add some randomness for paper trading
        if random.random() < 0.3:  # 30% chance to flip outcome
            won = not won
        
        await self._close_position(won=won)
    
    async def _close_position(self, won: bool = False, timed_out: bool = False):
        """Close the current position and update state."""
        if not self._position:
            return
        
        stake = self._position.stake
        
        # Calculate P&L
        if timed_out:
            won = False  # Treat timeout as loss
            pnl = -stake * 0.1  # Partial loss on timeout
        elif won:
            pnl = stake * 0.9  # Approximate profit (minus fees)
        else:
            pnl = -stake
        
        # Update risk manager
        await self.risk_manager.record_result(
            self.bot_id,
            stake,
            won,
            pnl
        )
        
        # Update bot stats
        self._stats.total_profit += pnl
        
        if won:
            self._stats.wins += 1
            self._current_streak += 1
            self._stats.current_streak = self._current_streak
            self._stats.best_streak = max(self._stats.best_streak, self._current_streak)
            
            # Check if we hit max streak
            if self._current_streak >= self.config.max_streak:
                profit_pocketed = self._calculate_streak_profit()
                self.logger.logger.info(
                    f"Bot {self.bot_id}: Max streak reached! "
                    f"Pocketing ${profit_pocketed:.2f}"
                )
                await self.logger.send_streak_alert(
                    self.bot_id,
                    self._current_streak,
                    profit_pocketed
                )
                self._reset_streak()
            else:
                # Double the stake for next bet
                self._current_stake = min(
                    self._current_stake * self.config.stake_multiplier,
                    self.config.max_stake
                )
        else:
            self._stats.losses += 1
            self._reset_streak()
        
        # Log the result
        result = TradeResult.WIN if won else TradeResult.LOSS
        record = TradeRecord(
            timestamp=datetime.now().isoformat(),
            bot_id=self.bot_id,
            event_id="",
            token_id=self._position.token_id,
            action=TradeAction.WIN.value if won else TradeAction.LOSS.value,
            stake=stake,
            price=0,
            result=result.value,
            streak=self._current_streak,
            daily_pnl=self.risk_manager.daily_pnl,
            notes=f"P&L: ${pnl:.2f}"
        )
        await self.logger.log_trade_async(record)
        
        self.logger.logger.info(
            f"Bot {self.bot_id}: Position closed - "
            f"{'WIN' if won else 'LOSS'} ${pnl:.2f} "
            f"(streak: {self._current_streak})"
        )
        
        # Clear position
        self._position = None
        self._state = BotState.MONITORING
    
    def _calculate_streak_profit(self) -> float:
        """Calculate total profit from the current streak."""
        profit = 0
        stake = self.config.start_stake
        for _ in range(self._current_streak):
            profit += stake * 0.9  # Approximate profit per win
            stake *= self.config.stake_multiplier
        return profit
    
    def _reset_streak(self):
        """Reset stake and streak to initial values."""
        self._current_stake = self.config.start_stake
        self._current_streak = 0
        self._stats.current_streak = 0
    
    def get_status(self) -> dict:
        """Get current bot status."""
        return {
            "bot_id": self.bot_id,
            "state": self._state.value,
            "current_stake": self._current_stake,
            "current_streak": self._current_streak,
            "has_position": self._position is not None,
            "stats": {
                "total_trades": self._stats.total_trades,
                "wins": self._stats.wins,
                "losses": self._stats.losses,
                "win_rate": self._stats.win_rate,
                "total_profit": self._stats.total_profit,
                "best_streak": self._stats.best_streak
            }
        }
