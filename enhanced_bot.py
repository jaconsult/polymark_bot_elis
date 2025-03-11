"""
Enhanced trading bot with multi-strategy support and ML integration.
"""
import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict

from config import config, BotConfig
from polymarket_client import PolymarketClient, OrderSide
from strategies import StrategyEnsemble, TradingSignal, SignalType, BaseStrategy
from ml_models import EnsemblePredictor, AdaptiveParameterTuner
from order_manager import OrderManager, ManagedOrder, ExecutionStrategy
from risk_manager import RiskManager
from trade_logger import TradeLogger, TradeRecord
from events import event_bus, EventType, TradeEvent, Event
from database import db, TradeRecord as DBTradeRecord, BotSnapshot
from analytics import RiskAnalyzer


class BotMode(str):
    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


@dataclass
class EnhancedBotConfig:
    """Extended bot configuration."""
    base: BotConfig = field(default_factory=BotConfig)
    
    mode: str = BotMode.MODERATE
    strategies_enabled: List[str] = field(default_factory=lambda: ["mean_reversion", "momentum"])
    use_ml_predictions: bool = True
    use_ensemble: bool = True
    adaptive_params: bool = True
    
    min_signal_confidence: float = 0.6
    position_sizing_method: str = "kelly"  # fixed, kelly, volatility
    max_positions: int = 3
    
    trailing_stop_enabled: bool = True
    trailing_stop_percent: float = 5.0
    dynamic_stop_loss: bool = True


class EnhancedTradingBot:
    """
    Advanced trading bot with multiple strategies, ML integration,
    and sophisticated order management.
    """
    
    def __init__(
        self,
        bot_id: int,
        client: PolymarketClient,
        order_manager: OrderManager,
        risk_manager: RiskManager,
        logger: TradeLogger,
        bot_config: Optional[EnhancedBotConfig] = None
    ):
        self.bot_id = bot_id
        self.client = client
        self.order_manager = order_manager
        self.risk_manager = risk_manager
        self.logger = logger
        self.config = bot_config or EnhancedBotConfig()
        
        # Strategy components
        self.strategy_ensemble = StrategyEnsemble()
        self.ml_predictor = EnsemblePredictor()
        self.param_tuner = AdaptiveParameterTuner({
            "min_confidence": self.config.min_signal_confidence,
            "stake_multiplier": self.config.base.stake_multiplier
        })
        
        # Risk analyzer
        self.risk_analyzer = RiskAnalyzer()
        
        # State
        self._running = False
        self._current_stake = self.config.base.start_stake
        self._current_streak = 0
        self._positions: Dict[str, ManagedOrder] = {}
        self._assigned_tokens: List[str] = []
        self._task: Optional[asyncio.Task] = None
        
        # Performance tracking
        self._total_trades = 0
        self._wins = 0
        self._losses = 0
        self._total_pnl = 0.0
        self._recent_returns: List[float] = []
        
        # Register event handlers
        self._register_events()
    
    def _register_events(self):
        """Register event handlers."""
        event_bus.subscribe(EventType.KILL_SWITCH_ACTIVATED, self._on_kill_switch)
        event_bus.subscribe(EventType.PRICE_UPDATE, self._on_price_update)
    
    async def _on_kill_switch(self, event: Event):
        """Handle kill switch activation."""
        self._running = False
        await self._close_all_positions("Kill switch activated")
    
    async def _on_price_update(self, event: Event):
        """Handle price updates for trailing stops."""
        if not self._positions:
            return
        
        token_id = event.data.get("token_id")
        if token_id not in self._positions:
            return
        
        current_price = event.data.get("price", 0)
        await self._check_trailing_stops(token_id, current_price)
    
    def assign_tokens(self, token_ids: List[str]):
        """Assign tokens for this bot to monitor."""
        self._assigned_tokens = token_ids
    
    async def start(self):
        """Start the bot."""
        self._running = True
        self._task = asyncio.create_task(self._trading_loop())
        
        await event_bus.publish(Event(
            event_type=EventType.BOT_STARTED,
            source=f"bot_{self.bot_id}",
            data={"bot_id": self.bot_id}
        ))
        
        self.logger.logger.info(f"Enhanced Bot {self.bot_id} started with strategies: {self.config.strategies_enabled}")
    
    async def stop(self):
        """Stop the bot."""
        self._running = False
        
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        
        await self._close_all_positions("Bot stopped")
        await self._save_snapshot()
        
        await event_bus.publish(Event(
            event_type=EventType.BOT_STOPPED,
            source=f"bot_{self.bot_id}",
            data={"bot_id": self.bot_id, "total_pnl": self._total_pnl}
        ))
    
    async def _trading_loop(self):
        """Main trading loop."""
        while self._running:
            try:
                if self.risk_manager.is_killed:
                    await asyncio.sleep(5)
                    continue
                
                # Monitor existing positions
                await self._monitor_positions()
                
                # Look for new opportunities if we have capacity
                if len(self._positions) < self.config.max_positions:
                    await self._scan_for_opportunities()
                
                # Update ML models with recent data
                if self.config.use_ml_predictions:
                    await self._update_ml_models()
                
                await asyncio.sleep(0.5)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.logger.error(f"Bot {self.bot_id} error: {e}")
                await asyncio.sleep(1)
    
    async def _scan_for_opportunities(self):
        """Scan assigned tokens for trading opportunities."""
        for token_id in self._assigned_tokens:
            if token_id in self._positions:
                continue
            
            # Get price history
            history = self.client.get_price_history(token_id, 300)
            if len(history) < 30:
                continue
            
            # Get signals from multiple sources
            signals = await self._collect_signals(token_id, history)
            
            # Evaluate and potentially execute
            if signals:
                best_signal = self._select_best_signal(signals)
                if best_signal and best_signal.confidence >= self.config.min_signal_confidence:
                    await self._execute_signal(best_signal)
    
    async def _collect_signals(self, token_id: str, history) -> List[TradingSignal]:
        """Collect signals from all enabled sources."""
        signals = []
        
        # Strategy ensemble signal
        if self.config.use_ensemble:
            ensemble_signal = self.strategy_ensemble.get_consensus_signal(history)
            if ensemble_signal and ensemble_signal.is_actionable:
                signals.append(ensemble_signal)
        
        # Individual strategy signals
        for strategy_name in self.config.strategies_enabled:
            strategy = self.strategy_ensemble.get_strategy(strategy_name)
            if strategy:
                signal = strategy.analyze(history)
                if signal and signal.is_actionable:
                    signals.append(signal)
        
        # ML prediction
        if self.config.use_ml_predictions:
            prediction = self.ml_predictor.predict(history)
            if prediction.confidence > 0.6:
                ml_signal = TradingSignal(
                    strategy_name="ml_ensemble",
                    signal_type=SignalType.BUY if prediction.direction == "UP" else SignalType.SELL,
                    token_id=token_id,
                    confidence=prediction.confidence,
                    metadata={"predicted_change": prediction.predicted_change}
                )
                signals.append(ml_signal)
        
        return signals
    
    def _select_best_signal(self, signals: List[TradingSignal]) -> Optional[TradingSignal]:
        """Select the best signal from multiple candidates."""
        if not signals:
            return None
        
        # Weight signals by strategy performance
        weighted_signals = []
        for signal in signals:
            weight = 1.0
            
            # Adjust weight based on strategy win rate
            perf = self.strategy_ensemble.get_performance_report()
            if signal.strategy_name in perf:
                weight *= 0.5 + perf[signal.strategy_name].get("win_rate", 0.5)
            
            # ML signals get bonus if they agree with other signals
            if signal.strategy_name == "ml_ensemble":
                agreeing = sum(1 for s in signals if s.is_buy == signal.is_buy)
                weight *= 1 + (agreeing - 1) * 0.1
            
            weighted_signals.append((signal, weight * signal.confidence))
        
        # Select highest weighted signal
        return max(weighted_signals, key=lambda x: x[1])[0]
    
    async def _execute_signal(self, signal: TradingSignal):
        """Execute a trading signal."""
        # Check risk allowance
        stake = self._calculate_position_size(signal)
        allowed, reason = await self.risk_manager.can_place_bet(self.bot_id, stake)
        
        if not allowed:
            self.logger.logger.warning(f"Bot {self.bot_id}: Trade blocked - {reason}")
            return
        
        # Calculate stop loss and take profit
        current_price = await self.client.get_price(signal.token_id)
        stop_loss, take_profit = self._calculate_exit_levels(signal, current_price)
        
        # Select execution strategy based on conditions
        exec_strategy = self._select_execution_strategy(signal, stake)
        
        try:
            # Submit order through order manager
            order = await self.order_manager.submit_order(
                token_id=signal.token_id,
                side=OrderSide.BUY if signal.is_buy else OrderSide.SELL,
                size=stake,
                bot_id=self.bot_id,
                strategy=signal.strategy_name,
                execution_strategy=exec_strategy,
                stop_loss=stop_loss,
                take_profit=take_profit,
                expires_in_seconds=300
            )
            
            # Track position
            self._positions[signal.token_id] = order
            
            # Register with risk manager
            await self.risk_manager.register_bet(self.bot_id, stake)
            
            # Log trade
            await self._log_trade_entry(signal, order, stake, current_price)
            
            self.logger.logger.info(
                f"Bot {self.bot_id}: Opened {signal.signal_type.value} position "
                f"via {signal.strategy_name} @ ${stake:.2f}"
            )
            
        except Exception as e:
            self.logger.logger.error(f"Bot {self.bot_id}: Trade execution failed - {e}")
    
    def _calculate_position_size(self, signal: TradingSignal) -> float:
        """Calculate position size based on configured method."""
        base_stake = self._current_stake
        
        if self.config.position_sizing_method == "kelly":
            # Kelly criterion based on recent performance
            if self._total_trades > 20:
                win_rate = self._wins / self._total_trades
                avg_win = sum(r for r in self._recent_returns if r > 0) / max(1, len([r for r in self._recent_returns if r > 0]))
                avg_loss = abs(sum(r for r in self._recent_returns if r < 0) / max(1, len([r for r in self._recent_returns if r < 0])))
                
                if avg_loss > 0:
                    kelly = self.risk_analyzer.kelly_criterion(win_rate, avg_win, avg_loss)
                    base_stake = max(self.config.base.start_stake, base_stake * kelly * 2)
        
        elif self.config.position_sizing_method == "volatility":
            # Adjust based on signal confidence
            base_stake *= 0.5 + signal.confidence * 0.5
        
        # Apply mode multiplier
        mode_multipliers = {
            BotMode.CONSERVATIVE: 0.5,
            BotMode.MODERATE: 1.0,
            BotMode.AGGRESSIVE: 1.5
        }
        base_stake *= mode_multipliers.get(self.config.mode, 1.0)
        
        # Cap at max stake
        return min(base_stake, self.config.base.max_stake)
    
    def _calculate_exit_levels(
        self,
        signal: TradingSignal,
        current_price: float
    ) -> tuple[Optional[float], Optional[float]]:
        """Calculate stop loss and take profit levels."""
        if self.config.dynamic_stop_loss:
            # Dynamic based on volatility
            volatility = 0.05  # Placeholder
            stop_distance = max(0.02, volatility * 2)
            profit_distance = max(0.03, volatility * 3)
        else:
            stop_distance = 0.05
            profit_distance = 0.10
        
        if signal.is_buy:
            stop_loss = current_price * (1 - stop_distance)
            take_profit = current_price * (1 + profit_distance)
        else:
            stop_loss = current_price * (1 + stop_distance)
            take_profit = current_price * (1 - profit_distance)
        
        return stop_loss, take_profit
    
    def _select_execution_strategy(
        self,
        signal: TradingSignal,
        stake: float
    ) -> ExecutionStrategy:
        """Select appropriate execution strategy."""
        if signal.signal_type in (SignalType.STRONG_BUY, SignalType.STRONG_SELL):
            return ExecutionStrategy.MARKET  # Urgent
        
        if stake > 50:
            return ExecutionStrategy.ICEBERG  # Large order
        
        if signal.confidence < 0.7:
            return ExecutionStrategy.LIMIT  # Less confident, be patient
        
        return ExecutionStrategy.ADAPTIVE
    
    async def _monitor_positions(self):
        """Monitor open positions for exit conditions."""
        for token_id, order in list(self._positions.items()):
            try:
                current_price = await self.client.get_price(token_id)
                
                # Check stop loss / take profit
                if await self._check_exit_conditions(order, current_price):
                    await self._close_position(token_id, current_price, "Exit condition met")
                
                # Check position timeout
                if order.age_seconds > 600:  # 10 minutes
                    await self._close_position(token_id, current_price, "Timeout")
                    
            except Exception as e:
                self.logger.logger.error(f"Position monitoring error: {e}")
    
    async def _check_exit_conditions(self, order: ManagedOrder, current_price: float) -> bool:
        """Check if exit conditions are met."""
        entry_price = order.average_fill_price or order.price or current_price
        
        if order.side == OrderSide.BUY:
            # Stop loss
            if order.stop_loss and current_price <= order.stop_loss:
                return True
            # Take profit
            if order.take_profit and current_price >= order.take_profit:
                return True
        else:
            if order.stop_loss and current_price >= order.stop_loss:
                return True
            if order.take_profit and current_price <= order.take_profit:
                return True
        
        return False
    
    async def _check_trailing_stops(self, token_id: str, current_price: float):
        """Update trailing stops."""
        if not self.config.trailing_stop_enabled:
            return
        
        order = self._positions.get(token_id)
        if not order:
            return
        
        entry_price = order.average_fill_price or order.price or current_price
        trail_percent = self.config.trailing_stop_percent / 100
        
        if order.side == OrderSide.BUY:
            # Move stop loss up as price rises
            new_stop = current_price * (1 - trail_percent)
            if order.stop_loss is None or new_stop > order.stop_loss:
                order.stop_loss = new_stop
        else:
            # Move stop loss down as price falls
            new_stop = current_price * (1 + trail_percent)
            if order.stop_loss is None or new_stop < order.stop_loss:
                order.stop_loss = new_stop
    
    async def _close_position(self, token_id: str, current_price: float, reason: str):
        """Close a position."""
        order = self._positions.pop(token_id, None)
        if not order:
            return
        
        entry_price = order.average_fill_price or order.price or current_price
        stake = order.size
        
        # Calculate P&L
        if order.side == OrderSide.BUY:
            pnl = (current_price - entry_price) / entry_price * stake
        else:
            pnl = (entry_price - current_price) / entry_price * stake
        
        won = pnl > 0
        
        # Update risk manager
        await self.risk_manager.record_result(self.bot_id, stake, won, pnl)
        
        # Update bot state
        self._total_trades += 1
        self._total_pnl += pnl
        self._recent_returns.append(pnl)
        if len(self._recent_returns) > 50:
            self._recent_returns.pop(0)
        
        if won:
            self._wins += 1
            self._current_streak += 1
            
            # Check max streak
            if self._current_streak >= self.config.base.max_streak:
                profit_pocketed = self._calculate_streak_profit()
                self._reset_streak()
                self.logger.logger.info(f"Bot {self.bot_id}: Max streak! Pocketed ${profit_pocketed:.2f}")
            else:
                # Double stake for next bet
                self._current_stake = min(
                    self._current_stake * self.config.base.stake_multiplier,
                    self.config.base.max_stake
                )
        else:
            self._losses += 1
            self._reset_streak()
        
        # Record outcome for strategy learning
        self.strategy_ensemble.record_outcome(order.strategy, won)
        
        # Update param tuner
        if self.config.adaptive_params:
            self.param_tuner.record_trade(
                {"min_confidence": self.config.min_signal_confidence},
                pnl
            )
        
        # Log trade
        await self._log_trade_exit(order, current_price, pnl, reason)
        
        # Save to database
        db.insert_trade(DBTradeRecord(
            timestamp=datetime.now().isoformat(),
            bot_id=self.bot_id,
            token_id=token_id,
            action="CLOSE",
            side=order.side.value,
            stake=stake,
            entry_price=entry_price,
            exit_price=current_price,
            pnl=pnl,
            result="WIN" if won else "LOSS",
            streak=self._current_streak,
            strategy=order.strategy,
            hold_time_seconds=order.age_seconds,
            notes=reason
        ))
        
        self.logger.logger.info(
            f"Bot {self.bot_id}: Closed position - {'WIN' if won else 'LOSS'} ${pnl:.2f} ({reason})"
        )
    
    async def _close_all_positions(self, reason: str):
        """Close all open positions."""
        for token_id in list(self._positions.keys()):
            try:
                current_price = await self.client.get_price(token_id)
                await self._close_position(token_id, current_price, reason)
            except Exception as e:
                self.logger.logger.error(f"Error closing position: {e}")
    
    def _calculate_streak_profit(self) -> float:
        """Calculate profit from current streak."""
        profit = 0
        stake = self.config.base.start_stake
        for _ in range(self._current_streak):
            profit += stake * 0.9
            stake *= self.config.base.stake_multiplier
        return profit
    
    def _reset_streak(self):
        """Reset stake and streak."""
        self._current_stake = self.config.base.start_stake
        self._current_streak = 0
    
    async def _log_trade_entry(self, signal: TradingSignal, order: ManagedOrder, stake: float, price: float):
        """Log trade entry."""
        record = TradeRecord(
            timestamp=datetime.now().isoformat(),
            bot_id=self.bot_id,
            event_id="",
            token_id=signal.token_id,
            action="OPEN",
            stake=stake,
            price=price,
            result="PENDING",
            streak=self._current_streak,
            daily_pnl=self.risk_manager.daily_pnl,
            notes=f"Strategy: {signal.strategy_name}, Confidence: {signal.confidence:.2f}"
        )
        await self.logger.log_trade_async(record, notify=True)
    
    async def _log_trade_exit(self, order: ManagedOrder, exit_price: float, pnl: float, reason: str):
        """Log trade exit."""
        record = TradeRecord(
            timestamp=datetime.now().isoformat(),
            bot_id=self.bot_id,
            event_id="",
            token_id=order.token_id,
            action="CLOSE",
            stake=order.size,
            price=exit_price,
            result="WIN" if pnl > 0 else "LOSS",
            streak=self._current_streak,
            daily_pnl=self.risk_manager.daily_pnl,
            notes=f"P&L: ${pnl:.2f}, Reason: {reason}"
        )
        await self.logger.log_trade_async(record, notify=True)
    
    async def _update_ml_models(self):
        """Update ML models with recent data."""
        for token_id in self._assigned_tokens:
            history = self.client.get_price_history(token_id, 300)
            if len(history) >= 60:
                # Get actual price change
                future_change = (history[-1].price - history[-30].price) / history[-30].price
                self.ml_predictor.add_observation(history[:-30], future_change)
    
    async def _save_snapshot(self):
        """Save bot state snapshot to database."""
        snapshot = BotSnapshot(
            timestamp=datetime.now().isoformat(),
            bot_id=self.bot_id,
            state="STOPPED",
            current_stake=self._current_stake,
            current_streak=self._current_streak,
            strategy=",".join(self.config.strategies_enabled),
            total_pnl=self._total_pnl,
            win_rate=self._wins / self._total_trades if self._total_trades > 0 else 0
        )
        db.insert_bot_snapshot(snapshot)
    
    def get_status(self) -> dict:
        """Get current bot status."""
        return {
            "bot_id": self.bot_id,
            "running": self._running,
            "mode": self.config.mode,
            "strategies": self.config.strategies_enabled,
            "current_stake": self._current_stake,
            "current_streak": self._current_streak,
            "positions": len(self._positions),
            "stats": {
                "total_trades": self._total_trades,
                "wins": self._wins,
                "losses": self._losses,
                "win_rate": self._wins / self._total_trades if self._total_trades > 0 else 0,
                "total_pnl": self._total_pnl
            }
        }
