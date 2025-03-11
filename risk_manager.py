"""
Risk management module with kill switch and exposure tracking.
Enforces daily limits and provides emergency shutdown capability.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, Optional, Callable, List
from enum import Enum

from config import config, RiskConfig
from trade_logger import TradeLogger


class RiskStatus(Enum):
    OK = "OK"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    KILLED = "KILLED"


@dataclass
class BotExposure:
    """Track individual bot exposure and performance."""
    bot_id: int
    current_stake: float = 0.0
    daily_pnl: float = 0.0
    total_trades: int = 0
    wins: int = 0
    losses: int = 0
    current_streak: int = 0
    best_streak: int = 0
    last_trade_time: Optional[datetime] = None


@dataclass
class SystemExposure:
    """Track overall system exposure."""
    total_exposure: float = 0.0
    daily_pnl: float = 0.0
    total_trades: int = 0
    active_positions: int = 0
    bot_exposures: Dict[int, BotExposure] = field(default_factory=dict)
    
    def reset_daily(self):
        """Reset daily counters."""
        self.daily_pnl = 0.0
        self.total_trades = 0
        for exposure in self.bot_exposures.values():
            exposure.daily_pnl = 0.0
            exposure.total_trades = 0
            exposure.wins = 0
            exposure.losses = 0


class RiskManager:
    """
    Centralized risk management for the trading system.
    
    Responsibilities:
    - Track total exposure across all bots
    - Enforce daily risk caps
    - Provide kill switch functionality
    - Monitor individual bot performance
    """
    
    def __init__(
        self,
        risk_config: Optional[RiskConfig] = None,
        logger: Optional[TradeLogger] = None
    ):
        self.config = risk_config or config.risk
        self.logger = logger
        self._exposure = SystemExposure()
        self._kill_switch_active = False
        self._status = RiskStatus.OK
        self._last_reset_date: Optional[date] = None
        self._kill_callbacks: List[Callable] = []
        self._lock = asyncio.Lock()
    
    @property
    def is_killed(self) -> bool:
        """Check if kill switch is active."""
        return self._kill_switch_active
    
    @property
    def status(self) -> RiskStatus:
        """Get current risk status."""
        return self._status
    
    @property
    def total_exposure(self) -> float:
        """Get total current exposure."""
        return self._exposure.total_exposure
    
    @property
    def daily_pnl(self) -> float:
        """Get daily P&L."""
        return self._exposure.daily_pnl
    
    def register_kill_callback(self, callback: Callable):
        """Register a callback to be called when kill switch is triggered."""
        self._kill_callbacks.append(callback)
    
    async def activate_kill_switch(self, reason: str = "Manual trigger"):
        """
        Activate the kill switch - immediately stop all trading.
        """
        async with self._lock:
            self._kill_switch_active = True
            self._status = RiskStatus.KILLED
        
        if self.logger:
            await self.logger.send_alert(
                "KILL SWITCH ACTIVATED",
                f"Reason: {reason}\nAll trading halted immediately.",
                "CRITICAL"
            )
        
        # Notify all registered callbacks
        for callback in self._kill_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback()
                else:
                    callback()
            except Exception:
                pass
    
    def deactivate_kill_switch(self):
        """Deactivate the kill switch (requires explicit action)."""
        self._kill_switch_active = False
        self._update_status()
    
    def _update_status(self):
        """Update risk status based on current exposure."""
        if self._kill_switch_active:
            self._status = RiskStatus.KILLED
            return
        
        exposure_ratio = self._exposure.total_exposure / self.config.daily_risk_cap
        loss_ratio = abs(min(0, self._exposure.daily_pnl)) / self.config.daily_loss_limit
        
        if exposure_ratio >= 0.95 or loss_ratio >= 0.95:
            self._status = RiskStatus.CRITICAL
        elif exposure_ratio >= 0.8 or loss_ratio >= 0.8:
            self._status = RiskStatus.WARNING
        else:
            self._status = RiskStatus.OK
    
    async def check_daily_reset(self):
        """Check if we need to reset daily counters."""
        today = date.today()
        if self._last_reset_date != today:
            async with self._lock:
                self._exposure.reset_daily()
                self._last_reset_date = today
                if not self._kill_switch_active:
                    self._status = RiskStatus.OK
    
    async def can_place_bet(self, bot_id: int, stake: float) -> tuple[bool, str]:
        """
        Check if a bot can place a bet of the given stake.
        
        Returns: (allowed, reason)
        """
        await self.check_daily_reset()
        
        if self._kill_switch_active:
            return False, "Kill switch is active"
        
        # Check daily exposure cap
        if self._exposure.total_exposure + stake > self.config.daily_risk_cap:
            return False, f"Would exceed daily cap (${self.config.daily_risk_cap})"
        
        # Check daily loss limit
        if self._exposure.daily_pnl < -self.config.daily_loss_limit:
            return False, f"Daily loss limit reached (${self.config.daily_loss_limit})"
        
        # Check max open positions
        if self._exposure.active_positions >= self.config.max_open_positions:
            return False, f"Max open positions reached ({self.config.max_open_positions})"
        
        return True, "OK"
    
    async def register_bet(self, bot_id: int, stake: float) -> bool:
        """Register a new bet, updating exposure tracking."""
        allowed, reason = await self.can_place_bet(bot_id, stake)
        if not allowed:
            return False
        
        async with self._lock:
            self._exposure.total_exposure += stake
            self._exposure.active_positions += 1
            self._exposure.total_trades += 1
            
            if bot_id not in self._exposure.bot_exposures:
                self._exposure.bot_exposures[bot_id] = BotExposure(bot_id=bot_id)
            
            bot_exp = self._exposure.bot_exposures[bot_id]
            bot_exp.current_stake = stake
            bot_exp.total_trades += 1
            bot_exp.last_trade_time = datetime.now()
        
        self._update_status()
        await self._check_thresholds()
        
        return True
    
    async def record_result(
        self,
        bot_id: int,
        stake: float,
        won: bool,
        pnl: float
    ):
        """Record the result of a bet."""
        async with self._lock:
            self._exposure.total_exposure -= stake
            self._exposure.active_positions = max(0, self._exposure.active_positions - 1)
            self._exposure.daily_pnl += pnl
            
            if bot_id in self._exposure.bot_exposures:
                bot_exp = self._exposure.bot_exposures[bot_id]
                bot_exp.current_stake = 0
                bot_exp.daily_pnl += pnl
                
                if won:
                    bot_exp.wins += 1
                    bot_exp.current_streak += 1
                    bot_exp.best_streak = max(bot_exp.best_streak, bot_exp.current_streak)
                else:
                    bot_exp.losses += 1
                    bot_exp.current_streak = 0
        
        self._update_status()
        await self._check_thresholds()
    
    async def _check_thresholds(self):
        """Check if any risk thresholds are breached."""
        # Auto-kill on critical thresholds
        if self._exposure.daily_pnl < -self.config.daily_loss_limit:
            await self.activate_kill_switch("Daily loss limit breached")
            return
        
        if self._exposure.total_exposure > self.config.daily_risk_cap:
            await self.activate_kill_switch("Daily risk cap exceeded")
            return
        
        # Send warnings
        if self._status == RiskStatus.WARNING and self.logger:
            await self.logger.send_daily_limit_alert(
                self._exposure.total_exposure,
                self._exposure.daily_pnl
            )
    
    def get_bot_exposure(self, bot_id: int) -> Optional[BotExposure]:
        """Get exposure details for a specific bot."""
        return self._exposure.bot_exposures.get(bot_id)
    
    def get_system_stats(self) -> dict:
        """Get overall system statistics."""
        bot_exposures = self._exposure.bot_exposures
        
        total_wins = sum(b.wins for b in bot_exposures.values())
        total_losses = sum(b.losses for b in bot_exposures.values())
        
        return {
            "status": self._status.value,
            "kill_switch": self._kill_switch_active,
            "total_exposure": self._exposure.total_exposure,
            "daily_pnl": self._exposure.daily_pnl,
            "active_positions": self._exposure.active_positions,
            "total_trades": self._exposure.total_trades,
            "wins": total_wins,
            "losses": total_losses,
            "win_rate": (total_wins / (total_wins + total_losses) * 100) if (total_wins + total_losses) > 0 else 0,
            "active_bots": len([b for b in bot_exposures.values() if b.current_stake > 0]),
            "best_streak": max((b.best_streak for b in bot_exposures.values()), default=0)
        }
    
    async def get_health_report(self) -> str:
        """Generate a health report for the risk system."""
        stats = self.get_system_stats()
        
        return (
            f"=== Risk Manager Health Report ===\n"
            f"Status: {stats['status']}\n"
            f"Kill Switch: {'ACTIVE' if stats['kill_switch'] else 'inactive'}\n"
            f"Total Exposure: ${stats['total_exposure']:.2f} / ${self.config.daily_risk_cap:.2f}\n"
            f"Daily P&L: ${stats['daily_pnl']:.2f}\n"
            f"Active Positions: {stats['active_positions']}\n"
            f"Total Trades: {stats['total_trades']}\n"
            f"Win Rate: {stats['win_rate']:.1f}%\n"
            f"================================="
        )
