"""
Bot manager for coordinating multiple trading bots.
Handles bot lifecycle, market assignment, and system orchestration.
"""
import asyncio
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass

from config import config
from polymarket_client import PolymarketClient, Market
from swing_detector import SwingDetector
from risk_manager import RiskManager
from trade_logger import TradeLogger
from bot import TradingBot, BotState


@dataclass
class SystemStatus:
    """Overall system status."""
    running: bool
    paper_mode: bool
    active_bots: int
    total_bots: int
    active_positions: int
    daily_pnl: float
    total_exposure: float
    risk_status: str
    uptime_seconds: float


class BotManager:
    """
    Manages a swarm of trading bots.
    
    Responsibilities:
    - Initialize and manage bot instances
    - Assign markets/tokens to bots
    - Coordinate system startup and shutdown
    - Monitor overall system health
    - Provide centralized control
    """
    
    def __init__(
        self,
        num_bots: int = 20,
        paper_trade: bool = True
    ):
        self.num_bots = num_bots
        self.paper_trade = paper_trade
        
        # Core components
        self.client: Optional[PolymarketClient] = None
        self.swing_detector: Optional[SwingDetector] = None
        self.risk_manager: Optional[RiskManager] = None
        self.logger: Optional[TradeLogger] = None
        
        # Bot instances
        self.bots: Dict[int, TradingBot] = {}
        
        # State
        self._running = False
        self._start_time: Optional[datetime] = None
        self._markets: List[Market] = []
        self._monitor_task: Optional[asyncio.Task] = None
    
    async def initialize(self):
        """Initialize all system components."""
        print(f"Initializing Polymarket 20-Bot Arbitrage System...")
        print(f"Mode: {'PAPER TRADING' if self.paper_trade else 'LIVE TRADING'}")
        
        # Update config for paper trading mode
        config.paper_trade = self.paper_trade
        
        # Initialize logger first
        self.logger = TradeLogger()
        await self.logger.start()
        self.logger.logger.info("Trade logger initialized")
        
        # Initialize API client
        self.client = PolymarketClient()
        await self.client.start()
        self.logger.logger.info("Polymarket client initialized")
        
        # Initialize swing detector
        self.swing_detector = SwingDetector(self.client)
        self.logger.logger.info("Swing detector initialized")
        
        # Initialize risk manager
        self.risk_manager = RiskManager(logger=self.logger)
        self.risk_manager.register_kill_callback(self._on_kill_switch)
        self.logger.logger.info("Risk manager initialized")
        
        # Fetch available markets
        await self._fetch_markets()
        
        # Create bots
        self._create_bots()
        
        print(f"System initialized with {len(self.bots)} bots")
        print(f"Found {len(self._markets)} Bitcoin markets")
    
    async def _fetch_markets(self):
        """Fetch and filter available Bitcoin 5-minute markets."""
        try:
            all_markets = await self.client.get_bitcoin_5min_markets()
            
            # Filter for active markets
            self._markets = [m for m in all_markets if m.active]
            
            self.logger.logger.info(f"Found {len(self._markets)} active Bitcoin markets")
            
            if not self._markets:
                # Create mock market for testing
                self.logger.logger.warning("No markets found, using mock data for paper trading")
                self._markets = [
                    Market(
                        condition_id="mock_btc_5min",
                        question="Will BTC go up in the next 5 minutes?",
                        tokens=[
                            {"token_id": "mock_yes_token", "outcome": "YES"},
                            {"token_id": "mock_no_token", "outcome": "NO"}
                        ],
                        active=True
                    )
                ]
        except Exception as e:
            self.logger.logger.error(f"Failed to fetch markets: {e}")
            self._markets = []
    
    def _create_bots(self):
        """Create bot instances."""
        for i in range(self.num_bots):
            bot = TradingBot(
                bot_id=i + 1,
                client=self.client,
                swing_detector=self.swing_detector,
                risk_manager=self.risk_manager,
                logger=self.logger
            )
            self.bots[i + 1] = bot
        
        self.logger.logger.info(f"Created {len(self.bots)} trading bots")
    
    def _assign_tokens_to_bots(self):
        """Assign market tokens to bots for monitoring."""
        if not self._markets:
            self.logger.logger.warning("No markets available for assignment")
            return
        
        # Get all token IDs from markets
        token_ids = []
        for market in self._markets:
            if market.yes_token_id:
                token_ids.append(market.yes_token_id)
        
        # Distribute tokens across bots (round-robin)
        for bot_id, bot in self.bots.items():
            if token_ids:
                token_idx = (bot_id - 1) % len(token_ids)
                bot.assign_token(token_ids[token_idx])
        
        self.logger.logger.info(f"Assigned {len(token_ids)} tokens across {len(self.bots)} bots")
    
    async def start(self):
        """Start the trading system."""
        if self._running:
            self.logger.logger.warning("System already running")
            return
        
        self._running = True
        self._start_time = datetime.now()
        
        # Assign tokens to bots
        self._assign_tokens_to_bots()
        
        # Subscribe to price updates
        token_ids = [bot._assigned_token for bot in self.bots.values() if bot._assigned_token]
        token_ids = list(set(token_ids))  # Remove duplicates
        
        if token_ids:
            await self.client.subscribe_to_prices(token_ids)
            self.logger.logger.info(f"Subscribed to {len(token_ids)} price feeds")
        
        # Start all bots
        start_tasks = [bot.start() for bot in self.bots.values()]
        await asyncio.gather(*start_tasks)
        
        # Start monitoring loop
        self._monitor_task = asyncio.create_task(self._monitoring_loop())
        
        self.logger.logger.info("All bots started")
        await self.logger.send_alert(
            "System Started",
            f"{'Paper' if self.paper_trade else 'Live'} trading started with {len(self.bots)} bots",
            "INFO"
        )
    
    async def stop(self):
        """Stop the trading system gracefully."""
        if not self._running:
            return
        
        self._running = False
        
        # Stop monitoring
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
        
        # Stop all bots
        stop_tasks = [bot.stop() for bot in self.bots.values()]
        await asyncio.gather(*stop_tasks)
        
        # Stop swing detector
        if self.swing_detector:
            await self.swing_detector.stop_monitoring()
        
        # Stop client
        if self.client:
            await self.client.stop()
        
        # Send final summary
        stats = self.risk_manager.get_system_stats()
        await self.logger.send_daily_summary(stats)
        
        # Stop logger last
        if self.logger:
            await self.logger.stop()
        
        print("System stopped gracefully")
    
    async def _on_kill_switch(self):
        """Handle kill switch activation."""
        self.logger.logger.critical("Kill switch activated - stopping all bots")
        
        # Stop all bots immediately
        for bot in self.bots.values():
            bot._running = False
            bot._state = BotState.STOPPED
    
    async def _monitoring_loop(self):
        """Periodic monitoring of system health."""
        while self._running:
            try:
                # Log system status every 5 minutes
                await asyncio.sleep(300)
                
                status = self.get_status()
                self.logger.logger.info(
                    f"System Status: {status.active_bots}/{status.total_bots} bots active, "
                    f"P&L: ${status.daily_pnl:.2f}, Exposure: ${status.total_exposure:.2f}"
                )
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.logger.error(f"Monitoring error: {e}")
    
    def get_status(self) -> SystemStatus:
        """Get current system status."""
        uptime = 0.0
        if self._start_time:
            uptime = (datetime.now() - self._start_time).total_seconds()
        
        active_bots = sum(
            1 for bot in self.bots.values()
            if bot.state not in (BotState.STOPPED, BotState.IDLE)
        )
        
        positions = sum(1 for bot in self.bots.values() if bot.has_position)
        
        risk_stats = self.risk_manager.get_system_stats() if self.risk_manager else {}
        
        return SystemStatus(
            running=self._running,
            paper_mode=self.paper_trade,
            active_bots=active_bots,
            total_bots=len(self.bots),
            active_positions=positions,
            daily_pnl=risk_stats.get("daily_pnl", 0.0),
            total_exposure=risk_stats.get("total_exposure", 0.0),
            risk_status=risk_stats.get("status", "UNKNOWN"),
            uptime_seconds=uptime
        )
    
    def get_bot_status(self, bot_id: int) -> Optional[dict]:
        """Get status of a specific bot."""
        bot = self.bots.get(bot_id)
        if bot:
            return bot.get_status()
        return None
    
    def get_all_bot_statuses(self) -> List[dict]:
        """Get status of all bots."""
        return [bot.get_status() for bot in self.bots.values()]
    
    async def scale_bots(self, target_count: int):
        """Scale the number of active bots."""
        if target_count < 0 or target_count > config.risk.max_bots:
            self.logger.logger.warning(
                f"Invalid bot count: {target_count}. Must be 0-{config.risk.max_bots}"
            )
            return
        
        current_count = len(self.bots)
        
        if target_count > current_count:
            # Add more bots
            for i in range(current_count + 1, target_count + 1):
                bot = TradingBot(
                    bot_id=i,
                    client=self.client,
                    swing_detector=self.swing_detector,
                    risk_manager=self.risk_manager,
                    logger=self.logger
                )
                self.bots[i] = bot
                if self._running:
                    await bot.start()
            
            self._assign_tokens_to_bots()
            self.logger.logger.info(f"Scaled up to {len(self.bots)} bots")
            
        elif target_count < current_count:
            # Remove excess bots
            bots_to_remove = list(self.bots.keys())[target_count:]
            for bot_id in bots_to_remove:
                bot = self.bots.pop(bot_id)
                await bot.stop()
            
            self.logger.logger.info(f"Scaled down to {len(self.bots)} bots")
    
    async def trigger_kill_switch(self, reason: str = "Manual"):
        """Manually trigger the kill switch."""
        if self.risk_manager:
            await self.risk_manager.activate_kill_switch(reason)
    
    async def reset_kill_switch(self):
        """Reset the kill switch (requires explicit action)."""
        if self.risk_manager:
            self.risk_manager.deactivate_kill_switch()
            self.logger.logger.info("Kill switch deactivated")
            
            # Restart bots
            for bot in self.bots.values():
                if bot.state == BotState.STOPPED:
                    await bot.start()
    
    def print_status(self):
        """Print formatted system status to console."""
        status = self.get_status()
        
        print("\n" + "=" * 50)
        print("POLYMARKET 20-BOT ARBITRAGE SYSTEM")
        print("=" * 50)
        print(f"Mode:            {'PAPER' if status.paper_mode else 'LIVE'}")
        print(f"Running:         {'YES' if status.running else 'NO'}")
        print(f"Risk Status:     {status.risk_status}")
        print(f"Active Bots:     {status.active_bots}/{status.total_bots}")
        print(f"Open Positions:  {status.active_positions}")
        print(f"Daily P&L:       ${status.daily_pnl:.2f}")
        print(f"Total Exposure:  ${status.total_exposure:.2f}")
        print(f"Uptime:          {status.uptime_seconds/60:.1f} minutes")
        print("=" * 50 + "\n")
