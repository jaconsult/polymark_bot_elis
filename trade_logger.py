"""
Trade logging module for recording all bot activities.
Supports CSV file logging and real-time notifications.
"""
import os
import csv
import asyncio
import logging
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional, List
from pathlib import Path
from enum import Enum

import aiohttp

from config import config, LogConfig, NotificationConfig


class TradeAction(Enum):
    BUY = "BUY"
    SELL = "SELL"
    WIN = "WIN"
    LOSS = "LOSS"
    STREAK_RESET = "STREAK_RESET"
    PROFIT_POCKET = "PROFIT_POCKET"


class TradeResult(Enum):
    PENDING = "PENDING"
    WIN = "WIN"
    LOSS = "LOSS"
    CANCELLED = "CANCELLED"


@dataclass
class TradeRecord:
    """Single trade record for logging."""
    timestamp: str
    bot_id: int
    event_id: str
    token_id: str
    action: str
    stake: float
    price: float
    result: str
    streak: int
    daily_pnl: float
    notes: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)


class TradeLogger:
    """
    Handles all logging for the trading system.
    - CSV file logging for trades
    - System logging for debugging
    - Slack/Discord notifications
    """
    
    CSV_HEADERS = [
        "timestamp", "bot_id", "event_id", "token_id", "action",
        "stake", "price", "result", "streak", "daily_pnl", "notes"
    ]
    
    def __init__(
        self,
        log_config: Optional[LogConfig] = None,
        notification_config: Optional[NotificationConfig] = None
    ):
        self.log_config = log_config or config.log
        self.notification_config = notification_config or config.notification
        self._session: Optional[aiohttp.ClientSession] = None
        self._initialized = False
        
        self._setup_directories()
        self._setup_system_logger()
    
    def _setup_directories(self):
        """Create log directories if they don't exist."""
        log_dir = Path(self.log_config.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    
    def _setup_system_logger(self):
        """Configure the system logger."""
        self.logger = logging.getLogger("trading_bot")
        self.logger.setLevel(getattr(logging, self.log_config.log_level.upper()))
        
        # File handler
        log_file = Path(self.log_config.log_dir) / self.log_config.system_log_file
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    async def start(self):
        """Initialize async resources."""
        self._session = aiohttp.ClientSession()
        self._initialized = True
        self._ensure_csv_exists()
    
    async def stop(self):
        """Clean up resources."""
        if self._session:
            await self._session.close()
    
    def _ensure_csv_exists(self):
        """Create CSV file with headers if it doesn't exist."""
        csv_path = Path(self.log_config.log_dir) / self.log_config.trade_log_file
        if not csv_path.exists():
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.CSV_HEADERS)
    
    def log_trade(self, record: TradeRecord):
        """Log a trade to CSV file."""
        csv_path = Path(self.log_config.log_dir) / self.log_config.trade_log_file
        
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
            writer.writerow(record.to_dict())
        
        self.logger.info(
            f"Trade: Bot {record.bot_id} | {record.action} | "
            f"${record.stake:.2f} @ {record.price:.4f} | {record.result}"
        )
    
    async def log_trade_async(self, record: TradeRecord, notify: bool = True):
        """Log trade asynchronously with optional notification."""
        self.log_trade(record)
        
        if notify and self.notification_config.notify_on_trade:
            await self._send_trade_notification(record)
    
    async def _send_trade_notification(self, record: TradeRecord):
        """Send trade notification to Slack/Discord."""
        message = self._format_trade_message(record)
        
        tasks = []
        if self.notification_config.slack_webhook_url:
            tasks.append(self._send_slack(message))
        if self.notification_config.discord_webhook_url:
            tasks.append(self._send_discord(message))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    
    def _format_trade_message(self, record: TradeRecord) -> str:
        """Format trade record as notification message."""
        emoji = "✅" if record.result == "WIN" else "❌" if record.result == "LOSS" else "📊"
        
        return (
            f"{emoji} **Bot #{record.bot_id}** | {record.action}\n"
            f"Stake: ${record.stake:.2f} | Price: {record.price:.4f}\n"
            f"Result: {record.result} | Streak: {record.streak}\n"
            f"Daily P&L: ${record.daily_pnl:.2f}"
        )
    
    async def _send_slack(self, message: str):
        """Send notification to Slack."""
        if not self._session or not self.notification_config.slack_webhook_url:
            return
        
        try:
            payload = {"text": message}
            async with self._session.post(
                self.notification_config.slack_webhook_url,
                json=payload
            ) as resp:
                if resp.status != 200:
                    self.logger.warning(f"Slack notification failed: {resp.status}")
        except Exception as e:
            self.logger.error(f"Slack notification error: {e}")
    
    async def _send_discord(self, message: str):
        """Send notification to Discord."""
        if not self._session or not self.notification_config.discord_webhook_url:
            return
        
        try:
            payload = {"content": message}
            async with self._session.post(
                self.notification_config.discord_webhook_url,
                json=payload
            ) as resp:
                if resp.status not in (200, 204):
                    self.logger.warning(f"Discord notification failed: {resp.status}")
        except Exception as e:
            self.logger.error(f"Discord notification error: {e}")
    
    async def send_alert(self, title: str, message: str, level: str = "INFO"):
        """Send a custom alert notification."""
        formatted = f"**[{level}] {title}**\n{message}"
        
        tasks = []
        if self.notification_config.slack_webhook_url:
            tasks.append(self._send_slack(formatted))
        if self.notification_config.discord_webhook_url:
            tasks.append(self._send_discord(formatted))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        
        log_method = getattr(self.logger, level.lower(), self.logger.info)
        log_method(f"{title}: {message}")
    
    async def send_daily_summary(self, stats: dict):
        """Send daily trading summary."""
        message = (
            f"📈 **Daily Trading Summary**\n"
            f"Total Trades: {stats.get('total_trades', 0)}\n"
            f"Wins: {stats.get('wins', 0)} | Losses: {stats.get('losses', 0)}\n"
            f"Win Rate: {stats.get('win_rate', 0):.1f}%\n"
            f"Total P&L: ${stats.get('total_pnl', 0):.2f}\n"
            f"Best Streak: {stats.get('best_streak', 0)}\n"
            f"Active Bots: {stats.get('active_bots', 0)}"
        )
        
        await self.send_alert("Daily Summary", message, "INFO")
    
    async def send_streak_alert(self, bot_id: int, streak: int, profit: float):
        """Alert when a bot hits a significant streak."""
        if not self.notification_config.notify_on_streak:
            return
        
        if streak >= config.bot.max_streak:
            message = (
                f"🎯 **Bot #{bot_id} Hit Max Streak!**\n"
                f"Streak: {streak} wins\n"
                f"Profit Pocketed: ${profit:.2f}"
            )
            await self.send_alert("Max Streak", message, "INFO")
    
    async def send_error_alert(self, error: str, context: str = ""):
        """Send error notification."""
        if not self.notification_config.notify_on_error:
            return
        
        message = f"Error: {error}"
        if context:
            message += f"\nContext: {context}"
        
        await self.send_alert("Error", message, "ERROR")
    
    async def send_daily_limit_alert(self, current_exposure: float, daily_pnl: float):
        """Alert when daily limits are approached or breached."""
        if not self.notification_config.notify_on_daily_limit:
            return
        
        message = (
            f"⚠️ **Daily Limit Alert**\n"
            f"Current Exposure: ${current_exposure:.2f} / ${config.risk.daily_risk_cap:.2f}\n"
            f"Daily P&L: ${daily_pnl:.2f}"
        )
        
        await self.send_alert("Daily Limit", message, "WARNING")
    
    def get_trade_history(self, bot_id: Optional[int] = None, limit: int = 100) -> List[dict]:
        """Read recent trade history from CSV."""
        csv_path = Path(self.log_config.log_dir) / self.log_config.trade_log_file
        
        if not csv_path.exists():
            return []
        
        trades = []
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if bot_id is None or int(row.get("bot_id", -1)) == bot_id:
                    trades.append(row)
        
        return trades[-limit:]
