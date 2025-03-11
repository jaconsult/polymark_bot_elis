"""
Configuration settings for the Polymarket 20-Bot Arbitrage System.
"""
import os
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


@dataclass
class BotConfig:
    """Configuration for individual bot behavior."""
    start_stake: float = 5.0
    max_streak: int = 4
    stake_multiplier: float = 2.0
    
    @property
    def max_stake(self) -> float:
        """Calculate maximum stake at max streak."""
        stake = self.start_stake
        for _ in range(self.max_streak - 1):
            stake *= self.stake_multiplier
        return stake  # $80 with defaults


@dataclass
class SwingConfig:
    """Configuration for swing detection."""
    min_swing_percent: float = 10.0
    max_swing_percent: float = 15.0
    lookback_seconds: int = 300  # 5 minutes
    reversion_threshold: float = 0.6  # 60% probability threshold for betting


@dataclass
class RiskConfig:
    """Risk management configuration."""
    daily_risk_cap: float = 1600.0
    max_bots: int = 20
    daily_loss_limit: float = 500.0
    max_open_positions: int = 20
    position_timeout_seconds: int = 600  # 10 minutes max per position


@dataclass
class APIConfig:
    """Polymarket API configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("POLYMARKET_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("POLYMARKET_API_SECRET", ""))
    private_key: str = field(default_factory=lambda: os.getenv("POLYMARKET_PRIVATE_KEY", ""))
    
    rest_base_url: str = "https://clob.polymarket.com"
    ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    gamma_url: str = "https://gamma-api.polymarket.com"
    
    request_timeout: float = 10.0
    max_retries: int = 3
    retry_delay: float = 1.0
    rate_limit_requests: int = 10
    rate_limit_period: float = 1.0


@dataclass
class NotificationConfig:
    """Notification settings."""
    slack_webhook_url: str = field(default_factory=lambda: os.getenv("SLACK_WEBHOOK_URL", ""))
    discord_webhook_url: str = field(default_factory=lambda: os.getenv("DISCORD_WEBHOOK_URL", ""))
    notify_on_trade: bool = True
    notify_on_error: bool = True
    notify_on_daily_limit: bool = True
    notify_on_streak: bool = True


@dataclass
class LogConfig:
    """Logging configuration."""
    log_dir: str = "logs"
    trade_log_file: str = "trade_log.csv"
    system_log_file: str = "system.log"
    log_level: str = "INFO"


@dataclass
class SystemConfig:
    """Overall system configuration."""
    bot: BotConfig = field(default_factory=BotConfig)
    swing: SwingConfig = field(default_factory=SwingConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    api: APIConfig = field(default_factory=APIConfig)
    notification: NotificationConfig = field(default_factory=NotificationConfig)
    log: LogConfig = field(default_factory=LogConfig)
    
    paper_trade: bool = field(default_factory=lambda: os.getenv("PAPER_TRADE", "true").lower() == "true")
    target_market_slug: str = "bitcoin-5-minute"
    execution_latency_target_ms: int = 200


def load_config() -> SystemConfig:
    """Load and return the system configuration."""
    return SystemConfig()


# Global config instance
config = load_config()
