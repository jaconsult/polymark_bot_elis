"""
Advanced analytics module.
Calculates performance metrics, risk measures, and trading insights.
"""
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

from database import Database, db


@dataclass
class PerformanceMetrics:
    """Comprehensive performance metrics."""
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    
    total_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    profit_factor: float = 0.0
    
    average_win: float = 0.0
    average_loss: float = 0.0
    largest_win: float = 0.0
    largest_loss: float = 0.0
    
    max_drawdown: float = 0.0
    max_drawdown_duration: timedelta = field(default_factory=timedelta)
    current_drawdown: float = 0.0
    
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    
    avg_hold_time: timedelta = field(default_factory=timedelta)
    max_consecutive_wins: int = 0
    max_consecutive_losses: int = 0
    
    expectancy: float = 0.0
    risk_reward_ratio: float = 0.0


@dataclass
class DrawdownPeriod:
    """Represents a drawdown period."""
    start_time: datetime
    end_time: Optional[datetime]
    peak_value: float
    trough_value: float
    recovery_time: Optional[datetime]
    
    @property
    def drawdown_percent(self) -> float:
        if self.peak_value == 0:
            return 0
        return (self.peak_value - self.trough_value) / self.peak_value * 100
    
    @property
    def duration(self) -> timedelta:
        end = self.end_time or datetime.now()
        return end - self.start_time


class PerformanceAnalyzer:
    """
    Comprehensive performance analysis for trading strategies.
    """
    
    def __init__(self, risk_free_rate: float = 0.02):
        self.risk_free_rate = risk_free_rate
        self._equity_curve: List[Tuple[datetime, float]] = []
        self._trades: List[Dict] = []
        self._drawdowns: List[DrawdownPeriod] = []
    
    def load_trades(self, trades: List[Dict]):
        """Load trades for analysis."""
        self._trades = sorted(trades, key=lambda x: x.get('timestamp', ''))
        self._build_equity_curve()
    
    def _build_equity_curve(self):
        """Build equity curve from trades."""
        self._equity_curve = []
        cumulative_pnl = 0
        
        for trade in self._trades:
            pnl = trade.get('pnl', 0)
            cumulative_pnl += pnl
            timestamp = datetime.fromisoformat(trade['timestamp']) if isinstance(trade['timestamp'], str) else trade['timestamp']
            self._equity_curve.append((timestamp, cumulative_pnl))
        
        self._calculate_drawdowns()
    
    def _calculate_drawdowns(self):
        """Calculate drawdown periods."""
        self._drawdowns = []
        if not self._equity_curve:
            return
        
        peak = self._equity_curve[0][1]
        peak_time = self._equity_curve[0][0]
        current_drawdown: Optional[DrawdownPeriod] = None
        
        for timestamp, equity in self._equity_curve:
            if equity > peak:
                if current_drawdown:
                    current_drawdown.end_time = timestamp
                    current_drawdown.recovery_time = timestamp
                    self._drawdowns.append(current_drawdown)
                    current_drawdown = None
                peak = equity
                peak_time = timestamp
            elif equity < peak:
                if not current_drawdown:
                    current_drawdown = DrawdownPeriod(
                        start_time=peak_time,
                        end_time=None,
                        peak_value=peak,
                        trough_value=equity,
                        recovery_time=None
                    )
                else:
                    current_drawdown.trough_value = min(current_drawdown.trough_value, equity)
        
        if current_drawdown:
            self._drawdowns.append(current_drawdown)
    
    def calculate_metrics(self) -> PerformanceMetrics:
        """Calculate all performance metrics."""
        metrics = PerformanceMetrics()
        
        if not self._trades:
            return metrics
        
        # Basic counts
        metrics.total_trades = len(self._trades)
        metrics.winning_trades = sum(1 for t in self._trades if t.get('pnl', 0) > 0)
        metrics.losing_trades = sum(1 for t in self._trades if t.get('pnl', 0) < 0)
        metrics.win_rate = metrics.winning_trades / metrics.total_trades if metrics.total_trades > 0 else 0
        
        # P&L metrics
        pnls = [t.get('pnl', 0) for t in self._trades]
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        metrics.total_pnl = sum(pnls)
        metrics.gross_profit = sum(wins)
        metrics.gross_loss = sum(losses)
        metrics.profit_factor = abs(metrics.gross_profit / metrics.gross_loss) if metrics.gross_loss != 0 else float('inf')
        
        metrics.average_win = statistics.mean(wins) if wins else 0
        metrics.average_loss = statistics.mean(losses) if losses else 0
        metrics.largest_win = max(wins) if wins else 0
        metrics.largest_loss = min(losses) if losses else 0
        
        # Drawdown metrics
        if self._drawdowns:
            max_dd = max(self._drawdowns, key=lambda d: d.drawdown_percent)
            metrics.max_drawdown = max_dd.drawdown_percent
            metrics.max_drawdown_duration = max_dd.duration
            
            if self._drawdowns[-1].recovery_time is None:
                metrics.current_drawdown = self._drawdowns[-1].drawdown_percent
        
        # Risk-adjusted returns
        metrics.sharpe_ratio = self._calculate_sharpe_ratio(pnls)
        metrics.sortino_ratio = self._calculate_sortino_ratio(pnls)
        metrics.calmar_ratio = self._calculate_calmar_ratio()
        
        # Consecutive wins/losses
        metrics.max_consecutive_wins = self._max_consecutive(pnls, lambda x: x > 0)
        metrics.max_consecutive_losses = self._max_consecutive(pnls, lambda x: x < 0)
        
        # Hold time
        hold_times = [t.get('hold_time_seconds', 0) for t in self._trades]
        if hold_times:
            metrics.avg_hold_time = timedelta(seconds=statistics.mean(hold_times))
        
        # Expectancy and risk/reward
        metrics.expectancy = self._calculate_expectancy(metrics)
        metrics.risk_reward_ratio = abs(metrics.average_win / metrics.average_loss) if metrics.average_loss != 0 else 0
        
        return metrics
    
    def _calculate_sharpe_ratio(self, returns: List[float], periods: int = 252) -> float:
        """Calculate annualized Sharpe ratio."""
        if len(returns) < 2:
            return 0
        
        avg_return = statistics.mean(returns)
        std_return = statistics.stdev(returns)
        
        if std_return == 0:
            return 0
        
        daily_rf = self.risk_free_rate / periods
        sharpe = (avg_return - daily_rf) / std_return
        return sharpe * math.sqrt(periods)
    
    def _calculate_sortino_ratio(self, returns: List[float], periods: int = 252) -> float:
        """Calculate Sortino ratio (only considers downside volatility)."""
        if len(returns) < 2:
            return 0
        
        avg_return = statistics.mean(returns)
        downside_returns = [r for r in returns if r < 0]
        
        if not downside_returns:
            return float('inf')
        
        downside_std = statistics.stdev(downside_returns) if len(downside_returns) > 1 else abs(downside_returns[0])
        
        if downside_std == 0:
            return 0
        
        daily_rf = self.risk_free_rate / periods
        sortino = (avg_return - daily_rf) / downside_std
        return sortino * math.sqrt(periods)
    
    def _calculate_calmar_ratio(self) -> float:
        """Calculate Calmar ratio (return / max drawdown)."""
        if not self._equity_curve or not self._drawdowns:
            return 0
        
        total_return = self._equity_curve[-1][1] if self._equity_curve else 0
        max_dd = max(d.drawdown_percent for d in self._drawdowns) if self._drawdowns else 0
        
        if max_dd == 0:
            return float('inf') if total_return > 0 else 0
        
        return (total_return / max_dd) * 100
    
    def _max_consecutive(self, values: List[float], condition) -> int:
        """Calculate maximum consecutive values meeting condition."""
        max_count = 0
        current_count = 0
        
        for v in values:
            if condition(v):
                current_count += 1
                max_count = max(max_count, current_count)
            else:
                current_count = 0
        
        return max_count
    
    def _calculate_expectancy(self, metrics: PerformanceMetrics) -> float:
        """Calculate mathematical expectancy per trade."""
        return (metrics.win_rate * metrics.average_win) + ((1 - metrics.win_rate) * metrics.average_loss)
    
    def get_equity_curve(self) -> List[Tuple[datetime, float]]:
        """Get the equity curve."""
        return self._equity_curve.copy()
    
    def get_drawdown_periods(self) -> List[DrawdownPeriod]:
        """Get all drawdown periods."""
        return self._drawdowns.copy()


class RiskAnalyzer:
    """
    Risk analysis including VaR, position sizing, and correlation.
    """
    
    def __init__(self, initial_capital: float = 10000):
        self.initial_capital = initial_capital
    
    def calculate_var(
        self,
        returns: List[float],
        confidence: float = 0.95,
        method: str = "historical"
    ) -> float:
        """
        Calculate Value at Risk.
        
        Args:
            returns: List of returns
            confidence: Confidence level (e.g., 0.95 for 95%)
            method: 'historical' or 'parametric'
        """
        if not returns:
            return 0
        
        if method == "historical":
            sorted_returns = sorted(returns)
            index = int((1 - confidence) * len(sorted_returns))
            return abs(sorted_returns[index])
        
        elif method == "parametric":
            mean = statistics.mean(returns)
            std = statistics.stdev(returns) if len(returns) > 1 else 0
            z_score = self._get_z_score(confidence)
            return abs(mean - z_score * std)
        
        return 0
    
    def _get_z_score(self, confidence: float) -> float:
        """Get z-score for confidence level."""
        z_scores = {
            0.90: 1.28,
            0.95: 1.65,
            0.99: 2.33
        }
        return z_scores.get(confidence, 1.65)
    
    def calculate_cvar(self, returns: List[float], confidence: float = 0.95) -> float:
        """Calculate Conditional VaR (Expected Shortfall)."""
        if not returns:
            return 0
        
        sorted_returns = sorted(returns)
        cutoff = int((1 - confidence) * len(sorted_returns))
        tail = sorted_returns[:cutoff + 1]
        
        return abs(statistics.mean(tail)) if tail else 0
    
    def kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """
        Calculate optimal position size using Kelly Criterion.
        
        Returns fraction of capital to risk.
        """
        if avg_loss == 0:
            return 0
        
        win_loss_ratio = abs(avg_win / avg_loss)
        kelly = win_rate - ((1 - win_rate) / win_loss_ratio)
        
        # Apply half-Kelly for safety
        return max(0, kelly * 0.5)
    
    def calculate_position_size(
        self,
        capital: float,
        risk_percent: float,
        stop_loss_percent: float
    ) -> float:
        """Calculate position size based on risk parameters."""
        risk_amount = capital * (risk_percent / 100)
        
        if stop_loss_percent == 0:
            return 0
        
        return risk_amount / (stop_loss_percent / 100)
    
    def calculate_correlation(self, returns1: List[float], returns2: List[float]) -> float:
        """Calculate correlation between two return series."""
        if len(returns1) != len(returns2) or len(returns1) < 2:
            return 0
        
        mean1 = statistics.mean(returns1)
        mean2 = statistics.mean(returns2)
        std1 = statistics.stdev(returns1)
        std2 = statistics.stdev(returns2)
        
        if std1 == 0 or std2 == 0:
            return 0
        
        covariance = sum((r1 - mean1) * (r2 - mean2) for r1, r2 in zip(returns1, returns2)) / (len(returns1) - 1)
        
        return covariance / (std1 * std2)


class MarketAnalyzer:
    """
    Market microstructure analysis.
    """
    
    def __init__(self):
        self._price_history: Dict[str, List[Tuple[datetime, float]]] = defaultdict(list)
    
    def add_price(self, token_id: str, timestamp: datetime, price: float):
        """Add a price observation."""
        self._price_history[token_id].append((timestamp, price))
        
        # Keep only last 24 hours
        cutoff = datetime.now() - timedelta(hours=24)
        self._price_history[token_id] = [
            (t, p) for t, p in self._price_history[token_id]
            if t > cutoff
        ]
    
    def calculate_volatility(self, token_id: str, window_minutes: int = 60) -> float:
        """Calculate rolling volatility."""
        if token_id not in self._price_history:
            return 0
        
        cutoff = datetime.now() - timedelta(minutes=window_minutes)
        prices = [p for t, p in self._price_history[token_id] if t > cutoff]
        
        if len(prices) < 2:
            return 0
        
        returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
        return statistics.stdev(returns) if returns else 0
    
    def calculate_momentum(self, token_id: str, window_minutes: int = 15) -> float:
        """Calculate price momentum."""
        if token_id not in self._price_history:
            return 0
        
        cutoff = datetime.now() - timedelta(minutes=window_minutes)
        prices = [p for t, p in self._price_history[token_id] if t > cutoff]
        
        if len(prices) < 2:
            return 0
        
        return (prices[-1] - prices[0]) / prices[0]
    
    def calculate_liquidity_score(self, spread: float, volume: float, avg_volume: float) -> float:
        """Calculate market liquidity score (0-100)."""
        spread_score = max(0, 100 - spread * 1000)  # Lower spread = higher score
        volume_score = min(100, (volume / avg_volume) * 50) if avg_volume > 0 else 50
        
        return (spread_score + volume_score) / 2
    
    def detect_regime(self, token_id: str) -> str:
        """Detect current market regime."""
        volatility = self.calculate_volatility(token_id, 60)
        momentum = self.calculate_momentum(token_id, 30)
        
        if volatility > 0.05:
            if abs(momentum) > 0.03:
                return "TRENDING_VOLATILE"
            return "RANGING_VOLATILE"
        else:
            if abs(momentum) > 0.02:
                return "TRENDING_CALM"
            return "RANGING_CALM"
    
    def get_support_resistance(self, token_id: str) -> Tuple[float, float]:
        """Identify support and resistance levels."""
        if token_id not in self._price_history:
            return (0, 0)
        
        prices = [p for _, p in self._price_history[token_id]]
        
        if len(prices) < 10:
            return (min(prices), max(prices)) if prices else (0, 0)
        
        # Simple pivots
        sorted_prices = sorted(prices)
        support = statistics.median(sorted_prices[:len(sorted_prices)//3])
        resistance = statistics.median(sorted_prices[2*len(sorted_prices)//3:])
        
        return (support, resistance)


class AnalyticsDashboard:
    """
    Central analytics dashboard combining all analyzers.
    """
    
    def __init__(self, database: Optional[Database] = None):
        self.db = database or db
        self.performance = PerformanceAnalyzer()
        self.risk = RiskAnalyzer()
        self.market = MarketAnalyzer()
    
    def refresh(self, days: int = 30):
        """Refresh analytics with recent data."""
        start_date = (datetime.now() - timedelta(days=days)).isoformat()
        trades = self.db.get_trades(start_time=start_date)
        self.performance.load_trades(trades)
    
    def get_full_report(self) -> Dict:
        """Generate comprehensive analytics report."""
        metrics = self.performance.calculate_metrics()
        
        # Get return series for risk calculations
        returns = [t.get('pnl', 0) for t in self.performance._trades]
        
        return {
            "performance": {
                "total_trades": metrics.total_trades,
                "win_rate": f"{metrics.win_rate:.1%}",
                "total_pnl": f"${metrics.total_pnl:.2f}",
                "profit_factor": f"{metrics.profit_factor:.2f}",
                "sharpe_ratio": f"{metrics.sharpe_ratio:.2f}",
                "sortino_ratio": f"{metrics.sortino_ratio:.2f}",
                "max_drawdown": f"{metrics.max_drawdown:.1%}",
                "expectancy": f"${metrics.expectancy:.2f}",
                "risk_reward": f"{metrics.risk_reward_ratio:.2f}"
            },
            "risk": {
                "var_95": f"${self.risk.calculate_var(returns, 0.95):.2f}",
                "cvar_95": f"${self.risk.calculate_cvar(returns, 0.95):.2f}",
                "kelly_fraction": f"{self.risk.kelly_criterion(metrics.win_rate, metrics.average_win, metrics.average_loss):.1%}"
            },
            "streaks": {
                "max_consecutive_wins": metrics.max_consecutive_wins,
                "max_consecutive_losses": metrics.max_consecutive_losses,
                "current_drawdown": f"{metrics.current_drawdown:.1%}"
            },
            "timing": {
                "avg_hold_time": str(metrics.avg_hold_time),
                "largest_win": f"${metrics.largest_win:.2f}",
                "largest_loss": f"${metrics.largest_loss:.2f}"
            }
        }
