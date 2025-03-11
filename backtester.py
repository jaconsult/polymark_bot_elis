"""
Backtesting engine for strategy evaluation.
Simulates historical trading with realistic conditions.
"""
import asyncio
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Callable, Tuple
from enum import Enum
import statistics
import json

from strategies import BaseStrategy, TradingSignal, SignalType, StrategyEnsemble
from analytics import PerformanceAnalyzer, PerformanceMetrics
from polymarket_client import PriceUpdate
from database import db


class FillModel(Enum):
    """Order fill simulation models."""
    INSTANT = "instant"           # Immediate fill at signal price
    SLIPPAGE = "slippage"         # Apply slippage model
    PARTIAL = "partial"           # Partial fills possible
    REALISTIC = "realistic"       # Full simulation with latency


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 10000.0
    commission_rate: float = 0.001  # 0.1%
    slippage_model: FillModel = FillModel.SLIPPAGE
    slippage_bps: float = 5.0      # Basis points
    max_position_size: float = 0.1  # 10% of capital
    enable_shorting: bool = True
    latency_ms: int = 50
    
    # Risk settings
    stop_loss_pct: Optional[float] = 5.0
    take_profit_pct: Optional[float] = 10.0
    max_drawdown_pct: float = 20.0
    
    # Time settings
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None


@dataclass
class SimulatedTrade:
    """A simulated trade during backtesting."""
    entry_time: datetime
    exit_time: Optional[datetime]
    token_id: str
    side: str  # "LONG" or "SHORT"
    entry_price: float
    exit_price: float = 0.0
    size: float = 0.0
    pnl: float = 0.0
    commission: float = 0.0
    slippage: float = 0.0
    signal_confidence: float = 0.0
    strategy: str = ""
    exit_reason: str = ""


@dataclass
class BacktestResult:
    """Results from a backtest run."""
    config: BacktestConfig
    strategy_name: str
    start_date: datetime
    end_date: datetime
    
    # Performance
    total_return: float = 0.0
    total_return_pct: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    
    # Risk metrics
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    profit_factor: float = 0.0
    
    # Detailed data
    trades: List[SimulatedTrade] = field(default_factory=list)
    equity_curve: List[Tuple[datetime, float]] = field(default_factory=list)
    metrics: Optional[PerformanceMetrics] = None


class MarketDataGenerator:
    """
    Generates synthetic or loads historical market data.
    """
    
    def __init__(self):
        self._data_cache: Dict[str, List[PriceUpdate]] = {}
    
    def generate_synthetic(
        self,
        token_id: str,
        start_date: datetime,
        end_date: datetime,
        initial_price: float = 0.5,
        volatility: float = 0.02,
        trend: float = 0.0,
        interval_seconds: int = 1
    ) -> List[PriceUpdate]:
        """Generate synthetic price data with realistic properties."""
        data = []
        current_price = initial_price
        current_time = start_date
        
        # Parameters for mean-reverting process
        mean_price = initial_price
        reversion_speed = 0.1
        
        while current_time <= end_date:
            # Ornstein-Uhlenbeck process with trend
            dt = interval_seconds / 86400  # Convert to days
            
            # Mean reversion component
            reversion = reversion_speed * (mean_price - current_price) * dt
            
            # Random walk component
            random_move = volatility * random.gauss(0, 1) * (dt ** 0.5)
            
            # Trend component
            trend_move = trend * dt
            
            # Update price
            current_price = max(0.01, min(0.99, current_price + reversion + random_move + trend_move))
            
            # Generate bid/ask spread
            spread = volatility * 0.1 * random.uniform(0.5, 1.5)
            bid = current_price - spread / 2
            ask = current_price + spread / 2
            
            # Generate volume
            base_volume = 1000
            volume = base_volume * random.uniform(0.5, 2.0)
            
            data.append(PriceUpdate(
                token_id=token_id,
                price=current_price,
                timestamp=current_time,
                bid=bid,
                ask=ask,
                volume=volume
            ))
            
            current_time += timedelta(seconds=interval_seconds)
        
        self._data_cache[token_id] = data
        return data
    
    def generate_regime_switching(
        self,
        token_id: str,
        start_date: datetime,
        end_date: datetime,
        initial_price: float = 0.5
    ) -> List[PriceUpdate]:
        """Generate data with regime switching (trending/ranging)."""
        data = []
        current_price = initial_price
        current_time = start_date
        
        # Regime parameters
        regimes = ["trending_up", "trending_down", "ranging", "volatile"]
        current_regime = random.choice(regimes)
        regime_duration = timedelta(minutes=random.randint(15, 60))
        regime_start = start_date
        
        while current_time <= end_date:
            # Check for regime change
            if current_time - regime_start > regime_duration:
                current_regime = random.choice(regimes)
                regime_duration = timedelta(minutes=random.randint(15, 60))
                regime_start = current_time
            
            # Generate price based on regime
            if current_regime == "trending_up":
                change = random.uniform(0, 0.003)
            elif current_regime == "trending_down":
                change = random.uniform(-0.003, 0)
            elif current_regime == "ranging":
                change = random.uniform(-0.001, 0.001)
            else:  # volatile
                change = random.uniform(-0.005, 0.005)
            
            current_price = max(0.01, min(0.99, current_price + change))
            
            spread = 0.005 if current_regime != "volatile" else 0.01
            
            data.append(PriceUpdate(
                token_id=token_id,
                price=current_price,
                timestamp=current_time,
                bid=current_price - spread / 2,
                ask=current_price + spread / 2,
                volume=random.uniform(500, 2000)
            ))
            
            current_time += timedelta(seconds=1)
        
        return data
    
    def load_historical(self, token_id: str, days: int = 30) -> List[PriceUpdate]:
        """Load historical data from database."""
        snapshots = db.get_market_history(token_id, hours=days * 24)
        
        return [
            PriceUpdate(
                token_id=s['token_id'],
                price=s['price'],
                timestamp=datetime.fromisoformat(s['timestamp']),
                bid=s.get('bid', s['price'] - 0.001),
                ask=s.get('ask', s['price'] + 0.001),
                volume=s.get('volume', 0)
            )
            for s in snapshots
        ]


class BacktestEngine:
    """
    Main backtesting engine for strategy evaluation.
    """
    
    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.data_generator = MarketDataGenerator()
        self._current_capital = self.config.initial_capital
        self._peak_capital = self.config.initial_capital
        self._positions: Dict[str, SimulatedTrade] = {}
        self._closed_trades: List[SimulatedTrade] = []
        self._equity_history: List[Tuple[datetime, float]] = []
    
    def run(
        self,
        strategy: BaseStrategy,
        price_data: List[PriceUpdate],
        warmup_periods: int = 100
    ) -> BacktestResult:
        """
        Run backtest on provided price data.
        
        Args:
            strategy: Trading strategy to test
            price_data: Historical price data
            warmup_periods: Number of periods for indicator warmup
        """
        self._reset()
        
        if len(price_data) <= warmup_periods:
            raise ValueError("Insufficient data for backtesting")
        
        result = BacktestResult(
            config=self.config,
            strategy_name=strategy.name,
            start_date=price_data[warmup_periods].timestamp,
            end_date=price_data[-1].timestamp
        )
        
        # Main simulation loop
        for i in range(warmup_periods, len(price_data)):
            current = price_data[i]
            history = price_data[max(0, i - 200):i + 1]
            
            # Update existing positions
            self._update_positions(current)
            
            # Check for stop-loss / take-profit
            self._check_exit_conditions(current)
            
            # Check drawdown limit
            if self._check_drawdown_limit():
                break
            
            # Get strategy signal
            signal = strategy.analyze(history)
            
            # Execute signal
            if signal and signal.is_actionable:
                self._execute_signal(signal, current)
            
            # Record equity
            equity = self._calculate_equity(current)
            self._equity_history.append((current.timestamp, equity))
        
        # Close remaining positions
        if price_data:
            self._close_all_positions(price_data[-1])
        
        # Calculate results
        result = self._compile_results(result, strategy.name)
        
        return result
    
    def run_optimization(
        self,
        strategy_class: type,
        param_grid: Dict[str, List],
        price_data: List[PriceUpdate],
        metric: str = "sharpe_ratio"
    ) -> Tuple[Dict, BacktestResult]:
        """
        Optimize strategy parameters using grid search.
        
        Args:
            strategy_class: Strategy class to optimize
            param_grid: Dictionary of parameter names to lists of values
            price_data: Price data for backtesting
            metric: Optimization target metric
        
        Returns:
            Tuple of (best_params, best_result)
        """
        best_params = {}
        best_result = None
        best_metric_value = float('-inf')
        
        # Generate parameter combinations
        param_names = list(param_grid.keys())
        param_values = list(param_grid.values())
        
        combinations = self._generate_combinations(param_values)
        
        for combo in combinations:
            params = dict(zip(param_names, combo))
            
            # Create strategy with these parameters
            strategy = strategy_class(params=params)
            
            # Run backtest
            self._reset()
            result = self.run(strategy, price_data)
            
            # Get metric value
            metric_value = getattr(result.metrics, metric, 0) if result.metrics else 0
            
            if metric_value > best_metric_value:
                best_metric_value = metric_value
                best_params = params
                best_result = result
        
        return best_params, best_result
    
    def walk_forward_analysis(
        self,
        strategy_class: type,
        param_grid: Dict[str, List],
        price_data: List[PriceUpdate],
        train_periods: int,
        test_periods: int,
        step_periods: int
    ) -> List[BacktestResult]:
        """
        Perform walk-forward optimization and testing.
        
        Divides data into rolling train/test windows.
        """
        results = []
        
        i = 0
        while i + train_periods + test_periods <= len(price_data):
            train_data = price_data[i:i + train_periods]
            test_data = price_data[i + train_periods:i + train_periods + test_periods]
            
            # Optimize on training data
            best_params, _ = self.run_optimization(
                strategy_class, param_grid, train_data
            )
            
            # Test on out-of-sample data
            strategy = strategy_class(params=best_params)
            self._reset()
            result = self.run(strategy, test_data, warmup_periods=min(50, len(test_data) // 4))
            results.append(result)
            
            i += step_periods
        
        return results
    
    def monte_carlo_simulation(
        self,
        strategy: BaseStrategy,
        price_data: List[PriceUpdate],
        num_simulations: int = 1000
    ) -> Dict:
        """
        Run Monte Carlo simulation to assess strategy robustness.
        
        Shuffles trade returns to estimate distribution of outcomes.
        """
        # First run the actual backtest
        base_result = self.run(strategy, price_data)
        
        if not base_result.trades:
            return {"error": "No trades to simulate"}
        
        # Get trade returns
        trade_returns = [t.pnl for t in base_result.trades]
        
        # Run simulations
        final_equities = []
        max_drawdowns = []
        
        for _ in range(num_simulations):
            # Shuffle returns
            shuffled = random.sample(trade_returns, len(trade_returns))
            
            # Calculate equity curve
            equity = self.config.initial_capital
            peak = equity
            max_dd = 0
            
            for ret in shuffled:
                equity += ret
                peak = max(peak, equity)
                dd = (peak - equity) / peak if peak > 0 else 0
                max_dd = max(max_dd, dd)
            
            final_equities.append(equity)
            max_drawdowns.append(max_dd)
        
        # Calculate statistics
        return {
            "median_equity": statistics.median(final_equities),
            "mean_equity": statistics.mean(final_equities),
            "std_equity": statistics.stdev(final_equities),
            "percentile_5": sorted(final_equities)[int(0.05 * num_simulations)],
            "percentile_95": sorted(final_equities)[int(0.95 * num_simulations)],
            "median_max_dd": statistics.median(max_drawdowns),
            "worst_max_dd": max(max_drawdowns),
            "probability_profit": sum(1 for e in final_equities if e > self.config.initial_capital) / num_simulations
        }
    
    def _reset(self):
        """Reset engine state for new backtest."""
        self._current_capital = self.config.initial_capital
        self._peak_capital = self.config.initial_capital
        self._positions.clear()
        self._closed_trades.clear()
        self._equity_history.clear()
    
    def _execute_signal(self, signal: TradingSignal, current: PriceUpdate):
        """Execute a trading signal."""
        # Check if we already have a position in this token
        if signal.token_id in self._positions:
            return
        
        # Calculate position size
        max_size = self._current_capital * self.config.max_position_size
        size = max_size * signal.confidence
        
        # Apply slippage
        slippage = self._calculate_slippage(current.price, signal.is_buy)
        entry_price = current.price + slippage if signal.is_buy else current.price - slippage
        
        # Calculate commission
        commission = size * self.config.commission_rate
        
        # Create trade
        trade = SimulatedTrade(
            entry_time=current.timestamp,
            exit_time=None,
            token_id=signal.token_id,
            side="LONG" if signal.is_buy else "SHORT",
            entry_price=entry_price,
            size=size,
            commission=commission,
            slippage=abs(slippage) * size / entry_price if entry_price > 0 else 0,
            signal_confidence=signal.confidence,
            strategy=signal.strategy_name
        )
        
        self._positions[signal.token_id] = trade
        self._current_capital -= commission
    
    def _calculate_slippage(self, price: float, is_buy: bool) -> float:
        """Calculate slippage based on fill model."""
        if self.config.slippage_model == FillModel.INSTANT:
            return 0
        
        slippage_pct = self.config.slippage_bps / 10000
        base_slippage = price * slippage_pct
        
        # Add randomness for realistic model
        if self.config.slippage_model == FillModel.REALISTIC:
            base_slippage *= random.uniform(0.5, 1.5)
        
        return base_slippage if is_buy else -base_slippage
    
    def _update_positions(self, current: PriceUpdate):
        """Update P&L for open positions."""
        for token_id, trade in self._positions.items():
            if trade.token_id == current.token_id:
                if trade.side == "LONG":
                    trade.pnl = (current.price - trade.entry_price) / trade.entry_price * trade.size
                else:
                    trade.pnl = (trade.entry_price - current.price) / trade.entry_price * trade.size
    
    def _check_exit_conditions(self, current: PriceUpdate):
        """Check stop-loss and take-profit conditions."""
        to_close = []
        
        for token_id, trade in self._positions.items():
            if trade.token_id != current.token_id:
                continue
            
            price_change_pct = abs(current.price - trade.entry_price) / trade.entry_price * 100
            
            # Stop loss
            if self.config.stop_loss_pct:
                if trade.side == "LONG" and current.price < trade.entry_price * (1 - self.config.stop_loss_pct / 100):
                    trade.exit_reason = "STOP_LOSS"
                    to_close.append(token_id)
                elif trade.side == "SHORT" and current.price > trade.entry_price * (1 + self.config.stop_loss_pct / 100):
                    trade.exit_reason = "STOP_LOSS"
                    to_close.append(token_id)
            
            # Take profit
            if self.config.take_profit_pct:
                if trade.side == "LONG" and current.price > trade.entry_price * (1 + self.config.take_profit_pct / 100):
                    trade.exit_reason = "TAKE_PROFIT"
                    to_close.append(token_id)
                elif trade.side == "SHORT" and current.price < trade.entry_price * (1 - self.config.take_profit_pct / 100):
                    trade.exit_reason = "TAKE_PROFIT"
                    to_close.append(token_id)
        
        for token_id in to_close:
            self._close_position(token_id, current)
    
    def _close_position(self, token_id: str, current: PriceUpdate):
        """Close a position."""
        if token_id not in self._positions:
            return
        
        trade = self._positions.pop(token_id)
        
        # Apply exit slippage
        slippage = self._calculate_slippage(current.price, trade.side == "SHORT")
        trade.exit_price = current.price + slippage
        trade.exit_time = current.timestamp
        
        # Calculate final P&L
        if trade.side == "LONG":
            trade.pnl = (trade.exit_price - trade.entry_price) / trade.entry_price * trade.size
        else:
            trade.pnl = (trade.entry_price - trade.exit_price) / trade.entry_price * trade.size
        
        trade.pnl -= trade.commission  # Subtract commission
        
        self._current_capital += trade.pnl
        self._closed_trades.append(trade)
    
    def _close_all_positions(self, current: PriceUpdate):
        """Close all open positions."""
        for token_id in list(self._positions.keys()):
            trade = self._positions[token_id]
            trade.exit_reason = "END_OF_BACKTEST"
            self._close_position(token_id, current)
    
    def _check_drawdown_limit(self) -> bool:
        """Check if drawdown limit is exceeded."""
        self._peak_capital = max(self._peak_capital, self._current_capital)
        drawdown = (self._peak_capital - self._current_capital) / self._peak_capital * 100
        return drawdown >= self.config.max_drawdown_pct
    
    def _calculate_equity(self, current: PriceUpdate) -> float:
        """Calculate current total equity."""
        unrealized_pnl = sum(
            t.pnl for t in self._positions.values()
        )
        return self._current_capital + unrealized_pnl
    
    def _compile_results(self, result: BacktestResult, strategy_name: str) -> BacktestResult:
        """Compile final backtest results."""
        result.trades = self._closed_trades.copy()
        result.equity_curve = self._equity_history.copy()
        result.total_trades = len(self._closed_trades)
        
        if not self._closed_trades:
            return result
        
        # Calculate returns
        result.total_return = self._current_capital - self.config.initial_capital
        result.total_return_pct = result.total_return / self.config.initial_capital * 100
        
        # Win/loss counts
        result.winning_trades = sum(1 for t in self._closed_trades if t.pnl > 0)
        result.losing_trades = sum(1 for t in self._closed_trades if t.pnl <= 0)
        
        # Use PerformanceAnalyzer for detailed metrics
        analyzer = PerformanceAnalyzer()
        trade_dicts = [
            {
                'timestamp': t.entry_time.isoformat(),
                'pnl': t.pnl,
                'hold_time_seconds': (t.exit_time - t.entry_time).total_seconds() if t.exit_time else 0
            }
            for t in self._closed_trades
        ]
        analyzer.load_trades(trade_dicts)
        result.metrics = analyzer.calculate_metrics()
        
        result.max_drawdown = result.metrics.max_drawdown
        result.sharpe_ratio = result.metrics.sharpe_ratio
        result.sortino_ratio = result.metrics.sortino_ratio
        result.profit_factor = result.metrics.profit_factor
        
        return result
    
    def _generate_combinations(self, arrays: List[List]) -> List[List]:
        """Generate all combinations of parameter values."""
        if not arrays:
            return [[]]
        
        result = []
        for value in arrays[0]:
            for combo in self._generate_combinations(arrays[1:]):
                result.append([value] + combo)
        
        return result


def run_quick_backtest(strategy_name: str, days: int = 7) -> BacktestResult:
    """Convenience function to run a quick backtest."""
    from strategies import MeanReversionStrategy, MomentumStrategy
    
    strategies = {
        "mean_reversion": MeanReversionStrategy,
        "momentum": MomentumStrategy
    }
    
    if strategy_name not in strategies:
        raise ValueError(f"Unknown strategy: {strategy_name}")
    
    engine = BacktestEngine()
    data_gen = MarketDataGenerator()
    
    # Generate synthetic data
    price_data = data_gen.generate_regime_switching(
        "test_token",
        datetime.now() - timedelta(days=days),
        datetime.now()
    )
    
    strategy = strategies[strategy_name]()
    return engine.run(strategy, price_data)
