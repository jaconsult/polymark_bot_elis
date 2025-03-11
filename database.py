"""
Database module for persistent storage using SQLite.
Stores trades, bot states, market data, and performance metrics.
"""
import sqlite3
import json
import asyncio
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from contextlib import contextmanager
import threading


@dataclass
class TradeRecord:
    """Database trade record."""
    id: Optional[int] = None
    timestamp: str = ""
    bot_id: int = 0
    event_id: str = ""
    token_id: str = ""
    action: str = ""
    side: str = ""
    stake: float = 0.0
    entry_price: float = 0.0
    exit_price: float = 0.0
    pnl: float = 0.0
    result: str = ""
    streak: int = 0
    strategy: str = ""
    confidence: float = 0.0
    hold_time_seconds: float = 0.0
    notes: str = ""


@dataclass
class MarketSnapshot:
    """Market data snapshot for historical analysis."""
    id: Optional[int] = None
    timestamp: str = ""
    token_id: str = ""
    price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    spread: float = 0.0
    volume: float = 0.0
    volatility: float = 0.0


@dataclass
class BotSnapshot:
    """Bot state snapshot for recovery and analysis."""
    id: Optional[int] = None
    timestamp: str = ""
    bot_id: int = 0
    state: str = ""
    current_stake: float = 0.0
    current_streak: int = 0
    strategy: str = ""
    total_pnl: float = 0.0
    win_rate: float = 0.0


class Database:
    """
    SQLite database manager for the trading system.
    Thread-safe with connection pooling.
    """
    
    def __init__(self, db_path: str = "data/trading_bot.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_database()
    
    @contextmanager
    def _get_connection(self):
        """Get thread-local database connection."""
        if not hasattr(self._local, 'connection'):
            self._local.connection = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False
            )
            self._local.connection.row_factory = sqlite3.Row
        
        try:
            yield self._local.connection
        except Exception:
            self._local.connection.rollback()
            raise
    
    def _init_database(self):
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Trades table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bot_id INTEGER NOT NULL,
                    event_id TEXT,
                    token_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    side TEXT,
                    stake REAL NOT NULL,
                    entry_price REAL,
                    exit_price REAL,
                    pnl REAL DEFAULT 0,
                    result TEXT,
                    streak INTEGER DEFAULT 0,
                    strategy TEXT,
                    confidence REAL,
                    hold_time_seconds REAL,
                    notes TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Market snapshots table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS market_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    token_id TEXT NOT NULL,
                    price REAL NOT NULL,
                    bid REAL,
                    ask REAL,
                    spread REAL,
                    volume REAL,
                    volatility REAL
                )
            """)
            
            # Bot snapshots table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS bot_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    bot_id INTEGER NOT NULL,
                    state TEXT,
                    current_stake REAL,
                    current_streak INTEGER,
                    strategy TEXT,
                    total_pnl REAL,
                    win_rate REAL
                )
            """)
            
            # Performance metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS performance_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    metric_type TEXT NOT NULL,
                    bot_id INTEGER,
                    strategy TEXT,
                    value REAL NOT NULL,
                    metadata TEXT
                )
            """)
            
            # Strategy parameters table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS strategy_params (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    strategy_name TEXT NOT NULL UNIQUE,
                    parameters TEXT NOT NULL,
                    performance_score REAL DEFAULT 0,
                    last_updated TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes for performance
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_timestamp ON trades(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_bot ON trades(bot_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_trades_strategy ON trades(strategy)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_market_token ON market_snapshots(token_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_metrics_type ON performance_metrics(metric_type)")
            
            conn.commit()
    
    def insert_trade(self, trade: TradeRecord) -> int:
        """Insert a trade record."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO trades (
                    timestamp, bot_id, event_id, token_id, action, side,
                    stake, entry_price, exit_price, pnl, result, streak,
                    strategy, confidence, hold_time_seconds, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                trade.timestamp, trade.bot_id, trade.event_id, trade.token_id,
                trade.action, trade.side, trade.stake, trade.entry_price,
                trade.exit_price, trade.pnl, trade.result, trade.streak,
                trade.strategy, trade.confidence, trade.hold_time_seconds, trade.notes
            ))
            conn.commit()
            return cursor.lastrowid
    
    def insert_market_snapshot(self, snapshot: MarketSnapshot) -> int:
        """Insert a market snapshot."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO market_snapshots (
                    timestamp, token_id, price, bid, ask, spread, volume, volatility
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                snapshot.timestamp, snapshot.token_id, snapshot.price,
                snapshot.bid, snapshot.ask, snapshot.spread,
                snapshot.volume, snapshot.volatility
            ))
            conn.commit()
            return cursor.lastrowid
    
    def insert_bot_snapshot(self, snapshot: BotSnapshot) -> int:
        """Insert a bot state snapshot."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO bot_snapshots (
                    timestamp, bot_id, state, current_stake, current_streak,
                    strategy, total_pnl, win_rate
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                snapshot.timestamp, snapshot.bot_id, snapshot.state,
                snapshot.current_stake, snapshot.current_streak,
                snapshot.strategy, snapshot.total_pnl, snapshot.win_rate
            ))
            conn.commit()
            return cursor.lastrowid
    
    def insert_metric(
        self,
        metric_type: str,
        value: float,
        bot_id: Optional[int] = None,
        strategy: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> int:
        """Insert a performance metric."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO performance_metrics (
                    timestamp, metric_type, bot_id, strategy, value, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(), metric_type, bot_id, strategy,
                value, json.dumps(metadata) if metadata else None
            ))
            conn.commit()
            return cursor.lastrowid
    
    def get_trades(
        self,
        bot_id: Optional[int] = None,
        strategy: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: int = 1000
    ) -> List[Dict]:
        """Query trades with optional filters."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            query = "SELECT * FROM trades WHERE 1=1"
            params = []
            
            if bot_id is not None:
                query += " AND bot_id = ?"
                params.append(bot_id)
            
            if strategy:
                query += " AND strategy = ?"
                params.append(strategy)
            
            if start_time:
                query += " AND timestamp >= ?"
                params.append(start_time)
            
            if end_time:
                query += " AND timestamp <= ?"
                params.append(end_time)
            
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            
            cursor.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
    
    def get_market_history(
        self,
        token_id: str,
        hours: int = 24
    ) -> List[Dict]:
        """Get market price history."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
            
            cursor.execute("""
                SELECT * FROM market_snapshots
                WHERE token_id = ? AND timestamp >= ?
                ORDER BY timestamp ASC
            """, (token_id, cutoff))
            
            return [dict(row) for row in cursor.fetchall()]
    
    def get_strategy_performance(self, strategy: str) -> Dict:
        """Get performance summary for a strategy."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    COUNT(*) as total_trades,
                    SUM(CASE WHEN result = 'WIN' THEN 1 ELSE 0 END) as wins,
                    SUM(CASE WHEN result = 'LOSS' THEN 1 ELSE 0 END) as losses,
                    SUM(pnl) as total_pnl,
                    AVG(pnl) as avg_pnl,
                    MAX(streak) as max_streak,
                    AVG(hold_time_seconds) as avg_hold_time,
                    AVG(confidence) as avg_confidence
                FROM trades
                WHERE strategy = ?
            """, (strategy,))
            
            row = cursor.fetchone()
            if row:
                result = dict(row)
                total = result['wins'] + result['losses']
                result['win_rate'] = (result['wins'] / total * 100) if total > 0 else 0
                return result
            return {}
    
    def get_daily_stats(self, date: Optional[str] = None) -> Dict:
        """Get daily trading statistics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            if date is None:
                date = datetime.now().strftime("%Y-%m-%d")
            
            cursor.execute("""
                SELECT 
                    COUNT(*) as total_trades,
                    SUM(CASE WHEN result = 'WIN' THEN 1 ELSE 0 END) as wins,
                    SUM(pnl) as total_pnl,
                    SUM(stake) as total_volume,
                    COUNT(DISTINCT bot_id) as active_bots,
                    COUNT(DISTINCT strategy) as strategies_used
                FROM trades
                WHERE date(timestamp) = ?
            """, (date,))
            
            return dict(cursor.fetchone())
    
    def save_strategy_params(self, strategy_name: str, params: dict, score: float = 0):
        """Save or update strategy parameters."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO strategy_params (
                    strategy_name, parameters, performance_score, last_updated
                ) VALUES (?, ?, ?, ?)
            """, (strategy_name, json.dumps(params), score, datetime.now().isoformat()))
            conn.commit()
    
    def get_strategy_params(self, strategy_name: str) -> Optional[dict]:
        """Load strategy parameters."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT parameters FROM strategy_params WHERE strategy_name = ?",
                (strategy_name,)
            )
            row = cursor.fetchone()
            if row:
                return json.loads(row['parameters'])
            return None
    
    def cleanup_old_data(self, days: int = 30):
        """Remove data older than specified days."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cutoff = (datetime.now() - timedelta(days=days)).isoformat()
            
            cursor.execute("DELETE FROM market_snapshots WHERE timestamp < ?", (cutoff,))
            cursor.execute("DELETE FROM bot_snapshots WHERE timestamp < ?", (cutoff,))
            
            conn.commit()


# Global database instance
db = Database()
