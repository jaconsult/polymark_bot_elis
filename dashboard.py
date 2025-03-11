"""
Web dashboard for monitoring and controlling the trading system.
Uses aiohttp for async web server.
"""
import asyncio
import json
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pathlib import Path

import aiohttp
from aiohttp import web

from config import config
from database import db
from analytics import AnalyticsDashboard


class TradingDashboard:
    """
    Web-based dashboard for the trading system.
    Provides real-time monitoring, analytics, and control.
    """
    
    def __init__(self, host: str = "0.0.0.0", port: int = 8080):
        self.host = host
        self.port = port
        self.app = web.Application()
        self._bot_manager = None
        self._analytics = AnalyticsDashboard()
        self._setup_routes()
    
    def set_bot_manager(self, manager):
        """Set the bot manager reference."""
        self._bot_manager = manager
    
    def _setup_routes(self):
        """Configure web routes."""
        self.app.router.add_get("/", self._handle_index)
        self.app.router.add_get("/api/status", self._handle_status)
        self.app.router.add_get("/api/bots", self._handle_bots)
        self.app.router.add_get("/api/bots/{bot_id}", self._handle_bot_detail)
        self.app.router.add_get("/api/trades", self._handle_trades)
        self.app.router.add_get("/api/analytics", self._handle_analytics)
        self.app.router.add_get("/api/equity", self._handle_equity)
        self.app.router.add_get("/api/strategies", self._handle_strategies)
        self.app.router.add_post("/api/kill", self._handle_kill_switch)
        self.app.router.add_post("/api/reset", self._handle_reset)
        self.app.router.add_post("/api/scale", self._handle_scale)
        self.app.router.add_get("/ws", self._handle_websocket)
    
    async def start(self):
        """Start the web server."""
        runner = web.AppRunner(self.app)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        print(f"Dashboard running at http://{self.host}:{self.port}")
    
    async def _handle_index(self, request: web.Request) -> web.Response:
        """Serve the main dashboard HTML."""
        html = self._generate_dashboard_html()
        return web.Response(text=html, content_type="text/html")
    
    async def _handle_status(self, request: web.Request) -> web.Response:
        """Get system status."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        status = self._bot_manager.get_status()
        return web.json_response({
            "running": status.running,
            "paper_mode": status.paper_mode,
            "active_bots": status.active_bots,
            "total_bots": status.total_bots,
            "active_positions": status.active_positions,
            "daily_pnl": status.daily_pnl,
            "total_exposure": status.total_exposure,
            "risk_status": status.risk_status,
            "uptime_minutes": status.uptime_seconds / 60
        })
    
    async def _handle_bots(self, request: web.Request) -> web.Response:
        """Get all bot statuses."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        bots = self._bot_manager.get_all_bot_statuses()
        return web.json_response({"bots": bots})
    
    async def _handle_bot_detail(self, request: web.Request) -> web.Response:
        """Get detailed status for a specific bot."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        bot_id = int(request.match_info["bot_id"])
        status = self._bot_manager.get_bot_status(bot_id)
        
        if not status:
            return web.json_response({"error": "Bot not found"}, status=404)
        
        # Get recent trades for this bot
        trades = db.get_trades(bot_id=bot_id, limit=20)
        status["recent_trades"] = trades
        
        return web.json_response(status)
    
    async def _handle_trades(self, request: web.Request) -> web.Response:
        """Get recent trades."""
        limit = int(request.query.get("limit", "100"))
        bot_id = request.query.get("bot_id")
        strategy = request.query.get("strategy")
        
        trades = db.get_trades(
            bot_id=int(bot_id) if bot_id else None,
            strategy=strategy,
            limit=limit
        )
        
        return web.json_response({"trades": trades, "count": len(trades)})
    
    async def _handle_analytics(self, request: web.Request) -> web.Response:
        """Get analytics report."""
        days = int(request.query.get("days", "7"))
        
        self._analytics.refresh(days=days)
        report = self._analytics.get_full_report()
        
        # Add strategy performance
        strategies = ["mean_reversion", "momentum", "volatility_breakout", "scalping"]
        strategy_perf = {}
        for strat in strategies:
            perf = db.get_strategy_performance(strat)
            if perf.get("total_trades", 0) > 0:
                strategy_perf[strat] = perf
        
        report["strategies"] = strategy_perf
        
        return web.json_response(report)
    
    async def _handle_equity(self, request: web.Request) -> web.Response:
        """Get equity curve data."""
        days = int(request.query.get("days", "7"))
        
        self._analytics.refresh(days=days)
        curve = self._analytics.performance.get_equity_curve()
        
        # Format for charting
        data = [
            {"timestamp": ts.isoformat(), "equity": eq}
            for ts, eq in curve
        ]
        
        return web.json_response({"equity_curve": data})
    
    async def _handle_strategies(self, request: web.Request) -> web.Response:
        """Get strategy performance comparison."""
        strategies = ["mean_reversion", "momentum", "volatility_breakout", "scalping", "market_making"]
        
        performance = {}
        for strat in strategies:
            perf = db.get_strategy_performance(strat)
            performance[strat] = {
                "total_trades": perf.get("total_trades", 0),
                "win_rate": perf.get("win_rate", 0),
                "total_pnl": perf.get("total_pnl", 0),
                "avg_pnl": perf.get("avg_pnl", 0),
                "max_streak": perf.get("max_streak", 0)
            }
        
        return web.json_response({"strategies": performance})
    
    async def _handle_kill_switch(self, request: web.Request) -> web.Response:
        """Activate kill switch."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        data = await request.json()
        reason = data.get("reason", "Dashboard trigger")
        
        await self._bot_manager.trigger_kill_switch(reason)
        
        return web.json_response({"success": True, "message": "Kill switch activated"})
    
    async def _handle_reset(self, request: web.Request) -> web.Response:
        """Reset kill switch."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        await self._bot_manager.reset_kill_switch()
        
        return web.json_response({"success": True, "message": "Kill switch reset"})
    
    async def _handle_scale(self, request: web.Request) -> web.Response:
        """Scale bot count."""
        if not self._bot_manager:
            return web.json_response({"error": "Bot manager not initialized"})
        
        data = await request.json()
        target = data.get("target_bots", 20)
        
        await self._bot_manager.scale_bots(target)
        
        return web.json_response({"success": True, "message": f"Scaled to {target} bots"})
    
    async def _handle_websocket(self, request: web.Request) -> web.WebSocketResponse:
        """WebSocket for real-time updates."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        try:
            while True:
                if self._bot_manager:
                    status = self._bot_manager.get_status()
                    await ws.send_json({
                        "type": "status",
                        "data": {
                            "running": status.running,
                            "active_bots": status.active_bots,
                            "daily_pnl": status.daily_pnl,
                            "active_positions": status.active_positions,
                            "risk_status": status.risk_status
                        }
                    })
                
                await asyncio.sleep(1)
                
        except asyncio.CancelledError:
            pass
        finally:
            await ws.close()
        
        return ws
    
    def _generate_dashboard_html(self) -> str:
        """Generate the dashboard HTML."""
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Polymarket Trading Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f1419;
            color: #e7e9ea;
            min-height: 100vh;
        }
        .header {
            background: #1a1f26;
            padding: 1rem 2rem;
            border-bottom: 1px solid #2f3336;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .header h1 { font-size: 1.5rem; color: #1d9bf0; }
        .status-badge {
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.875rem;
        }
        .status-running { background: #00ba7c; color: white; }
        .status-stopped { background: #f4212e; color: white; }
        .status-paper { background: #ffd400; color: black; }
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 1.5rem;
            margin-bottom: 2rem;
        }
        .card {
            background: #1a1f26;
            border-radius: 12px;
            padding: 1.5rem;
            border: 1px solid #2f3336;
        }
        .card h2 {
            font-size: 0.875rem;
            color: #71767b;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 1rem;
        }
        .metric {
            font-size: 2rem;
            font-weight: 700;
            color: #e7e9ea;
        }
        .metric.positive { color: #00ba7c; }
        .metric.negative { color: #f4212e; }
        .metric-label {
            font-size: 0.75rem;
            color: #71767b;
            margin-top: 0.25rem;
        }
        .chart-container {
            height: 300px;
            margin-top: 1rem;
        }
        .bot-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(120px, 1fr));
            gap: 0.75rem;
        }
        .bot-card {
            background: #2f3336;
            border-radius: 8px;
            padding: 0.75rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.2s;
        }
        .bot-card:hover { background: #3a3f44; transform: translateY(-2px); }
        .bot-card.active { border: 2px solid #1d9bf0; }
        .bot-card.position { border: 2px solid #ffd400; }
        .bot-id { font-weight: 600; font-size: 1.25rem; }
        .bot-streak { font-size: 0.75rem; color: #71767b; }
        .bot-pnl { font-size: 0.875rem; margin-top: 0.25rem; }
        .controls {
            display: flex;
            gap: 1rem;
            margin-top: 1rem;
        }
        .btn {
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            border: none;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.2s;
        }
        .btn-danger { background: #f4212e; color: white; }
        .btn-danger:hover { background: #dc1e28; }
        .btn-success { background: #00ba7c; color: white; }
        .btn-success:hover { background: #00a86f; }
        .btn-primary { background: #1d9bf0; color: white; }
        .btn-primary:hover { background: #1a8cd8; }
        .trades-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 1rem;
        }
        .trades-table th, .trades-table td {
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid #2f3336;
        }
        .trades-table th {
            color: #71767b;
            font-weight: 600;
            font-size: 0.75rem;
            text-transform: uppercase;
        }
        .strategy-bar {
            height: 8px;
            border-radius: 4px;
            background: #2f3336;
            margin-top: 0.5rem;
        }
        .strategy-fill {
            height: 100%;
            border-radius: 4px;
            transition: width 0.5s;
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        .live-indicator {
            width: 8px;
            height: 8px;
            background: #00ba7c;
            border-radius: 50%;
            display: inline-block;
            margin-right: 0.5rem;
            animation: pulse 2s infinite;
        }
    </style>
</head>
<body>
    <header class="header">
        <h1>🤖 Polymarket 20-Bot Arbitrage System</h1>
        <div>
            <span class="status-badge status-paper" id="mode-badge">PAPER</span>
            <span class="status-badge status-running" id="status-badge">RUNNING</span>
        </div>
    </header>
    
    <div class="container">
        <div class="grid">
            <div class="card">
                <h2>Daily P&L</h2>
                <div class="metric" id="daily-pnl">$0.00</div>
                <div class="metric-label">Today's profit/loss</div>
            </div>
            <div class="card">
                <h2>Active Bots</h2>
                <div class="metric" id="active-bots">0/20</div>
                <div class="metric-label">Currently trading</div>
            </div>
            <div class="card">
                <h2>Open Positions</h2>
                <div class="metric" id="positions">0</div>
                <div class="metric-label">Active trades</div>
            </div>
            <div class="card">
                <h2>Risk Status</h2>
                <div class="metric" id="risk-status">OK</div>
                <div class="metric-label">System health</div>
            </div>
        </div>
        
        <div class="grid">
            <div class="card" style="grid-column: span 2;">
                <h2><span class="live-indicator"></span>Equity Curve</h2>
                <div class="chart-container">
                    <canvas id="equity-chart"></canvas>
                </div>
            </div>
            <div class="card">
                <h2>Strategy Performance</h2>
                <div id="strategy-perf"></div>
            </div>
        </div>
        
        <div class="card">
            <h2>Bot Status</h2>
            <div class="bot-grid" id="bot-grid"></div>
            <div class="controls">
                <button class="btn btn-danger" onclick="killSwitch()">🛑 Kill Switch</button>
                <button class="btn btn-success" onclick="resetKill()">▶️ Resume</button>
                <button class="btn btn-primary" onclick="scaleBots()">📊 Scale Bots</button>
            </div>
        </div>
        
        <div class="card">
            <h2>Recent Trades</h2>
            <table class="trades-table">
                <thead>
                    <tr>
                        <th>Time</th>
                        <th>Bot</th>
                        <th>Strategy</th>
                        <th>Action</th>
                        <th>Stake</th>
                        <th>Result</th>
                        <th>P&L</th>
                    </tr>
                </thead>
                <tbody id="trades-body"></tbody>
            </table>
        </div>
    </div>
    
    <script>
        let equityChart;
        let ws;
        
        async function fetchStatus() {
            try {
                const resp = await fetch('/api/status');
                const data = await resp.json();
                updateStatus(data);
            } catch (e) {
                console.error('Failed to fetch status:', e);
            }
        }
        
        function updateStatus(data) {
            document.getElementById('daily-pnl').textContent = '$' + data.daily_pnl.toFixed(2);
            document.getElementById('daily-pnl').className = 'metric ' + (data.daily_pnl >= 0 ? 'positive' : 'negative');
            document.getElementById('active-bots').textContent = data.active_bots + '/' + data.total_bots;
            document.getElementById('positions').textContent = data.active_positions;
            document.getElementById('risk-status').textContent = data.risk_status;
            
            document.getElementById('status-badge').textContent = data.running ? 'RUNNING' : 'STOPPED';
            document.getElementById('status-badge').className = 'status-badge ' + (data.running ? 'status-running' : 'status-stopped');
            document.getElementById('mode-badge').textContent = data.paper_mode ? 'PAPER' : 'LIVE';
        }
        
        async function fetchBots() {
            try {
                const resp = await fetch('/api/bots');
                const data = await resp.json();
                renderBots(data.bots);
            } catch (e) {
                console.error('Failed to fetch bots:', e);
            }
        }
        
        function renderBots(bots) {
            const grid = document.getElementById('bot-grid');
            grid.innerHTML = bots.map(bot => `
                <div class="bot-card ${bot.state === 'MONITORING' ? 'active' : ''} ${bot.has_position ? 'position' : ''}">
                    <div class="bot-id">#${bot.bot_id}</div>
                    <div class="bot-streak">Streak: ${bot.current_streak}</div>
                    <div class="bot-pnl ${bot.stats.total_profit >= 0 ? 'positive' : 'negative'}">
                        $${bot.stats.total_profit.toFixed(2)}
                    </div>
                </div>
            `).join('');
        }
        
        async function fetchEquity() {
            try {
                const resp = await fetch('/api/equity?days=1');
                const data = await resp.json();
                updateEquityChart(data.equity_curve);
            } catch (e) {
                console.error('Failed to fetch equity:', e);
            }
        }
        
        function updateEquityChart(data) {
            const ctx = document.getElementById('equity-chart').getContext('2d');
            
            if (equityChart) {
                equityChart.data.labels = data.map(d => new Date(d.timestamp).toLocaleTimeString());
                equityChart.data.datasets[0].data = data.map(d => d.equity);
                equityChart.update();
            } else {
                equityChart = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: data.map(d => new Date(d.timestamp).toLocaleTimeString()),
                        datasets: [{
                            label: 'Equity',
                            data: data.map(d => d.equity),
                            borderColor: '#1d9bf0',
                            backgroundColor: 'rgba(29, 155, 240, 0.1)',
                            fill: true,
                            tension: 0.4
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                            x: { grid: { color: '#2f3336' }, ticks: { color: '#71767b' } },
                            y: { grid: { color: '#2f3336' }, ticks: { color: '#71767b' } }
                        }
                    }
                });
            }
        }
        
        async function fetchTrades() {
            try {
                const resp = await fetch('/api/trades?limit=10');
                const data = await resp.json();
                renderTrades(data.trades);
            } catch (e) {
                console.error('Failed to fetch trades:', e);
            }
        }
        
        function renderTrades(trades) {
            const tbody = document.getElementById('trades-body');
            tbody.innerHTML = trades.map(t => `
                <tr>
                    <td>${new Date(t.timestamp).toLocaleTimeString()}</td>
                    <td>#${t.bot_id}</td>
                    <td>${t.strategy || '-'}</td>
                    <td>${t.action}</td>
                    <td>$${Number(t.stake).toFixed(2)}</td>
                    <td>${t.result}</td>
                    <td class="${Number(t.pnl) >= 0 ? 'positive' : 'negative'}">$${Number(t.pnl).toFixed(2)}</td>
                </tr>
            `).join('');
        }
        
        async function fetchStrategies() {
            try {
                const resp = await fetch('/api/strategies');
                const data = await resp.json();
                renderStrategies(data.strategies);
            } catch (e) {
                console.error('Failed to fetch strategies:', e);
            }
        }
        
        function renderStrategies(strategies) {
            const container = document.getElementById('strategy-perf');
            const colors = {
                'mean_reversion': '#1d9bf0',
                'momentum': '#00ba7c',
                'volatility_breakout': '#ffd400',
                'scalping': '#f4212e',
                'market_making': '#7856ff'
            };
            
            container.innerHTML = Object.entries(strategies).map(([name, perf]) => `
                <div style="margin-bottom: 1rem;">
                    <div style="display: flex; justify-content: space-between;">
                        <span>${name.replace('_', ' ')}</span>
                        <span>${perf.win_rate.toFixed(1)}%</span>
                    </div>
                    <div class="strategy-bar">
                        <div class="strategy-fill" style="width: ${perf.win_rate}%; background: ${colors[name] || '#71767b'}"></div>
                    </div>
                    <div style="font-size: 0.75rem; color: #71767b; margin-top: 0.25rem;">
                        ${perf.total_trades} trades | $${perf.total_pnl.toFixed(2)}
                    </div>
                </div>
            `).join('');
        }
        
        async function killSwitch() {
            if (confirm('Are you sure you want to activate the kill switch?')) {
                await fetch('/api/kill', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ reason: 'Dashboard trigger' })
                });
                fetchStatus();
            }
        }
        
        async function resetKill() {
            await fetch('/api/reset', { method: 'POST' });
            fetchStatus();
        }
        
        async function scaleBots() {
            const target = prompt('Enter target number of bots (1-20):', '20');
            if (target) {
                await fetch('/api/scale', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ target_bots: parseInt(target) })
                });
                fetchBots();
            }
        }
        
        function connectWebSocket() {
            ws = new WebSocket('ws://' + window.location.host + '/ws');
            ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                if (msg.type === 'status') {
                    updateStatus(msg.data);
                }
            };
            ws.onclose = () => {
                setTimeout(connectWebSocket, 3000);
            };
        }
        
        // Initial load
        fetchStatus();
        fetchBots();
        fetchEquity();
        fetchTrades();
        fetchStrategies();
        connectWebSocket();
        
        // Periodic refresh
        setInterval(fetchBots, 5000);
        setInterval(fetchEquity, 30000);
        setInterval(fetchTrades, 10000);
        setInterval(fetchStrategies, 60000);
    </script>
</body>
</html>"""
