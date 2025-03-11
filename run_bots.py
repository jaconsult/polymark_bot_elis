#!/usr/bin/env python3
"""
Main entry point for the Polymarket 20-Bot Arbitrage System.

Usage:
    python run_bots.py                  # Run in paper trading mode (default)
    python run_bots.py --live           # Run in live trading mode
    python run_bots.py --paper          # Explicitly run in paper trading mode
    python run_bots.py --bots 5         # Start with 5 bots instead of 20
    python run_bots.py --status         # Show system status
"""
import asyncio
import argparse
import signal
import sys
from datetime import datetime

from bot_manager import BotManager
from config import config


class TradingSystem:
    """Main trading system controller with CLI interface."""
    
    def __init__(self, paper_trade: bool = True, num_bots: int = 20):
        self.paper_trade = paper_trade
        self.num_bots = num_bots
        self.manager: BotManager = None
        self._shutdown_event = asyncio.Event()
    
    async def run(self):
        """Run the trading system."""
        print("\n" + "=" * 60)
        print("  POLYMARKET 20-BOT ARBITRAGE SYSTEM")
        print("  " + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        print("=" * 60)
        
        if not self.paper_trade:
            print("\n⚠️  WARNING: LIVE TRADING MODE")
            print("    Real money will be used!")
            print("    Press Ctrl+C within 5 seconds to abort...")
            await asyncio.sleep(5)
        
        # Create and initialize manager
        self.manager = BotManager(
            num_bots=self.num_bots,
            paper_trade=self.paper_trade
        )
        
        try:
            # Initialize system
            await self.manager.initialize()
            
            # Start trading
            await self.manager.start()
            
            print("\n✓ System is running. Press Ctrl+C to stop.\n")
            
            # Run status display loop
            await self._status_loop()
            
        except KeyboardInterrupt:
            print("\n\nShutting down...")
        except Exception as e:
            print(f"\nError: {e}")
            raise
        finally:
            if self.manager:
                await self.manager.stop()
    
    async def _status_loop(self):
        """Periodic status display."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(60)  # Update every minute
                
                if self.manager:
                    self.manager.print_status()
                    
            except asyncio.CancelledError:
                break
    
    def handle_shutdown(self, signum, frame):
        """Handle shutdown signals."""
        print("\nReceived shutdown signal...")
        self._shutdown_event.set()


async def interactive_menu(manager: BotManager):
    """Interactive control menu."""
    while True:
        print("\n--- Control Menu ---")
        print("1. Show status")
        print("2. Show bot details")
        print("3. Scale bots")
        print("4. Trigger kill switch")
        print("5. Reset kill switch")
        print("6. Exit")
        
        try:
            choice = input("Select option: ").strip()
            
            if choice == "1":
                manager.print_status()
            
            elif choice == "2":
                statuses = manager.get_all_bot_statuses()
                for status in statuses:
                    print(f"Bot {status['bot_id']}: {status['state']} | "
                          f"Stake: ${status['current_stake']:.2f} | "
                          f"Streak: {status['current_streak']} | "
                          f"P&L: ${status['stats']['total_profit']:.2f}")
            
            elif choice == "3":
                count = int(input("Enter target bot count (1-20): "))
                await manager.scale_bots(count)
            
            elif choice == "4":
                reason = input("Enter reason: ")
                await manager.trigger_kill_switch(reason)
            
            elif choice == "5":
                await manager.reset_kill_switch()
            
            elif choice == "6":
                break
            
        except ValueError:
            print("Invalid input")
        except KeyboardInterrupt:
            break


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Polymarket 20-Bot Arbitrage System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_bots.py                   Start in paper trading mode
  python run_bots.py --live            Start in live trading mode
  python run_bots.py --bots 5          Start with 5 bots
  python run_bots.py --paper --bots 2  Paper trade with 2 bots
        """
    )
    
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--paper",
        action="store_true",
        default=True,
        help="Run in paper trading mode (default)"
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Run in live trading mode with real money"
    )
    
    parser.add_argument(
        "--bots",
        type=int,
        default=20,
        help="Number of bots to run (default: 20)"
    )
    
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show current system status and exit"
    )
    
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode with control menu"
    )
    
    return parser.parse_args()


async def main():
    """Main entry point."""
    args = parse_args()
    
    # Validate bot count
    if args.bots < 1 or args.bots > 20:
        print("Error: Bot count must be between 1 and 20")
        sys.exit(1)
    
    # Determine trading mode
    paper_trade = not args.live
    
    # Create and run system
    system = TradingSystem(
        paper_trade=paper_trade,
        num_bots=args.bots
    )
    
    # Handle shutdown signals
    if sys.platform != "win32":
        signal.signal(signal.SIGTERM, system.handle_shutdown)
    
    try:
        if args.interactive:
            # Initialize without starting
            system.manager = BotManager(
                num_bots=args.bots,
                paper_trade=paper_trade
            )
            await system.manager.initialize()
            await system.manager.start()
            await interactive_menu(system.manager)
            await system.manager.stop()
        else:
            await system.run()
    except KeyboardInterrupt:
        print("\nShutdown requested...")
    finally:
        if system.manager:
            await system.manager.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nGoodbye!")
