import logging
import MetaTrader5 as mt5
import pandas as pd
import time
from typing import Dict, Any, List

logger = logging.getLogger("MT5Client")

class MT5Client:
    def __init__(self, config: Dict[str, Any]):
        self.mt5_config = config.get("mt5", {})
        trading_config = config.get("trading", {})
        self.magic_number = trading_config.get("magic_number", 777999)
        self.deviation = trading_config.get("deviation", 20)

    def connect(self) -> bool:
        import os
        path = self.mt5_config.get("terminal_path", "")
        login = int(self.mt5_config.get("login", 0))
        password = self.mt5_config.get("password", "")
        server = self.mt5_config.get("server", "")
        
        initialized = False
        if path and os.path.exists(path):
            initialized = mt5.initialize(path=path)
        if not initialized:
            initialized = mt5.initialize()
            
        if not initialized:
            logger.error(f"MT5 Init Error : {mt5.last_error()}")
            return False
            
        if login and password and server:
            if not mt5.login(login=login, password=password, server=server):
                logger.error(f"MT5 Login Error : {mt5.last_error()}")
                mt5.shutdown()
                return False
                
        logger.info(f"Connecté à MT5: {mt5.terminal_info().name}")
        return True

    def disconnect(self):
        mt5.shutdown()
        logger.info("Déconnecté de MT5")

    def get_account_info(self):
        info = mt5.account_info()
        if info is None: return {}
        return {
            "balance": info.balance,
            "equity": info.equity,
            "margin": info.margin,
            "margin_free": info.margin_free
        }

    def get_historical_data(self, symbol: str, timeframe_str: str, count: int):
        tf_map = {
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
        }
        timeframe = tf_map.get(timeframe_str, mt5.TIMEFRAME_H1)
        rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        return df

    def get_open_positions(self):
        positions = mt5.positions_get()
        if positions is None: return []
        return [p for p in positions if p.magic == self.magic_number]

    def has_open_position(self, symbol: str, direction: str) -> bool:
        try:
            positions = self.get_open_positions()
            target_type = mt5.ORDER_TYPE_BUY if direction == "BUY" else mt5.ORDER_TYPE_SELL
            for p in positions:
                if p.symbol == symbol and p.type == target_type:
                    return True
            return False
        except Exception as e:
            logger.error(f"Erreur vérif positions {symbol}: {e}")
            return True

    def _get_filling_mode(self, symbol: str) -> int:
        info = mt5.symbol_info(symbol)
        if info is None: return mt5.ORDER_FILLING_IOC
        if info.filling_mode == 0: return mt5.ORDER_FILLING_FOK
        elif info.filling_mode == 1: return mt5.ORDER_FILLING_IOC
        elif info.filling_mode == 2: return mt5.ORDER_FILLING_RETURN
        return mt5.ORDER_FILLING_IOC

    def execute_trade(self, trade_params, max_retries: int = 3) -> bool:
        if self.has_open_position(trade_params.symbol, trade_params.direction):
            logger.info(f"[{trade_params.symbol}] Position {trade_params.direction} déjà ouverte.")
            return False

        if not mt5.symbol_select(trade_params.symbol, True):
            logger.error(f"[{trade_params.symbol}] Indisponible.")
            return False
            
        info = mt5.symbol_info(trade_params.symbol)
        if info is None: return False
        
        # Validation Stricte MT5
        if info.trade_mode == mt5.SYMBOL_TRADE_MODE_DISABLED:
            logger.error(f"[{trade_params.symbol}] Trading désactivé.")
            return False

        # Vérification Volume
        vol = float(trade_params.lot_size)
        vol = round(vol / info.volume_step) * info.volume_step
        if vol < info.volume_min or vol > info.volume_max:
            logger.error(f"[{trade_params.symbol}] Volume {vol} invalide.")
            return False

        for attempt in range(max_retries):
            tick = mt5.symbol_info_tick(trade_params.symbol)
            if tick is None: return False
            
            price = tick.ask if trade_params.direction == "BUY" else tick.bid
            order_type = mt5.ORDER_TYPE_BUY if trade_params.direction == "BUY" else mt5.ORDER_TYPE_SELL
            
            # Vérification Stops Level
            sl_dist = abs(price - trade_params.sl)
            tp_dist = abs(price - trade_params.tp)
            min_stop = info.trade_stops_level * info.point
            
            if sl_dist < min_stop or tp_dist < min_stop:
                logger.warning(f"[{trade_params.symbol}] Stops trop proches (Stops level: {min_stop})")
                return False

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": trade_params.symbol,
                "volume": vol,
                "type": order_type,
                "price": price,
                "sl": float(trade_params.sl),
                "tp": float(trade_params.tp),
                "deviation": self.deviation,
                "magic": self.magic_number,
                "comment": "SMC Quant Bot",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": self._get_filling_mode(trade_params.symbol),
            }

            result = mt5.order_send(request)
            
            if result is None:
                logger.error(f"MT5 Error: {mt5.last_error()}")
                time.sleep(1)
                continue
                
            if result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"✅ Ordre exécuté avec succès. Ticket={result.order}")
                return True
                
            # Gestion des erreurs récupérables
            if result.retcode in [mt5.TRADE_RETCODE_REQUOTE, mt5.TRADE_RETCODE_CONNECTION, 
                                  mt5.TRADE_RETCODE_PRICE_CHANGED, mt5.TRADE_RETCODE_TIMEOUT, 
                                  mt5.TRADE_RETCODE_SERVER_DISABLES_AT, mt5.TRADE_RETCODE_TRADE_DISABLED]:
                logger.warning(f"⚠️ Erreur {result.retcode}. Nouvelle tentative {attempt+1}/{max_retries}...")
                time.sleep(2)
                continue
            else:
                logger.error(f"❌ Ordre refusé : retcode={result.retcode} ({result.comment})")
                break
                
        return False

    def modify_position(self, ticket, new_sl, new_tp) -> bool:
        position = mt5.positions_get(ticket=ticket)
        if not position: return False
        
        info = mt5.symbol_info(position[0].symbol)
        if info:
            min_stop = info.trade_stops_level * info.point
            if abs(position[0].price_current - new_sl) < min_stop:
                return False
                
        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": position[0].symbol,
            "sl": float(new_sl),
            "tp": float(new_tp)
        }
        result = mt5.order_send(request)
        return result is not None and result.retcode == mt5.TRADE_RETCODE_DONE

    def get_performance_stats(self):
        now = pd.Timestamp.now()
        from_date = now - pd.Timedelta(days=90)
        deals = mt5.history_deals_get(from_date, now)
        
        stats = {
            "win_rate": 0, "profit_factor": 0, "total_trades": 0, "drawdown": 0,
            "pnl_daily": 0.0, "pnl_weekly": 0.0, "winning_trades": 0, "losing_trades": 0
        }
        
        if deals is None or len(deals) == 0:
            return stats
            
        wins = 0
        losses = 0
        gross_profit = 0.0
        gross_loss = 0.0
        
        daily_start = pd.Timestamp(now.date())
        weekly_start = daily_start - pd.Timedelta(days=daily_start.weekday())
        
        for d in deals:
            # Ne compter que les deals qui sont des sorties de position (profit != 0)
            if d.magic == self.magic_number and d.profit != 0:
                if d.profit > 0:
                    wins += 1
                    gross_profit += d.profit
                else:
                    losses += 1
                    gross_loss += abs(d.profit)
                
                deal_time = pd.to_datetime(d.time, unit='s')
                if deal_time >= daily_start:
                    stats["pnl_daily"] += d.profit
                if deal_time >= weekly_start:
                    stats["pnl_weekly"] += d.profit
                    
        total = wins + losses
        stats["winning_trades"] = wins
        stats["losing_trades"] = losses
        stats["total_trades"] = total
        stats["win_rate"] = round((wins / total * 100), 2) if total > 0 else 0
        stats["profit_factor"] = round((gross_profit / gross_loss), 2) if gross_loss > 0 else (999 if gross_profit > 0 else 0)
        
        return stats
