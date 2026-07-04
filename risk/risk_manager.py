import logging
from typing import Dict, Any, Optional
import MetaTrader5 as mt5
from dataclasses import dataclass
import pandas as pd
from strategy.smc import Signal

logger = logging.getLogger("RiskManager")

@dataclass
class TradeParams:
    symbol: str
    direction: str
    lot_size: float
    sl: float
    tp: float
    
    def is_valid(self):
        return self.lot_size > 0 and self.sl != 0 and self.tp != 0

class RiskManager:
    """
    Gestion institutionnelle du risque : 1% maximum, BE, Trailing Stop, Limites globales.
    """
    def __init__(self, risk_config: Dict[str, Any]):
        self.risk_pct = risk_config.get("risk_per_trade_percent", 1.0)
        self.max_drawdown_pct = risk_config.get("max_drawdown_percent", 10.0)
        self.daily_loss_limit_pct = risk_config.get("daily_loss_limit_percent", 3.0)
        self.weekly_loss_limit_pct = risk_config.get("weekly_loss_limit_percent", 6.0)
        
        self.min_rr = 3.0  # RR minimal 1:3 exigé
        self.be_trigger = 1.0 # Break Even à 1R

        # Stocker les infos d'état pour les limites
        self.initial_daily_balance = 0.0
        self.initial_weekly_balance = 0.0

    def is_global_limit_reached(self, account_info: Dict[str, float]) -> bool:
        """Vérifie le Drawdown, Daily Loss et Weekly Loss."""
        if not account_info: return True
        
        balance = account_info.get("balance", 0)
        equity = account_info.get("equity", 0)
        
        if balance == 0: return True
        
        # Initialisation basique des balances (en production, devrait être persisté)
        if self.initial_daily_balance == 0.0:
            self.initial_daily_balance = balance
        if self.initial_weekly_balance == 0.0:
            self.initial_weekly_balance = balance

        daily_loss_pct = ((self.initial_daily_balance - equity) / self.initial_daily_balance) * 100
        weekly_loss_pct = ((self.initial_weekly_balance - equity) / self.initial_weekly_balance) * 100
        current_drawdown = ((balance - equity) / balance) * 100

        if daily_loss_pct >= self.daily_loss_limit_pct:
            logger.warning(f"🚨 Limite de perte journalière atteinte ({daily_loss_pct:.2f}%).")
            return True
            
        if weekly_loss_pct >= self.weekly_loss_limit_pct:
            logger.warning(f"🚨 Limite de perte hebdomadaire atteinte ({weekly_loss_pct:.2f}%).")
            return True
            
        if current_drawdown >= self.max_drawdown_pct:
            logger.warning(f"🚨 Drawdown maximal atteint ({current_drawdown:.2f}%).")
            return True

        return False 

    def calculate_trade_parameters(self, account_info: Dict[str, float], symbol: str, signal: Signal, df_lower: pd.DataFrame) -> Optional[TradeParams]:
        """
        Calcule la taille du lot et valide le RR minimal.
        """
        equity = account_info.get("equity", 0)
        if equity <= 0: return None
        
        risk_amount = equity * (self.risk_pct / 100.0)
        
        price_risk = abs(signal.entry_price - signal.sl_price)
        if price_risk == 0: return None
        
        symbol_info = mt5.symbol_info(symbol)
        if not symbol_info: return None
        
        tick_size = symbol_info.trade_tick_size
        tick_value = symbol_info.trade_tick_value
        
        loss_per_lot = (price_risk / tick_size) * tick_value
        if loss_per_lot == 0: return None
        
        lot_size = risk_amount / loss_per_lot
        
        # Respect strict : volume_step, min, max
        lot_size = round(lot_size / symbol_info.volume_step) * symbol_info.volume_step
        lot_size = max(symbol_info.volume_min, min(symbol_info.volume_max, lot_size))
        
        if lot_size < symbol_info.volume_min:
            logger.warning(f"[{symbol}] Lot calculé {lot_size} inférieur au minimum {symbol_info.volume_min}")
            return None

        # Take Profit institutionnel (RR minimal 1:3)
        if signal.direction == "BUY":
            tp_price = signal.entry_price + (price_risk * self.min_rr)
        else:
            tp_price = signal.entry_price - (price_risk * self.min_rr)
            
        logger.info(f"[{symbol}] Risque calculé: Lot={lot_size:.2f}, Risk=${risk_amount:.2f}, SL={signal.sl_price:.5f}, TP={tp_price:.5f}")
            
        return TradeParams(
            symbol=symbol,
            direction=signal.direction,
            lot_size=lot_size,
            sl=signal.sl_price,
            tp=tp_price
        )

    def manage_open_position(self, mt_client, position) -> None:
        """
        Gère le Break Even et le Trailing Stop.
        """
        symbol = position.symbol
        ticket = position.ticket
        entry_price = position.price_open
        current_price = position.price_current
        sl = position.sl
        tp = position.tp
        pos_type = position.type # 0 = BUY, 1 = SELL
        
        if sl == 0 or tp == 0:
            return
            
        # 1. BREAK EVEN LOGIC (à 1R)
        initial_risk = abs(entry_price - sl)
        
        if pos_type == mt5.ORDER_TYPE_BUY:
            current_r = (current_price - entry_price) / initial_risk if initial_risk > 0 else 0
            if current_r >= self.be_trigger and sl < entry_price:
                new_sl = entry_price + (initial_risk * 0.1) # BE + petit profit pour couvrir frais
                logger.info(f"[{symbol}] Break Even déclenché à {new_sl:.5f}")
                mt_client.modify_position(ticket, new_sl, tp)
                return
                
            # Trailing Stop (structure basée via M15, pour simplicité ici ATR/R basé)
            if current_r >= 2.0 and sl < entry_price + initial_risk:
                new_sl = entry_price + initial_risk # Sécuriser 1R
                logger.info(f"[{symbol}] Trailing Stop (Securing 1R) déclenché à {new_sl:.5f}")
                mt_client.modify_position(ticket, new_sl, tp)
                
        elif pos_type == mt5.ORDER_TYPE_SELL:
            current_r = (entry_price - current_price) / initial_risk if initial_risk > 0 else 0
            if current_r >= self.be_trigger and sl > entry_price:
                new_sl = entry_price - (initial_risk * 0.1)
                logger.info(f"[{symbol}] Break Even déclenché à {new_sl:.5f}")
                mt_client.modify_position(ticket, new_sl, tp)
                return
                
            # Trailing Stop
            if current_r >= 2.0 and sl > entry_price - initial_risk:
                new_sl = entry_price - initial_risk
                logger.info(f"[{symbol}] Trailing Stop (Securing 1R) déclenché à {new_sl:.5f}")
                mt_client.modify_position(ticket, new_sl, tp)
