import pandas as pd
import numpy as np
import ta
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from dataclasses import dataclass

logger = logging.getLogger("SMCStrategy")

@dataclass
class Signal:
    direction: str  # "BUY" ou "SELL"
    entry_price: float
    sl_price: float
    reason: str

class SMCStrategy:
    """
    Implémentation avancée de la stratégie institutionnelle (Smart Money Concepts).
    Intègre H4 (Tendance), H1 (Biais), M15 (Structure) et M5 (Entrée).
    Filtre les fausses cassures et optimise les R/R.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.min_score_threshold = 80

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Indicateurs Techniques
        df['ema_50'] = ta.trend.ema_indicator(df['close'], window=50)
        df['ema_200'] = ta.trend.ema_indicator(df['close'], window=200)
        df['atr'] = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
        df['adx'] = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        
        # Volumes et Spreads (simulés par défaut si non fournis par MT5, mais habituellement MT5 fournit tick_volume)
        if 'tick_volume' in df.columns:
            df['volume_sma'] = df['tick_volume'].rolling(window=20).mean()
        else:
            df['volume_sma'] = 1
            
        if 'spread' in df.columns:
            df['spread_sma'] = df['spread'].rolling(window=20).mean()
        else:
            df['spread_sma'] = 1

        # Détection des Swings High/Low robustes
        window = 5
        df['swing_high'] = df['high'] == df['high'].rolling(window=window, center=True).max()
        df['swing_low'] = df['low'] == df['low'].rolling(window=window, center=True).min()
        
        return df

    def _check_fvg(self, df: pd.DataFrame, direction: str, lookback: int = 15) -> bool:
        """Détection stricte de Fair Value Gap (Imbalance) réel non comblé."""
        for i in range(len(df) - lookback, len(df) - 1):
            if direction == "BUY":
                fvg_low = df['low'].iloc[i]
                fvg_high = df['high'].iloc[i-2]
                if fvg_low > fvg_high:
                    # Vérifier s'il a été comblé depuis
                    comble = False
                    for j in range(i+1, len(df)):
                        if df['low'].iloc[j] <= fvg_high:
                            comble = True
                            break
                    if not comble:
                        # Si le prix actuel est dans ou proche du FVG
                        current_low = df['low'].iloc[-2]
                        if current_low <= fvg_low and current_low >= fvg_high:
                            return True
            else:
                fvg_high = df['high'].iloc[i]
                fvg_low = df['low'].iloc[i-2]
                if fvg_high < fvg_low:
                    comble = False
                    for j in range(i+1, len(df)):
                        if df['high'].iloc[j] >= fvg_low:
                            comble = True
                            break
                    if not comble:
                        current_high = df['high'].iloc[-2]
                        if current_high >= fvg_high and current_high <= fvg_low:
                            return True
        return False

    def _check_ob(self, df: pd.DataFrame, direction: str, lookback: int = 25) -> bool:
        """Détection d'Order Block institutionnel avec Impulse et Displacement."""
        avg_body = abs(df['close'] - df['open']).rolling(20).mean()
        
        for i in range(len(df) - lookback, len(df) - 2):
            body = abs(df['close'].iloc[i] - df['open'].iloc[i])
            # Displacement : bougie très forte
            if body > 2.0 * avg_body.iloc[i]: 
                if direction == "BUY" and df['close'].iloc[i] > df['open'].iloc[i]:
                    # Recherche de la dernière bougie baissière avant l'impulsion (OB)
                    for j in range(i-1, max(0, i-5), -1):
                        if df['close'].iloc[j] < df['open'].iloc[j]:
                            ob_high = df['high'].iloc[j]
                            ob_low = df['low'].iloc[j]
                            # Le prix est revenu tester l'OB
                            current_low = df['low'].iloc[-2]
                            if ob_low <= current_low <= ob_high:
                                return True
                            break
                elif direction == "SELL" and df['close'].iloc[i] < df['open'].iloc[i]:
                    # Recherche de la dernière bougie haussière avant l'impulsion (OB)
                    for j in range(i-1, max(0, i-5), -1):
                        if df['close'].iloc[j] > df['open'].iloc[j]:
                            ob_high = df['high'].iloc[j]
                            ob_low = df['low'].iloc[j]
                            # Le prix est revenu tester l'OB
                            current_high = df['high'].iloc[-2]
                            if ob_low <= current_high <= ob_high:
                                return True
                            break
        return False

    def _check_liquidity_sweep(self, df: pd.DataFrame, direction: str) -> bool:
        """Détection de prise de liquidité (Sweep) : Le prix dépasse un swing et rejette."""
        last_close = df['close'].iloc[-2]
        last_low = df['low'].iloc[-2]
        last_high = df['high'].iloc[-2]
        
        swing_lows = df[df['swing_low']]['low']
        swing_highs = df[df['swing_high']]['high']
        
        if direction == "BUY" and not swing_lows.empty:
            recent_swing_low = swing_lows.iloc[-2] if len(swing_lows) > 1 else swing_lows.iloc[-1]
            # Prise de liquidité bas et clôture au dessus
            if last_low < recent_swing_low and last_close > recent_swing_low:
                return True
                
        if direction == "SELL" and not swing_highs.empty:
            recent_swing_high = swing_highs.iloc[-2] if len(swing_highs) > 1 else swing_highs.iloc[-1]
            # Prise de liquidité haut et clôture en dessous
            if last_high > recent_swing_high and last_close < recent_swing_high:
                return True
                
        return False

    def _check_bos_choch(self, df: pd.DataFrame, direction: str) -> tuple[bool, bool]:
        """Détection de Break of Structure (BOS) et Change of Character (CHOCH) confirmés."""
        swing_highs = df[df['swing_high']]
        swing_lows = df[df['swing_low']]
        
        if len(swing_highs) < 2 or len(swing_lows) < 2:
            return False, False
            
        last_close = df['close'].iloc[-2]
        is_bos = False
        is_choch = False
        
        if direction == "BUY":
            last_swing_high = swing_highs['high'].iloc[-1]
            prev_swing_high = swing_highs['high'].iloc[-2]
            # BOS Haussier : Clôture confirmée au-dessus du dernier plus haut
            if last_close > last_swing_high and last_swing_high > prev_swing_high:
                is_bos = True
                
            last_swing_low = swing_lows['low'].iloc[-1]
            prev_swing_low = swing_lows['low'].iloc[-2]
            # CHOCH Haussier : Clôture confirmée au-dessus du dernier plus haut après un plus bas plus bas
            if last_close > last_swing_high and last_swing_low < prev_swing_low:
                is_choch = True
                
        elif direction == "SELL":
            last_swing_low = swing_lows['low'].iloc[-1]
            prev_swing_low = swing_lows['low'].iloc[-2]
            # BOS Baissier : Clôture confirmée en-dessous du dernier plus bas
            if last_close < last_swing_low and last_swing_low < prev_swing_low:
                is_bos = True
                
            last_swing_high = swing_highs['high'].iloc[-1]
            prev_swing_high = swing_highs['high'].iloc[-2]
            # CHOCH Baissier : Clôture confirmée en-dessous du dernier plus bas après un plus haut plus haut
            if last_close < last_swing_low and last_swing_high > prev_swing_high:
                is_choch = True
                
        return is_bos, is_choch

    def analyze(self, symbol: str, df_m5: pd.DataFrame, df_m15: pd.DataFrame, df_h1: pd.DataFrame, df_h4: pd.DataFrame, regime: dict) -> Optional[Signal]:
        """
        Système de Confluence Scoring (Moteur Professionnel).
        Nécessite Alignement HTF, Setup M15, Trigger M5.
        """
        df_h4 = self._prepare_data(df_h4)
        df_h1 = self._prepare_data(df_h1)
        df_m15 = self._prepare_data(df_m15)
        df_m5 = self._prepare_data(df_m5)
        
        last_h4 = df_h4.iloc[-2]
        last_h1 = df_h1.iloc[-2]
        last_m15 = df_m15.iloc[-2]
        last_m5 = df_m5.iloc[-2]
        
        # Filtre de volatilité / range basique M15
        if last_m15['adx'] < 20: 
            return None
            
        # 1. TIMEFRAME ALIGNMENT (H4 Global & H1 Bias) +20 pts
        h4_uptrend = last_h4['ema_50'] > last_h4['ema_200'] and last_h4['close'] > last_h4['ema_50']
        h4_downtrend = last_h4['ema_50'] < last_h4['ema_200'] and last_h4['close'] < last_h4['ema_50']
        
        h1_uptrend = last_h1['ema_50'] > last_h1['ema_200']
        h1_downtrend = last_h1['ema_50'] < last_h1['ema_200']

        if not h4_uptrend and not h4_downtrend:
            return None # Pas de tendance HTF claire
            
        if (h4_uptrend and not h1_uptrend) or (h4_downtrend and not h1_downtrend):
            return None # Désalignement H4/H1
            
        direction = "BUY" if h4_uptrend else "SELL"
        score = 20
        reasons = ["Alignement HTF (+20)"]

        # 2. SESSION & NEWS (+15 max)
        current_hour = datetime.utcnow().hour
        if 7 <= current_hour <= 16:
            score += 5
            reasons.append("Session Londres (+5)")
        if 13 <= current_hour <= 22:
            score += 5
            reasons.append("Session NY (+5)")
        if not (13 <= current_hour <= 14): # Éviter heure news majeures US
            score += 5
            reasons.append("Hors zone News (+5)")

        # 3. ZONES PREMIUM / DISCOUNT M15 (+15)
        recent_high = df_m15['high'].tail(50).max()
        recent_low = df_m15['low'].tail(50).min()
        equilibrium = (recent_high + recent_low) / 2
        
        if direction == "BUY" and last_m15['close'] < equilibrium:
            score += 15
            reasons.append("Discount Zone (+15)")
        elif direction == "SELL" and last_m15['close'] > equilibrium:
            score += 15
            reasons.append("Premium Zone (+15)")
        else:
            return None # On refuse d'acheter en Premium ou vendre en Discount

        # 4. SMC CONFIRMATIONS SUR M15 (+50 max)
        if self._check_fvg(df_m15, direction):
            score += 10
            reasons.append("FVG M15 (+10)")
            
        if self._check_ob(df_m15, direction):
            score += 15
            reasons.append("Order Block M15 (+15)")
            
        if self._check_liquidity_sweep(df_m15, direction):
            score += 15
            reasons.append("Sweep M15 (+15)")
            
        is_bos, is_choch = self._check_bos_choch(df_m15, direction)
        if is_bos:
            score += 10
            reasons.append("BOS Confirmé (+10)")
        if is_choch:
            score += 10
            reasons.append("CHOCH Confirmé (+10)")

        # Normalisation du score
        score = min(100, score)

        if score >= self.min_score_threshold:
            # 5. ENTRY LOGIC SUR M5 (Ne jamais entrer au marché directement, chercher rejet/momentum)
            # Rejection Candle / Momentum
            body_m5 = abs(last_m5['close'] - last_m5['open'])
            avg_body_m5 = abs(df_m5['close'] - df_m5['open']).rolling(20).mean().iloc[-2]
            
            entry_valid = False
            if direction == "BUY":
                if last_m5['close'] > last_m5['open'] and body_m5 > avg_body_m5:
                    entry_valid = True
                    reasons.append("Rejet Haussier M5")
            else:
                if last_m5['close'] < last_m5['open'] and body_m5 > avg_body_m5:
                    entry_valid = True
                    reasons.append("Rejet Baissier M5")

            if entry_valid:
                entry_price = last_m5['close']
                atr = last_m5['atr']
                
                # SL technique basé sur swing récent ou ATR
                if direction == "BUY":
                    recent_low = df_m15['low'].tail(5).min()
                    sl_price = min(recent_low, entry_price - (atr * 1.5))
                else:
                    recent_high = df_m15['high'].tail(5).max()
                    sl_price = max(recent_high, entry_price + (atr * 1.5))
                    
                return Signal(
                    direction=direction,
                    entry_price=entry_price,
                    sl_price=sl_price,
                    reason=f"[Score: {score}/100] " + " | ".join(reasons)
                )
            else:
                logger.info(f"[{symbol}] Setup valide (Score {score}) mais attente trigger M5...")
                
        elif score >= 60:
            logger.info(f"[{symbol}] Confluences insuffisantes ({score}/100).")
            
        return None
