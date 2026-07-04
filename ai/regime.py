import pandas as pd
import logging
import numpy as np
import ta

logger = logging.getLogger("MarketRegime")

class MarketRegimeDetector:
    """
    Module avancé de détection du régime de marché.
    Intègre : trend strength (ADX), volatility (ATR), compression/expansion (Bollinger Bands).
    Influence les décisions de trading en filtrant les mauvaises conditions.
    """
    def __init__(self):
        pass
        
    def predict_regime(self, df: pd.DataFrame) -> dict:
        """
        Analyse avancée de la structure HTF (High Time Frame).
        Retourne un dictionnaire avec l'état détaillé.
        """
        result = {
            "type": "RANGE",
            "strength": "WEAK",
            "volatility": "NORMAL",
            "is_tradable": False,
            "reason": ""
        }
        
        if df.empty or len(df) < 50:
            result["reason"] = "Données insuffisantes"
            return result
            
        # 1. Trend Strength (ADX)
        adx = ta.trend.adx(df['high'], df['low'], df['close'], window=14)
        current_adx = adx.iloc[-1]
        
        # 2. Volatility (ATR & Bollinger)
        atr = ta.volatility.average_true_range(df['high'], df['low'], df['close'], window=14)
        bb = ta.volatility.BollingerBands(close=df["close"], window=20, window_dev=2)
        bb_width = (bb.bollinger_hband() - bb.bollinger_lband()) / df['close']
        
        current_atr = atr.iloc[-1]
        atr_sma = atr.rolling(window=14).mean().iloc[-1]
        current_bb_width = bb_width.iloc[-1]
        bb_width_sma = bb_width.rolling(window=20).mean().iloc[-1]
        
        if current_atr > atr_sma * 1.5:
            result["volatility"] = "HIGH"
        elif current_atr < atr_sma * 0.5:
            result["volatility"] = "LOW"
            
        # Compression vs Expansion
        if current_bb_width < bb_width_sma * 0.7:
            result["reason"] = "Compression BB (Range)"
            return result
            
        # Direction
        ema_50 = ta.trend.ema_indicator(df['close'], window=50).iloc[-1]
        ema_200 = ta.trend.ema_indicator(df['close'], window=200).iloc[-1]
        close = df['close'].iloc[-1]
        
        if current_adx < 25.0:
            result["type"] = "RANGE"
            result["reason"] = f"ADX faible ({current_adx:.1f})"
        else:
            if close > ema_50 and ema_50 > ema_200:
                result["type"] = "TREND_BULLISH"
                result["is_tradable"] = True
                result["reason"] = "Tendance haussière confirmée"
            elif close < ema_50 and ema_50 < ema_200:
                result["type"] = "TREND_BEARISH"
                result["is_tradable"] = True
                result["reason"] = "Tendance baissière confirmée"
            else:
                result["type"] = "TRANSITION"
                result["reason"] = "EMAs non alignées"
                
        if current_adx > 40:
            result["strength"] = "STRONG"
        elif current_adx > 25:
            result["strength"] = "MODERATE"
            
        return result
