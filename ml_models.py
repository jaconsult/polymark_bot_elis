"""
Machine learning module for price prediction and signal enhancement.
Implements lightweight models that don't require heavy ML dependencies.
"""
import math
import random
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
from collections import deque
import statistics

from polymarket_client import PriceUpdate


@dataclass
class Prediction:
    """ML model prediction."""
    direction: str  # "UP", "DOWN", "NEUTRAL"
    confidence: float
    predicted_change: float
    timestamp: datetime = field(default_factory=datetime.now)
    model_name: str = ""
    features_used: List[str] = field(default_factory=list)


class FeatureExtractor:
    """
    Extracts features from price data for ML models.
    """
    
    def __init__(self, lookback: int = 100):
        self.lookback = lookback
    
    def extract(self, price_history: List[PriceUpdate]) -> Dict[str, float]:
        """Extract all features from price history."""
        if len(price_history) < 10:
            return {}
        
        features = {}
        prices = [p.price for p in price_history[-self.lookback:]]
        volumes = [p.volume for p in price_history[-self.lookback:]]
        
        # Price features
        features.update(self._price_features(prices))
        
        # Momentum features
        features.update(self._momentum_features(prices))
        
        # Volatility features
        features.update(self._volatility_features(prices))
        
        # Volume features
        features.update(self._volume_features(volumes, prices))
        
        # Pattern features
        features.update(self._pattern_features(prices))
        
        # Time features
        features.update(self._time_features(price_history[-1].timestamp))
        
        return features
    
    def _price_features(self, prices: List[float]) -> Dict[str, float]:
        """Extract price-based features."""
        current = prices[-1]
        
        return {
            "price_sma_5": statistics.mean(prices[-5:]),
            "price_sma_10": statistics.mean(prices[-10:]) if len(prices) >= 10 else current,
            "price_sma_20": statistics.mean(prices[-20:]) if len(prices) >= 20 else current,
            "price_ema_5": self._ema(prices[-5:], 5),
            "price_ema_10": self._ema(prices[-10:], 10) if len(prices) >= 10 else current,
            "price_vs_sma5": (current - statistics.mean(prices[-5:])) / current if current > 0 else 0,
            "price_vs_sma10": (current - statistics.mean(prices[-10:])) / current if len(prices) >= 10 and current > 0 else 0,
            "price_min_5": min(prices[-5:]),
            "price_max_5": max(prices[-5:]),
            "price_range_5": (max(prices[-5:]) - min(prices[-5:])) / current if current > 0 else 0,
        }
    
    def _momentum_features(self, prices: List[float]) -> Dict[str, float]:
        """Extract momentum features."""
        roc_1 = (prices[-1] - prices[-2]) / prices[-2] if len(prices) >= 2 and prices[-2] > 0 else 0
        roc_5 = (prices[-1] - prices[-5]) / prices[-5] if len(prices) >= 5 and prices[-5] > 0 else 0
        roc_10 = (prices[-1] - prices[-10]) / prices[-10] if len(prices) >= 10 and prices[-10] > 0 else 0
        
        # RSI
        rsi = self._calculate_rsi(prices, 14)
        
        # MACD-like features
        ema_fast = self._ema(prices[-12:], 12) if len(prices) >= 12 else prices[-1]
        ema_slow = self._ema(prices[-26:], 26) if len(prices) >= 26 else prices[-1]
        macd = ema_fast - ema_slow
        
        return {
            "momentum_roc_1": roc_1,
            "momentum_roc_5": roc_5,
            "momentum_roc_10": roc_10,
            "momentum_rsi": rsi,
            "momentum_macd": macd,
            "momentum_acceleration": roc_1 - roc_5,
        }
    
    def _volatility_features(self, prices: List[float]) -> Dict[str, float]:
        """Extract volatility features."""
        returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices)) if prices[i-1] > 0]
        
        if not returns:
            return {"volatility_std": 0, "volatility_atr": 0, "volatility_bb_width": 0}
        
        std = statistics.stdev(returns) if len(returns) > 1 else 0
        
        # ATR-like
        high_low = max(prices[-20:]) - min(prices[-20:]) if len(prices) >= 20 else 0
        atr = high_low / len(prices[-20:]) if len(prices) >= 20 else 0
        
        # Bollinger band width
        sma = statistics.mean(prices[-20:]) if len(prices) >= 20 else prices[-1]
        bb_std = statistics.stdev(prices[-20:]) if len(prices) >= 20 else 0
        bb_width = (4 * bb_std) / sma if sma > 0 else 0
        
        return {
            "volatility_std": std,
            "volatility_atr": atr,
            "volatility_bb_width": bb_width,
            "volatility_range_ratio": (max(returns) - min(returns)) if returns else 0,
        }
    
    def _volume_features(self, volumes: List[float], prices: List[float]) -> Dict[str, float]:
        """Extract volume features."""
        if not volumes or all(v == 0 for v in volumes):
            return {"volume_sma": 0, "volume_ratio": 1, "volume_price_corr": 0}
        
        current_vol = volumes[-1]
        avg_vol = statistics.mean(volumes[-20:]) if len(volumes) >= 20 else statistics.mean(volumes)
        
        # Volume-price correlation
        if len(volumes) >= 10 and len(prices) >= 10:
            vol_changes = [volumes[i] - volumes[i-1] for i in range(1, len(volumes[-10:]))]
            price_changes = [prices[i] - prices[i-1] for i in range(1, len(prices[-10:]))]
            corr = self._correlation(vol_changes, price_changes)
        else:
            corr = 0
        
        return {
            "volume_sma": avg_vol,
            "volume_ratio": current_vol / avg_vol if avg_vol > 0 else 1,
            "volume_price_corr": corr,
        }
    
    def _pattern_features(self, prices: List[float]) -> Dict[str, float]:
        """Extract pattern recognition features."""
        if len(prices) < 5:
            return {"pattern_higher_highs": 0, "pattern_lower_lows": 0, "pattern_doji": 0}
        
        # Count higher highs / lower lows
        higher_highs = sum(1 for i in range(1, min(5, len(prices))) 
                         if prices[-i] > prices[-i-1])
        lower_lows = sum(1 for i in range(1, min(5, len(prices))) 
                        if prices[-i] < prices[-i-1])
        
        # Doji-like pattern (small body, equal open/close)
        price_range = max(prices[-5:]) - min(prices[-5:])
        body_size = abs(prices[-1] - prices[-5])
        doji = 1 if price_range > 0 and body_size / price_range < 0.1 else 0
        
        return {
            "pattern_higher_highs": higher_highs / 4,
            "pattern_lower_lows": lower_lows / 4,
            "pattern_doji": doji,
        }
    
    def _time_features(self, timestamp: datetime) -> Dict[str, float]:
        """Extract time-based features."""
        return {
            "time_hour_sin": math.sin(2 * math.pi * timestamp.hour / 24),
            "time_hour_cos": math.cos(2 * math.pi * timestamp.hour / 24),
            "time_minute_sin": math.sin(2 * math.pi * timestamp.minute / 60),
            "time_day_of_week": timestamp.weekday() / 6,
        }
    
    def _ema(self, prices: List[float], period: int) -> float:
        """Calculate EMA."""
        if not prices:
            return 0
        multiplier = 2 / (period + 1)
        ema = prices[0]
        for price in prices[1:]:
            ema = (price * multiplier) + (ema * (1 - multiplier))
        return ema
    
    def _calculate_rsi(self, prices: List[float], period: int = 14) -> float:
        """Calculate RSI."""
        if len(prices) < period + 1:
            return 50
        
        changes = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        gains = [c if c > 0 else 0 for c in changes[-period:]]
        losses = [abs(c) if c < 0 else 0 for c in changes[-period:]]
        
        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period
        
        if avg_loss == 0:
            return 100
        
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    def _correlation(self, x: List[float], y: List[float]) -> float:
        """Calculate correlation coefficient."""
        if len(x) != len(y) or len(x) < 2:
            return 0
        
        mean_x, mean_y = statistics.mean(x), statistics.mean(y)
        std_x = statistics.stdev(x) if len(x) > 1 else 1
        std_y = statistics.stdev(y) if len(y) > 1 else 1
        
        if std_x == 0 or std_y == 0:
            return 0
        
        cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / (len(x) - 1)
        return cov / (std_x * std_y)


class NaiveBayesClassifier:
    """
    Simple Naive Bayes classifier for direction prediction.
    """
    
    def __init__(self):
        self.class_priors: Dict[str, float] = {}
        self.feature_stats: Dict[str, Dict[str, Tuple[float, float]]] = {}  # class -> feature -> (mean, std)
        self._trained = False
    
    def train(self, features_list: List[Dict[str, float]], labels: List[str]):
        """Train the classifier."""
        if not features_list or not labels:
            return
        
        # Calculate class priors
        class_counts = {}
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        total = len(labels)
        self.class_priors = {c: count / total for c, count in class_counts.items()}
        
        # Calculate feature statistics per class
        self.feature_stats = {}
        feature_names = list(features_list[0].keys())
        
        for cls in self.class_priors:
            self.feature_stats[cls] = {}
            class_features = [f for f, l in zip(features_list, labels) if l == cls]
            
            for fname in feature_names:
                values = [f.get(fname, 0) for f in class_features]
                if values:
                    mean = statistics.mean(values)
                    std = statistics.stdev(values) if len(values) > 1 else 1
                    self.feature_stats[cls][fname] = (mean, max(std, 0.0001))
        
        self._trained = True
    
    def predict(self, features: Dict[str, float]) -> Tuple[str, float]:
        """Predict class and confidence."""
        if not self._trained:
            return ("NEUTRAL", 0.5)
        
        log_probs = {}
        
        for cls in self.class_priors:
            log_prob = math.log(self.class_priors[cls])
            
            for fname, value in features.items():
                if fname in self.feature_stats[cls]:
                    mean, std = self.feature_stats[cls][fname]
                    # Gaussian probability
                    log_prob += self._log_gaussian(value, mean, std)
            
            log_probs[cls] = log_prob
        
        # Convert to probabilities
        max_log = max(log_probs.values())
        probs = {c: math.exp(lp - max_log) for c, lp in log_probs.items()}
        total = sum(probs.values())
        probs = {c: p / total for c, p in probs.items()}
        
        best_class = max(probs, key=probs.get)
        return (best_class, probs[best_class])
    
    def _log_gaussian(self, x: float, mean: float, std: float) -> float:
        """Log of Gaussian PDF."""
        return -0.5 * math.log(2 * math.pi * std * std) - 0.5 * ((x - mean) / std) ** 2


class KNNPredictor:
    """
    K-Nearest Neighbors predictor for price direction.
    """
    
    def __init__(self, k: int = 5):
        self.k = k
        self._training_data: List[Tuple[Dict[str, float], str]] = []
    
    def train(self, features_list: List[Dict[str, float]], labels: List[str]):
        """Store training data."""
        self._training_data = list(zip(features_list, labels))
    
    def predict(self, features: Dict[str, float]) -> Tuple[str, float]:
        """Predict using KNN."""
        if not self._training_data:
            return ("NEUTRAL", 0.5)
        
        # Calculate distances
        distances = []
        for train_features, label in self._training_data:
            dist = self._euclidean_distance(features, train_features)
            distances.append((dist, label))
        
        # Get k nearest
        distances.sort(key=lambda x: x[0])
        nearest = distances[:self.k]
        
        # Vote
        votes = {}
        for _, label in nearest:
            votes[label] = votes.get(label, 0) + 1
        
        best_label = max(votes, key=votes.get)
        confidence = votes[best_label] / self.k
        
        return (best_label, confidence)
    
    def _euclidean_distance(self, f1: Dict[str, float], f2: Dict[str, float]) -> float:
        """Calculate Euclidean distance between feature vectors."""
        common_keys = set(f1.keys()) & set(f2.keys())
        if not common_keys:
            return float('inf')
        
        return math.sqrt(sum((f1[k] - f2[k]) ** 2 for k in common_keys))


class LinearRegressor:
    """
    Simple linear regression for price change prediction.
    Uses gradient descent for training.
    """
    
    def __init__(self, learning_rate: float = 0.001, iterations: int = 1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights: Dict[str, float] = {}
        self.bias = 0.0
        self._trained = False
    
    def train(self, features_list: List[Dict[str, float]], targets: List[float]):
        """Train using gradient descent."""
        if not features_list or not targets:
            return
        
        # Initialize weights
        feature_names = list(features_list[0].keys())
        self.weights = {name: random.uniform(-0.01, 0.01) for name in feature_names}
        self.bias = 0.0
        
        # Normalize features
        means = {name: statistics.mean([f.get(name, 0) for f in features_list]) for name in feature_names}
        stds = {name: statistics.stdev([f.get(name, 0) for f in features_list]) or 1 for name in feature_names}
        
        normalized = [
            {name: (f.get(name, 0) - means[name]) / stds[name] for name in feature_names}
            for f in features_list
        ]
        
        # Gradient descent
        n = len(features_list)
        for _ in range(self.iterations):
            # Forward pass
            predictions = [self._predict_raw(f) for f in normalized]
            
            # Calculate gradients
            errors = [pred - target for pred, target in zip(predictions, targets)]
            
            for name in feature_names:
                gradient = sum(err * f.get(name, 0) for err, f in zip(errors, normalized)) / n
                self.weights[name] -= self.learning_rate * gradient
            
            self.bias -= self.learning_rate * sum(errors) / n
        
        # Store normalization parameters
        self._means = means
        self._stds = stds
        self._trained = True
    
    def predict(self, features: Dict[str, float]) -> float:
        """Predict price change."""
        if not self._trained:
            return 0.0
        
        # Normalize input
        normalized = {
            name: (features.get(name, 0) - self._means.get(name, 0)) / self._stds.get(name, 1)
            for name in self.weights
        }
        
        return self._predict_raw(normalized)
    
    def _predict_raw(self, features: Dict[str, float]) -> float:
        """Raw prediction without normalization."""
        return sum(self.weights.get(name, 0) * features.get(name, 0) for name in self.weights) + self.bias


class EnsemblePredictor:
    """
    Ensemble model combining multiple predictors.
    """
    
    def __init__(self):
        self.feature_extractor = FeatureExtractor()
        self.bayes = NaiveBayesClassifier()
        self.knn = KNNPredictor(k=5)
        self.regressor = LinearRegressor()
        self._training_buffer: deque = deque(maxlen=1000)
        self._min_training_samples = 100
    
    def add_observation(self, price_history: List[PriceUpdate], future_change: float):
        """Add a training observation."""
        features = self.feature_extractor.extract(price_history)
        if not features:
            return
        
        label = "UP" if future_change > 0.005 else "DOWN" if future_change < -0.005 else "NEUTRAL"
        self._training_buffer.append((features, label, future_change))
        
        # Retrain periodically
        if len(self._training_buffer) >= self._min_training_samples and len(self._training_buffer) % 50 == 0:
            self._train()
    
    def _train(self):
        """Train all models."""
        features_list = [f for f, _, _ in self._training_buffer]
        labels = [l for _, l, _ in self._training_buffer]
        changes = [c for _, _, c in self._training_buffer]
        
        self.bayes.train(features_list, labels)
        self.knn.train(features_list, labels)
        self.regressor.train(features_list, changes)
    
    def predict(self, price_history: List[PriceUpdate]) -> Prediction:
        """Generate ensemble prediction."""
        features = self.feature_extractor.extract(price_history)
        if not features:
            return Prediction("NEUTRAL", 0.5, 0.0, model_name="ensemble")
        
        # Get predictions from each model
        bayes_pred, bayes_conf = self.bayes.predict(features)
        knn_pred, knn_conf = self.knn.predict(features)
        reg_change = self.regressor.predict(features)
        
        # Combine predictions
        reg_direction = "UP" if reg_change > 0.002 else "DOWN" if reg_change < -0.002 else "NEUTRAL"
        
        # Vote
        votes = {bayes_pred: bayes_conf, knn_pred: votes.get(knn_pred, 0) + knn_conf}
        votes[reg_direction] = votes.get(reg_direction, 0) + 0.5
        
        final_direction = max(votes, key=votes.get)
        confidence = votes[final_direction] / sum(votes.values()) if votes else 0.5
        
        return Prediction(
            direction=final_direction,
            confidence=confidence,
            predicted_change=reg_change,
            model_name="ensemble",
            features_used=list(features.keys())
        )


class AdaptiveParameterTuner:
    """
    Dynamically adjusts strategy parameters based on recent performance.
    """
    
    def __init__(self, base_params: Dict[str, float]):
        self.base_params = base_params.copy()
        self.current_params = base_params.copy()
        self._performance_history: deque = deque(maxlen=50)
        self._param_history: Dict[str, deque] = {
            k: deque(maxlen=20) for k in base_params
        }
    
    def record_trade(self, params_used: Dict[str, float], pnl: float):
        """Record trade result for learning."""
        self._performance_history.append((params_used.copy(), pnl))
        
        for param, value in params_used.items():
            self._param_history[param].append((value, pnl))
    
    def get_adjusted_params(self) -> Dict[str, float]:
        """Get adjusted parameters based on recent performance."""
        if len(self._performance_history) < 20:
            return self.current_params.copy()
        
        adjusted = self.current_params.copy()
        
        for param in self.base_params:
            history = list(self._param_history[param])
            if len(history) < 10:
                continue
            
            # Find parameter values with best average PnL
            values = sorted(set(v for v, _ in history))
            if len(values) < 2:
                continue
            
            best_value = self.current_params[param]
            best_avg_pnl = float('-inf')
            
            for value in values:
                pnls = [pnl for v, pnl in history if v == value]
                if pnls:
                    avg_pnl = statistics.mean(pnls)
                    if avg_pnl > best_avg_pnl:
                        best_avg_pnl = avg_pnl
                        best_value = value
            
            # Move towards best value
            adjusted[param] = self.current_params[param] * 0.8 + best_value * 0.2
        
        self.current_params = adjusted
        return adjusted.copy()
    
    def reset(self):
        """Reset to base parameters."""
        self.current_params = self.base_params.copy()
        self._performance_history.clear()
        for dq in self._param_history.values():
            dq.clear()
