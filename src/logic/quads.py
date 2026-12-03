from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class Candle:
    symbol: str
    timeframe: str
    unix_time: int
    utc_time: datetime
    ny_time: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int

@dataclass
class MarketStateSnapshot:
    timestamp: int
    price: float
    quadrant_lower: int
    quadrant_upper: int

class Config:
    FIB_RATIOS = { "0%": 0.0, "20%": 0.20, "30Z%": 0.30, "50%": 0.50, "62%": 0.618, "79%": 0.786, "100%": 1.0}
    BOUNDARIES = (0, 200, 500, 800)
    MAPPING = {0: 200, 200: 300, 500: 300, 800: 200}

    #Pattern D Configurations
    PATTERN_D_WINDOW_SIZE = 8
    PATTERN_D_REQUIRED_INSIDE = 6
    PATTERN_D_MAX_OUTSIDE_STREAK = 2
    PATTERN_D_COMPRESSION_OFFSET = 0.20

class Fib:
    def __init__(self, ratios):
        self.ratios = ratios

    def calculate_levels(self, start, end):
        diff = end - start
        return {name : start + (ratio * diff) for name, ratio in self.ratios.items()}

class Quadrant:
    #Position Boundaries
    POSITIONS = {0: (0, 200), 200: (200, 500), 500: (500, 800), 800: (800, 1000)}

    def __init__(self, block_start:int, position_key: int):
        self.block_start = block_start
        self.position_key = position_key
        self.pos_lower, self.pos_upper = self.POSITIONS[position_key]

        #Price boundaries using position range
        self.lower = block_start + self.pos_lower
        self.upper = block_start + self.pos_upper
        self.range = self.upper - self.lower
        self.id =  position_key

    @property
    def name(self):
        return {0: "Q1", 200: "Q2", 500: "Q3", 800: "Q4"}[self.id]

    @property
    def index(self):
        #Quadrant Index: 0,1,2,3
        pos_map = {0:0, 200:1, 500:2, 800:3}
        block = self.lower // 1000
        return block * 4 + pos_map[self.id]

    def contains(self, price:float) -> bool:
        remainder = price % 1000
        return self.pos_lower <= remainder < self.pos_upper

    def __repr__(self):
        return f"{self.name} [{self.lower:.0f}-{self.upper:.0f}] (pos {self.pos_lower}-{self.pos_upper}, index={self.index})"

class Levels:
    def __init__(self, boundaries, mapping):
        self.boundaries = tuple(sorted(boundaries))
        self.mapping = mapping
    
    def get_lower_key(self, price):
        base = int(price // 1000) * 1000
        r = round(price % 1000, 6)

        for level in reversed(self.boundaries):
            if r >= level:
                return base+level
        return base

    def get_upper_key(self, lower):
        position_key = lower % 1000
        pos_lower, pos_upper = Quadrant.POSITIONS[position_key]

        return lower + (pos_upper - pos_lower)

    def get_quadrant(self, price):
        lower = self.get_lower_key(price)
        block_start = (price//1000)* 1000
        position_key = lower% 1000
        
        return Quadrant(block_start, position_key)

class MarketState:
    def __init__(self):
        #Quadrant State
        self.current_quadrant: Optional[Quadrant] = None
        self.previous_quadrant: Optional[Quadrant] = None
        self.current_candle: Optional[Candle] = None
        self.previous_candle: Optional[Candle] = None
        self.current_price: Optional[float] = None
        self.previous_price: Optional[float] = None        
        self.entry_timestamp: Optional[int] = None
        self.dwell_time: float = 0.0        
        self.quadrant_changed: bool = False        
        self.punch_event = None        
        self.last_snapshot: Optional[MarketStateSnapshot] = None

    def update(self, quadrant: Quadrant, candle: Candle):
        if quadrant is None:
            return         
        timestamp = candle.unix_time
        price = candle.close

        #First Initialization
        if self.current_quadrant is None:
            self.current_quadrant = quadrant
            self.previous_quadrant = None
            self.current_candle = candle
            self.previous_candle = None
            self.current_price = price
            self.previous_price = None
            self.entry_timestamp = timestamp
            self.dwell_time = 0.0
            self.quadrant_changed = False
            self.last_snapshot = MarketStateSnapshot(timestamp, price, quadrant.lower, quadrant.upper)
            return

        #Store Previous Values
        self.previous_quadrant = self.current_quadrant
        self.previous_candle = self.current_candle
        self.previous_price = self.current_price

        #Update Current Values
        self.current_quadrant = quadrant
        self.current_candle = candle
        self.current_price = price

        #Update Time
        self.dwell_time = timestamp - self.entry_timestamp

        #Check for Quadrant Change
        if self.previous_quadrant is not None:
            self.quadrant_changed = self.current_quadrant.index != self.previous_quadrant.index
        else:
            self.quadrant_changed = False
        
        #Reset Entry Time on Quadrant Change
        if self.quadrant_changed:
            self.entry_timestamp = timestamp
            self.dwell_time = 0.0
        else:
            self.dwell_time = timestamp - self.entry_timestamp
        
        #Update Snapshot
        self.last_snapshot = MarketStateSnapshot(timestamp, price, quadrant.lower, quadrant.upper)

    def has_quadrant_changed(self) -> bool:
        return self.quadrant_changed

class BasePattern:
    def __init__(self, pattern_name):
        self.pattern_name = pattern_name
        self.reset()

    def reset(self):
        self.active = False
        self.completed = False
        self.failed = False
        self.direction = None
        self.entry_index = None
        self.entry_quadrant = None

    def on_entry(self, candle, current_quadrant, previous_quadrant, direction):
        if previous_quadrant is None:
            return
        
        self.reset()
        self.active = True
        self.entry_quadrant = current_quadrant
        self.entry_index = current_quadrant.index
        self.direction = direction

    def update(self, state, candle=None):
        pass

    def _get_state_string(self):
        if self.completed:
            return "completed"
        elif self.failed:
            return "failed"
        elif self.active:
            return "active"
        return "inactive"

    def _result(self):
        return {
            "pattern": self.pattern_name,
            "state": self._get_state_string(),
            "active": self.active,
            "completed": self.completed,
            "failed": self.failed,
            "direction": self.direction,
            "entry_index": self.entry_index,
            "entry_quadrant": (
                self.entry_quadrant.lower if self.entry_quadrant else None,
                self.entry_quadrant.upper if self.entry_quadrant else None
            )
        }

class PatternA(BasePattern):
    """
    Pattern A: Expansion Tracker
    
    Tracks quadrant entries and exposes current position within quadrant
    using directional fib levels. Pattern E consumes this data.
    """
    
    def __init__(self):
        super().__init__("A")
        self.previous_index = None
        self.target_index = None
        self.bar_count = 0
        
        # Attempt tracking
        self.attempt_number = 0
        self.first_entry_time = None
        self.failure_count = 0
        self.attempt_history = []
        
        # Fib calculator (reusable)
        self.fib_calc = Fib(Config.FIB_RATIOS)
        
        # Current quadrant fib levels (updated on each update)
        self.current_fib_levels = None
        self.current_zone = None
        
        # Store reference to state for vector builder context
        self._state = None
        
    def reset(self):
        super().reset()
        self.previous_index = None
        self.target_index = None
        self.current_fib_levels = None
        self.current_zone = None
        self.bar_count = 0
    
    def full_reset(self):
        """Complete reset when target is reached or pattern abandoned"""
        self.reset()
        self.attempt_number = 0
        self.first_entry_time = None
        self.failure_count = 0
        self.attempt_history = []
    
    def on_entry(self, candle, current_q, previous_q, direction):
        if previous_q is None:
            return
        
        # Check if this is a new attempt
        is_new_attempt = (self.entry_index != current_q.index)
        
        if is_new_attempt or not self.active:
            self.attempt_number += 1
            if self.first_entry_time is None:
                self.first_entry_time = candle.unix_time
            
            self.attempt_history.append({
                "attempt": self.attempt_number,
                "entry_time": candle.unix_time,
                "entry_index": current_q.index,
                "result": None
            })
        
        super().on_entry(candle, current_q, previous_q, direction)
        self.previous_index = previous_q.index

        if direction == "up":
            self.target_index = self.entry_index + 1
        else:
            self.target_index = self.entry_index - 1

    def update(self, state, candle):
        if not self.active:
            return None
        
        # Store state reference for vector context
        self._state = state
        
        current_index = state.current_quadrant.index
        current_q = state.current_quadrant
        self.bar_count += 1
        
        # Update directional fib levels for current quadrant
        if self.direction == "up":
            self.current_fib_levels = self.fib_calc.calculate_levels(current_q.lower, current_q.upper)
        else:
            self.current_fib_levels = self.fib_calc.calculate_levels(current_q.upper, current_q.lower)
        
        # Update current zone
        self.current_zone = self._get_zone(state.current_price)
        
        # SUCCESS: reached target quadrant
        if current_index == self.target_index:
            self.completed = True
            self.active = False
            
            if self.attempt_history:
                self.attempt_history[-1]["exit_time"] = candle.unix_time
                self.attempt_history[-1]["result"] = "success"
                self.attempt_history[-1]["bars_to_target"] = self.bar_count
            
            return self._result()
        
        # FAILURE: returned to previous quadrant
        if self.direction == "up" and current_index <= self.previous_index:
            self.failed = True
            self.active = False
            
            if self.attempt_history:
                self.attempt_history[-1]["exit_time"] = candle.unix_time
                self.attempt_history[-1]["result"] = "failure"
            
            self.failure_count += 1
            return self._result()
        
        if self.direction == "down" and current_index >= self.previous_index:
            self.failed = True
            self.active = False
            
            if self.attempt_history:
                self.attempt_history[-1]["exit_time"] = candle.unix_time
                self.attempt_history[-1]["result"] = "failure"
            
            self.failure_count += 1
            return self._result()
        
        return self._result()
    
    def _get_zone(self, price):
        """Determine which zone price is in within current quadrant"""
        if self.current_fib_levels is None:
            return "unknown"
        
        pct20 = self.current_fib_levels["20%"]
        pct50 = self.current_fib_levels["50%"]
        pct62 = self.current_fib_levels["62%"]
        pct79 = self.current_fib_levels["79%"]
        
        if self.direction == "up":
            if price <= pct20:
                return "discount"
            elif price <= pct50:
                return "mid_low"
            elif price <= pct62:
                return "mid_high"
            elif price <= pct79:
                return "ote"
            else:
                return "extreme"
        else:
            if price >= pct20:
                return "discount"
            elif price >= pct50:
                return "mid_low"
            elif price >= pct62:
                return "mid_high"
            elif price >= pct79:
                return "ote"
            else:
                return "extreme"
    
    def get_current_zone(self, state):
        """Return current zone name - used by Pattern E"""
        return self.current_zone
    
    def get_fib_levels(self):
        """Return directional fib levels - used by Pattern E"""
        return self.current_fib_levels
    
    def in_ote(self, state):
        """Check if price is in OTE zone (62-79%)"""
        return self.current_zone == "ote"
    
    def get_ote_range(self):
        """Return (low, high) of OTE zone"""
        if self.current_fib_levels is None:
            return (None, None)
        return (self.current_fib_levels["62%"], self.current_fib_levels["79%"])
    
    def get_distance_to_target(self, state):
        """Distance from current price to target zone"""
        if self.current_fib_levels is None:
            return None
        current_price = state.current_price
        ote_low, ote_high = self.get_ote_range()
        
        if self.direction == "up":
            if current_price < ote_low:
                return ote_low - current_price
            else:
                return 0
        else:
            if current_price > ote_high:
                return current_price - ote_high
            else:
                return 0
    
    def _result(self):
        result = super()._result()
        result["target_index"] = self.target_index
        result["previous_index"] = self.previous_index
        result["current_zone"] = self.current_zone
        result["attempt_number"] = self.attempt_number
        result["failure_count"] = self.failure_count
        result["total_attempts"] = self.attempt_number
        result["first_entry_time"] = self.first_entry_time
        result["attempt_history"] = self.attempt_history
        
        return result

class PatternB(BasePattern):
    def __init__(self):
        super().__init__("B")
        self.previous_index = None
        self.previous_quadrant = None
        self.return_confirmed = False
    
    def reset(self):
        super().reset()
        self.previous_index = None
        self.previous_quadrant = None
        self.return_confirmed = False
    
    def on_entry(self, candle, current_q, previous_q, direction):
        if previous_q is None:
            return
        
        super().on_entry(candle, current_q, previous_q, direction)
        self.previous_index = previous_q.index
        self.previous_quadrant = previous_q
        self.return_confirmed = False
    
    def update(self, state):
        if not self.active:
            return None
        
        current_index = state.current_quadrant.index
        
        if self.direction == "up" and current_index > self.entry_index:
            self.failed = True
            self.active = False
            return self._result()
        
        if self.direction == "down" and current_index < self.entry_index:
            self.failed = True
            self.active = False
            return self._result()
        
        if current_index == self.previous_index:
            self.return_confirmed = True
        
        if self.return_confirmed and current_index == self.previous_index:
            self.completed = True
            self.active = False
            return self._result()
        
        return self._result()
    
    def _result(self):
        result = super()._result()
        result["previous_index"] = self.previous_index
        result["return_confirmed"] = self.return_confirmed
        result["previous_quadrant"] = (
            self.previous_quadrant.lower if self.previous_quadrant else None,
            self.previous_quadrant.upper if self.previous_quadrant else None
        )
        return result
   
class PatternC(BasePattern):
    """
    Pattern C: Oscillation Within ±20% of Key Level
    
    Tracks price bouncing within ±20% of the key level (quadrant lower boundary).
    Success: Price breaks above +20%
    Failure: Price breaks below -20%
    
    This captures "market testing the level" before deciding direction.
    """
    
    def __init__(self):
        super().__init__("C")
        
        # Zone tracking
        self.key_level = None           # Quadrant lower boundary
        self.upper_bound = None         # +20% of key level
        self.lower_bound = None         # -20% of key level
        
        # State tracking
        self.oscillation_count = 0      # Number of bounces within zone
        self.inside_zone = False        # Currently inside oscillation zone
        self.broke_above = False        # Success
        self.broke_below = False        # Failure
        
        self.entry_price = None
    
    def reset(self):
        super().reset()
        self.key_level = None
        self.upper_bound = None
        self.lower_bound = None
        self.oscillation_count = 0
        self.inside_zone = False
        self.broke_above = False
        self.broke_below = False
        self.entry_price = None
        self._last_price = None
    
    def on_entry(self, candle, current_quadrant, previous_quadrant, direction):
        if previous_quadrant is None:
            return
        
        super().on_entry(candle, current_quadrant, previous_quadrant, direction)
        
        # Key level is the lower boundary of the quadrant we just entered
        self.key_level = current_quadrant.lower
        self.entry_price = candle.close
        
        # Calculate ±20% bounds
        offset = current_quadrant.range * 0.20  # 20% of quadrant range
        self.upper_bound = self.key_level + offset
        self.lower_bound = self.key_level - offset
        
        # Start inside the zone
        self.inside_zone = True
        self.oscillation_count = 0
    
    def update(self, state):
        if not self.active:
            return None
        
        price = state.current_price
        current_index = state.current_quadrant.index
        
        # Check for breakout above (SUCCESS)
        if price > self.upper_bound:
            self.broke_above = True
            self.inside_zone = False
            self.completed = True
            self.active = False
            return self._result()
        
        # Check for breakdown below (FAILURE)
        if price < self.lower_bound:
            self.broke_below = True
            self.inside_zone = False
            self.failed = True
            self.active = False
            return self._result()
        
        # Still inside zone - count oscillations
        # Track price direction changes to count bounces
        if self._last_price is not None:
            if (self._last_price < self.key_level and price > self.key_level) or \
            (self._last_price > self.key_level and price < self.key_level):
                self.oscillation_count += 1
        self._last_price = price
        
        return self._result()
    
    def _result(self):
        result = super()._result()
        result["key_level"] = self.key_level
        result["upper_bound"] = self.upper_bound
        result["lower_bound"] = self.lower_bound
        result["oscillation_count"] = self.oscillation_count
        result["inside_zone"] = self.inside_zone
        result["broke_above"] = self.broke_above
        result["broke_below"] = self.broke_below
        result["entry_price"] = self.entry_price
        return result

class PatternD(BasePattern):
    """
    Pattern D: Dynamic Compression Tracker
    
    Tracks consolidation around key level with dynamic range adjustment.
    - Range can be asymmetric (e.g., 45 pips up, 35 pips down)
    - Still respects ±20% max boundary of quadrant
    - Adjusts range based on actual price action
    - Exits on 2 consecutive closes outside dynamic range
    """
    
    def __init__(self):
        super().__init__("D")
        self.window_size = Config.PATTERN_D_WINDOW_SIZE
        self.required_inside = Config.PATTERN_D_REQUIRED_INSIDE
        self.max_outside_streak = Config.PATTERN_D_MAX_OUTSIDE_STREAK
        self.offset = Config.PATTERN_D_COMPRESSION_OFFSET
        
        # Core state
        self.validated = False
        self.bars_inside = 0
        self.bar_count = 0
        self.entry_time = None
        self.exit_time = None
        
        # Dynamic range tracking
        self.upper_bound_initial = None      # Initial ±20% upper
        self.lower_bound_initial = None      # Initial ±20% lower
        self.upper_bound_dynamic = None      # Adjusted upper (tighter)
        self.lower_bound_dynamic = None      # Adjusted lower (tighter)
        self.range_high = None               # Actual high within zone
        self.range_low = None                # Actual low within zone
        
        # Exit tracking
        self.outside_streak = 0
        self.exit_direction = None           # "up" or "down"
        
        # Statistics
        self.upper_compression_pips = None   # How tight on upper side
        self.lower_compression_pips = None   # How tight on lower side
        self.total_range_pips = None         # Total consolidation range
    
    def reset(self):
        super().reset()
        self.validated = False
        self.bars_inside = 0
        self.bar_count = 0
        self.entry_time = None
        self.exit_time = None
        
        self.upper_bound_initial = None
        self.lower_bound_initial = None
        self.upper_bound_dynamic = None
        self.lower_bound_dynamic = None
        self.range_high = None
        self.range_low = None
        
        self.outside_streak = 0
        self.exit_direction = None
        
        self.upper_compression_pips = None
        self.lower_compression_pips = None
        self.total_range_pips = None
    
    def on_entry(self, candle, current_quadrant, previous_quadrant, direction):
        if previous_quadrant is None:
            return
        
        super().on_entry(candle, current_quadrant, previous_quadrant, direction)
        self.entry_time = candle.unix_time
        
        # Calculate initial ±20% bounds (max allowed)
        # Uses self.direction from BasePattern
        offset = current_quadrant.range * self.offset
        
        if self.direction == "up":
            self.lower_bound_initial = current_quadrant.lower
            self.upper_bound_initial = current_quadrant.lower + offset
        else:
            self.lower_bound_initial = current_quadrant.lower - offset
            self.upper_bound_initial = current_quadrant.lower
        
        # Initialize dynamic bounds to initial bounds
        self.lower_bound_dynamic = self.lower_bound_initial
        self.upper_bound_dynamic = self.upper_bound_initial
        
        # Initialize range tracking
        self.range_high = candle.close
        self.range_low = candle.close
    
    def update(self, candle):
        if not self.active:
            return None
        
        price = candle.close
        self.bar_count += 1
        
        # Update actual range within the zone
        self.range_high = max(self.range_high, price)
        self.range_low = min(self.range_low, price)
        
        # DYNAMIC RANGE ADJUSTMENT
        # Tighten bounds based on actual price action
        self._adjust_dynamic_bounds(price)
        
        # Check if price is inside dynamic bounds
        inside = self.lower_bound_dynamic <= price <= self.upper_bound_dynamic
        
        if inside:
            self.bars_inside += 1
            self.outside_streak = 0
        else:
            self.outside_streak += 1
        
        # Validation: 6+ bars inside dynamic range
        if not self.validated and self.bars_inside >= self.required_inside:
            self.validated = True
            self._calculate_compression_stats()
        
        # EXIT: 2 consecutive closes outside dynamic range
        if self.outside_streak >= self.max_outside_streak:
            self.failed = True
            self.active = False
            self.exit_time = candle.unix_time
            
            # Determine exit direction
            if price > self.upper_bound_dynamic:
                self.exit_direction = "up"
            elif price < self.lower_bound_dynamic:
                self.exit_direction = "down"
            
            return self._result()
        
        # Window completion (8 bars)
        if self.bar_count > self.window_size:
            if self.validated:
                self.completed = True
            else:
                self.failed = True
            self.active = False
            self.exit_time = candle.unix_time
            return self._result()
        
        return self._result()
    
    def _adjust_dynamic_bounds(self, price):
        """
        Adjust dynamic bounds to tighten around actual price action.
        Allows asymmetric consolidation.
        """
        # Only adjust after we have some bars
        if self.bar_count < 2:
            return
        
        # Tighten upper bound if price is consistently lower
        if price < self.upper_bound_dynamic:
            # Don't tighten more than 10% below initial
            range_width = self.upper_bound_initial - self.lower_bound_initial
            min_upper = self.upper_bound_initial - (range_width * 0.1)
            self.upper_bound_dynamic = max(min_upper, price + 0.01)  # 1 pip buffer
        
        # Tighten lower bound if price is consistently higher
        if price > self.lower_bound_dynamic:
            # Don't tighten more than 10% above initial
            range_width = self.upper_bound_initial - self.lower_bound_initial
            max_lower = self.lower_bound_initial + (range_width * 0.1)
            self.lower_bound_dynamic = min(max_lower, price - 0.01)  # 1 pip buffer
    
    def _calculate_compression_stats(self):
        """Calculate how tight the consolidation is on each side"""
        if self.lower_bound_initial and self.upper_bound_initial:
            self.upper_compression_pips = abs(self.upper_bound_initial - self.range_high)
            self.lower_compression_pips = abs(self.range_low - self.lower_bound_initial)
            self.total_range_pips = self.range_high - self.range_low
    
    def _get_state_string(self):
        if self.completed:
            return "completed"
        elif self.validated and self.active:
            return "valid"
        elif self.failed:
            return "failed"
        elif self.active:
            return "active"
        return "inactive"
    
    def _result(self):
        result = super()._result()
        result["state"] = self._get_state_string()
        result["validated"] = self.validated
        result["bars_inside"] = self.bars_inside
        result["bar_count"] = self.bar_count
        result["outside_streak"] = self.outside_streak
        
        # Dynamic range info
        result["lower_initial"] = self.lower_bound_initial
        result["upper_initial"] = self.upper_bound_initial
        result["lower_dynamic"] = self.lower_bound_dynamic
        result["upper_dynamic"] = self.upper_bound_dynamic
        result["range_high"] = self.range_high
        result["range_low"] = self.range_low
        
        # Compression stats
        result["upper_compression_pips"] = self.upper_compression_pips
        result["lower_compression_pips"] = self.lower_compression_pips
        result["total_range_pips"] = self.total_range_pips
        
        # Exit info
        result["exit_direction"] = self.exit_direction
        
        result["entry_time"] = self.entry_time
        result["exit_time"] = self.exit_time
        return result

class PatternE(BasePattern):
    """
    Pattern E: In-Quadrant Expansion Continuation
    
    After price expands into a new quadrant:
    - Path A: Direct expansion to 62-79% (target zone)
    - Path B: 50% → reset to 20% → expansion to 62-79%
    
    Fib is directional: 20% always = deep retracement zone
    """
    
    def __init__(self):
        super().__init__("E")
        self.fib_calc = Fib(Config.FIB_RATIOS)
        self.mid_reached = False
        self.reset_zone_touched = False
        self.completion_path = None
    
    def reset(self):
        super().reset()
        self.mid_reached = False
        self.reset_zone_touched = False
        self.completion_path = None
    
    def on_entry(self, candle, current_q, previous_q, direction):
        if previous_q is None:
            return
        
        super().on_entry(candle, current_q, previous_q, direction)
        self.mid_reached = False
        self.reset_zone_touched = False
        self.completion_path = None
    
    def update(self, state):
        if not self.active:
            return None
        
        price = state.current_price
        current_q = state.current_quadrant
        
        # Directional fib based on move direction
        if self.direction == "up":
            fib_levels = self.fib_calc.calculate_levels(current_q.lower, current_q.upper)
        else:
            fib_levels = self.fib_calc.calculate_levels(current_q.upper, current_q.lower)
        
        # Zones (same for both directions - fib handles direction)
        reset_zone = fib_levels["20%"]      # Deep retracement (20%)
        mid_level = fib_levels["50%"]       # Equilibrium (50%)
        target_low = fib_levels["62%"]      # OTE start (62%)
        target_high = fib_levels["79%"]     # OTE end (79%)
        
        # FAILURE: left the quadrant (broke previous structure)
        if self.direction == "up" and price < current_q.lower:
            self.failed = True
            self.active = False
            return self._result()
        
        if self.direction == "down" and price > current_q.upper:
            self.failed = True
            self.active = False
            return self._result()
        
        # ============================================================
        # PATH A: Direct expansion to target (62-79%)
        # No reset needed - just monitor if price reaches target
        # ============================================================
        
        # Track midpoint participation (50%) - required for Path B
        if price >= mid_level:
            self.mid_reached = True
        
        # ============================================================
        # PATH B: Qualified internal reset
        # Sequence: 50% reached → reset to 20% zone → expansion to target
        # ============================================================
        
        # Only after 50% is reached, check for reset to 20% zone
        if self.mid_reached:
            if price <= reset_zone:
                self.reset_zone_touched = True
        
        # ============================================================
        # COMPLETION: Reached target zone (62-79%)
        # Works for both paths:
        # - Path A: Direct without reset
        # - Path B: After reset_zone_touched = True
        # ============================================================
        
        if target_low <= price <= target_high:
            self.completed = True
            self.active = False
            
            # Determine which path was taken
            if self.reset_zone_touched:
                self.completion_path = "reset_then_expand"
            else:
                self.completion_path = "direct_expansion"
            
            return self._result()
        
        return self._result()
    
    def _result(self):
        result = super()._result()
        result["completion_path"] = self.completion_path
        result["mid_reached"] = self.mid_reached
        result["reset_zone_touched"] = self.reset_zone_touched
        return result

class PatternF(BasePattern):  # Touch a key level - reverse into the same quadrant -- w ewill build this
    def __init__(self):
        super().__init__("F")
    
    def update(self, state):
        if not self.active:
            return None
        return self._result()

class OnEntry:
    def __init__(self, patterns):
        self.patterns = patterns

    def trigger(self, state, candle):
        if not state.quadrant_changed:
            return
        
        previous_quadrant = state.previous_quadrant
        current_quadrant = state.current_quadrant

        # Centralized Direction for all Patterns
        if previous_quadrant is None:
            direction = None
        else:
            direction = "up" if current_quadrant.index > previous_quadrant.index else "down"
            
        for pattern in self.patterns:
            if hasattr(pattern, 'on_entry'):
                pattern.on_entry(candle, current_quadrant, previous_quadrant, direction)

if __name__ == "__main__":
    # Initialize components
    levels = Levels(Config.BOUNDARIES, Config.MAPPING)
    state = MarketState()
    
    # Create all patterns
    pattern_a = PatternA()
    pattern_b = PatternB()
    pattern_c = PatternC()
    pattern_d = PatternD()
    pattern_e = PatternE()
    
    # Register all patterns with OnEntry
    on_entry = OnEntry([pattern_a, pattern_b, pattern_c, pattern_d, pattern_e])
    
    # Process candles (assuming you have a list of candles)
    # for candle in candles:
    #     quadrant = levels.get_quadrant(candle.close)
    #     state.update(quadrant, candle)
    #     on_entry.trigger(state, candle)
    #     
    #     # Update each pattern
    #     result_a = pattern_a.update(state, candle)
    #     result_b = pattern_b.update(state)
    #     result_c = pattern_c.update(state)
    #     result_d = pattern_d.update(candle)
    #     result_e = pattern_e.update(state)
    #     
    #     # Pattern A: Clean expansion
    #     if result_a and result_a["state"] == "completed":
    #         print(f"Pattern A: {result_a['direction']} expansion to index {result_a['target_index']} (attempt {result_a.get('attempt_number', 1)})")
    #     
    #     # Pattern B: Complete failure / reversal
    #     if result_b and result_b["state"] == "completed":
    #         print(f"Pattern B: Failed {result_b['direction']} break, returned to previous quadrant index {result_b['previous_index']}")
    #     
    #     # Pattern C: False start oscillation
    #     if result_c and result_c["state"] == "completed":
    #         print(f"Pattern C: Success after {result_c.get('oscillation_count', 0)} oscillations around key level {result_c.get('key_level')}")
    #     
    #     # Pattern D: Compression
    #     if result_d and result_d["state"] in ["completed", "valid"]:
    #         if result_d["state"] == "completed":
    #             print(f"Pattern D: Compression completed - {result_d['bars_inside']}/{result_d['bar_count']} bars inside zone")
    #         else:
    #             print(f"Pattern D: Compression valid - {result_d['bars_inside']}/{result_d['bar_count']} bars inside zone")
    #     
    #     # Pattern E: In-quadrant expansion to OTE
    #     if result_e and result_e["state"] == "completed":
    #         print(f"Pattern E: {result_e['completion_path']} to target zone (62-79%)")
    
    print("System ready. Processing candles...")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    