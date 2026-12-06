BarClosed(symbol, tf, candle)
    │
    ├─► detect_nodes()            → raw FractalNodes (pure)
    │
    ├─► label_structure()         → labeled nodes HH/HL/LH/LL/first (pure)
    │
    ├─► collapse_structure()      → compressed swings (pure)  ← NEW
    │
    ├─► pair_swings()             → adjacent pairs (pure, existing)
    │
    ├─► LegTracker.update()       → LegConfirmed event         ← NEW
    │
    └─► FibObservationTracker     → Fib events against confirmed leg ← NEW