from datetime import datetime
from src.data_structures.structures import (DayOfWeek,KillZone,KillZones,SessionLabel)


class SessionResolver:
    """
    Resolves trading day, calendar date, and kill zone
    from a NY-aligned timestamp.
    """

    @staticmethod
    def resolve_day(ts: datetime) -> DayOfWeek:
        weekday = ts.weekday()  # Monday = 0

        if weekday == 0:
            return DayOfWeek.MONDAY
        if weekday == 1:
            return DayOfWeek.TUESDAY
        if weekday == 2:
            return DayOfWeek.WEDNESDAY
        if weekday == 3:
            return DayOfWeek.THURSDAY
        if weekday == 4:
            return DayOfWeek.FRIDAY

        return DayOfWeek.SUNDAY

    @staticmethod
    def resolve_killzone(ts: datetime) -> KillZone:
        t = ts.time()

        for zone, window in KillZones.MAP.items():
            if window.contains(t):
                return zone

        return KillZone.NO_TRADE

    @classmethod
    def resolve(cls, ts: datetime) -> SessionLabel:
        """
        Single public entry point.
        """
        return SessionLabel(
            date=ts.date(),
            day=cls.resolve_day(ts),
            killzone=cls.resolve_killzone(ts),
        )

