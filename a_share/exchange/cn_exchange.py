"""
A-share aware Exchange for qlib.

Subclasses qlib's default ``Exchange`` and adds rules the upstream engine does
not enforce natively:

1. **Explicit T+1 settlement** -- shares bought on day T cannot be sold on day T.
   The default qlib Exchange only models T+1 implicitly via label shifting; this
   class enforces it at the order level.
2. **Per-board price limits** -- reads ``$limit_up_pct`` / ``$limit_dn_pct`` fields
   produced by the data pipeline (主板 10%, 创业板/科创板 20%, ST 5%, etc.) so
   limit detection is board-aware rather than a flat 9.5%.
3. **A-share fee model** -- commissions, stamp duty (sell side), and transfer fees
   with configurable rates, replacing the legacy 0.15%/0.25% defaults.

Usage in a workflow config::

    exchange_kwargs:
        exchange:
            class: CNExchange
            module_path: a_share.exchange.cn_exchange
            kwargs:
                open_cost: 0.0003
                close_cost: 0.0013
                min_cost: 5
                enforce_t1: true
                use_board_limits: true

``get_exchange`` in qlib calls ``init_instance_by_config`` when ``exchange`` is
present, so no core files need to be touched.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qlib.backtest.decision import Order  # noqa: E402
from qlib.backtest.exchange import Exchange  # noqa: E402


# Current (2023-08 onwards) A-share fee components, as fractions:
#   佣金 commission: ~0.025% (万2.5) each side, min 5 yuan
#   印花税 stamp duty: 0.05% sell side only (halved from 0.1% in Aug 2023)
#   过户费 transfer fee: 0.001% each side
# open_cost  = commission + transfer = 0.00025 + 0.00001 = 0.00026
# close_cost = commission + stamp + transfer = 0.00025 + 0.0005 + 0.00001 = 0.00076
DEFAULT_OPEN_COST = 0.00026
DEFAULT_CLOSE_COST = 0.00076
DEFAULT_MIN_COST = 5.0


class CNExchange(Exchange):
    """Exchange with explicit T+1 and board-aware price limits."""

    def __init__(
        self,
        *args: Any,
        enforce_t1: bool = True,
        use_board_limits: bool = True,
        limit_buffer: float = 0.001,
        open_cost: float = DEFAULT_OPEN_COST,
        close_cost: float = DEFAULT_CLOSE_COST,
        min_cost: float = DEFAULT_MIN_COST,
        **kwargs: Any,
    ) -> None:
        # If board limits are on and the caller did not set an explicit threshold,
        # use expression fields.  ``Exchange`` will treat a tuple as LT_TP_EXP.
        if use_board_limits and "limit_threshold" not in kwargs:
            # NOTE: qlib's expression parser does not support unary minus applied
            # to a parenthesized binary expression (`-(Sub)` -> TypeError), so we
            # express the sell-side limit as `$change + limit <= buffer` math.
            # limit_buy  : change >= up_pct - buffer  (near upper limit -> can't buy)
            # limit_sell : change <= -(dn_pct - buffer) == change + dn_pct <= buffer
            kwargs["limit_threshold"] = (
                f"$change >= $limit_up_pct - {limit_buffer}",
                f"$change + $limit_dn_pct <= {limit_buffer}",
            )
        super().__init__(
            *args,
            open_cost=open_cost,
            close_cost=close_cost,
            min_cost=min_cost,
            **kwargs,
        )
        self.enforce_t1 = enforce_t1
        self.use_board_limits = use_board_limits
        # {trade_date: {stock_id: amount bought that day}}
        self._bought_today: dict[pd.Timestamp, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        # {stock_id: set of dates bought} -- kept for fast T+1 checks
        self._buy_dates: dict[str, set] = defaultdict(set)

    # ------------------------------------------------------------------ #
    # T+1 enforcement
    # ------------------------------------------------------------------ #
    def _trade_date(self, order: Order) -> pd.Timestamp:
        """Normalize an order's dealing interval to a trading date key."""
        ts = order.end_time if order.end_time is not None else order.start_time
        return pd.Timestamp(ts).normalize()

    def check_order(self, order: Order) -> bool:
        """Reject same-day sell of shares bought on T (explicit T+1)."""
        if not super().check_order(order):
            return False
        if self.enforce_t1 and order.direction == Order.SELL:
            trade_date = self._trade_date(order)
            if trade_date in self._buy_dates.get(order.stock_id, set()):
                # In A-shares, shares bought today are not sellable today.
                return False
        return True

    def deal_order(
        self,
        order: Order,
        trade_account=None,
        position=None,
        dealt_order_amount=None,
    ):
        """Wrap deal_order to record buys for T+1 tracking."""
        if dealt_order_amount is None:
            dealt_order_amount = defaultdict(float)

        trade_val, trade_cost, trade_price = super().deal_order(
            order,
            trade_account=trade_account,
            position=position,
            dealt_order_amount=dealt_order_amount,
        )
        # Only record successful buys (deal_amount > 0, finite price).
        if (
            self.enforce_t1
            and order.direction == Order.BUY
            and order.deal_amount and order.deal_amount > 0
            and trade_price is not None
            and not np.isnan(trade_price)
        ):
            trade_date = self._trade_date(order)
            self._bought_today[trade_date][order.stock_id] += float(order.deal_amount)
            self._buy_dates[order.stock_id].add(trade_date)
        return trade_val, trade_cost, trade_price

    def get_bought_amount(self, stock_id: str, trade_date) -> float:
        """Expose amount bought by a stock on a given date (for strategies/debug)."""
        return self._bought_today.get(pd.Timestamp(trade_date).normalize(), {}).get(stock_id, 0.0)


if __name__ == "__main__":
    print("CNExchange defaults:", DEFAULT_OPEN_COST, DEFAULT_CLOSE_COST, DEFAULT_MIN_COST)
