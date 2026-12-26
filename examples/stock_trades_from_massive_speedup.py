#!/usr/bin/env python
"""Training and simulation stub for massive_speedup market data."""

from __future__ import annotations

import argparse
import datetime as dt
import heapq
from pathlib import Path
import math

import kalman
import massive_speedup


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--trade-delay-ns", type=int, default=150_000_000)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--train-start-date", required=True)
    parser.add_argument("--train-stop-date", required=True)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--stop-date", required=True)
    parser.add_argument("--volume-scale", type=float, default=1.0)
    args = parser.parse_args()

    train_start_date = dt.date.fromisoformat(args.train_start_date)
    train_stop_date = dt.date.fromisoformat(args.train_stop_date)
    start_date = dt.date.fromisoformat(args.start_date)
    stop_date = dt.date.fromisoformat(args.stop_date)
    if train_stop_date < train_start_date:
        parser.error("--train-stop-date must be on or after --train-start-date")
    if stop_date < start_date:
        parser.error("--stop-date must be on or after --start-date")

    tuner = kalman.LinearKalmanTuner(3, 1, dt=1.0, model="constant-velocity")
    params = None
    for offset in range((train_stop_date - train_start_date).days + 1):
        date = train_start_date + dt.timedelta(days=offset)
        trades = massive_speedup.StockTradeDatabase(args.database, date.isoformat(), args.symbol)
        values = []
        delta_ts = []
        for trade in trades.iterate_bounded(trades.market_open, trades.market_close):
            values.append(float(math.log(trade.price)))
            delta_ts.append(max(float(trade.size) * args.volume_scale, 1.0e-12))
        if values:
            params = tuner.update(values, delta_ts)
    if params is None:
        raise SystemExit("training range contains no market-session trades")

    holding = False
    profit = 0
    trade_count = 0
    measurement_variance = 1.0
    for offset in range((stop_date - start_date).days + 1):
        date = start_date + dt.timedelta(days=offset)
        try:
            trades = massive_speedup.StockTradeDatabase(args.database, date.isoformat(), args.symbol)
        except Exception:
            continue
        try:
            quotes = massive_speedup.StockQuoteDatabase(args.database, date.isoformat(), args.symbol)
        except Exception:
            continue
        kf = kalman.LinearKalmanFilter(*params)
        last_quote = None
        quote_index  = None
        for record in heapq.merge(
            trades.iterate_bounded(trades.market_open, trades.market_close),
            quotes.iterate_bounded(quotes.market_open, quotes.market_close),
            key=lambda record: record.sip_timestamp,
        ):
            if isinstance(record, massive_speedup.StockTrade):
                delta_t = max(float(record.size) * args.volume_scale, 1.0e-12)
                kf.update([math.log(float(record.price))], delta_t, measurement_variance)
                if last_quote is None:
                    if len(quotes) == 0:
                        continue
                    last_quote = quotes[0]
                quote_index = quotes.index_before_timestamp(record.sip_timestamp + args.trade_delay_ns)
                if quote_index < 0:
                    quote_index = 0
                elif quotes[quote_index].sip_timestamp < record.sip_timestamp + args.trade_delay_ns:
                    quote_index += 1
                if quote_index >= len(quotes):
                    continue
                delayed_quote = quotes[quote_index]
                if holding:
                    if kf.x[1] > 0:

                        profit += delayed_quote.bid_price
                        holding = False
                else:
                    if kf.x[1] < 0:
                        profit -= delayed_quote.ask_price
                        holding = True
                        trade_count += 1
            else:
                if record.ask_price > 0 and record.bid_price > 0:
                    last_quote = record
                    spread = max(float(math.log(last_quote.ask_price)) - math.log(float(last_quote.bid_price)), 1.0e-12)
                    measurement_variance = spread * spread / 4.0

        if holding:
            profit += last_quote.bid_price
        print(profit, trade_count)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
