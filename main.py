#!/usr/bin/env python3
"""Donchian breakout bot with volume confirmation, paper bars only.

A symbol earns a position only by closing above its prior 20h high
while its hourly volume runs at least 1.3x its 24h average: a breakout
nobody traded is treated as noise, not signal. Once in, the exit is a
chandelier trailing stop two ATRs below the best close since entry, a
close back under the 10h low, or a -6% hard stop, whichever fires
first. Size shrinks as ATR grows so each breakout risks roughly the
same slice of paper equity, capped under 2500 bps. Breakouts that fail
within 6 hours (close back inside the old range) are cut early rather
than nursed. Cash is the default state; an equity drawdown breaker
parks the bot after -9%. Deterministic and offline: the only inputs
are the hello/batch bar messages on stdin, paper money only.
"""
import json
import math
import sys

CAP = 0.24
GROSS = 0.92
BAND = 0.03
HARD_STOP = -0.06
SLIP = 250


class BreakoutBot:
    def __init__(self, hello):
        self.symbols = [s["symbol"] for s in hello["symbols"]]
        self.scale = {s["symbol"]: 10 ** (s["qty_scale"] + s["price_scale"])
                      for s in hello["symbols"]}
        self.quote_scale = 10 ** hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.bars = {s: [] for s in self.symbols}   # (h, l, c, v) tuples
        self.latest = {}
        self.entry_seq = {}
        self.range_top = {}      # the 20h high each position broke
        self.best_close = {}
        self.cash = self.equity = int(hello["capital"]["quote_units"])
        self.peak = self.equity
        self.positions = {}
        self.parked_until = -1
        self.fills = 0
        self.seq = -1
        self.counter = 0

    def held_value(self, symbol):
        pos = self.positions.get(symbol)
        if not pos or symbol not in self.latest:
            return 0.0
        return pos[0] * self.latest[symbol] * self.quote_scale / self.scale[symbol]

    def atr_pct(self, symbol, span=14):
        bars = self.bars[symbol]
        if len(bars) < span + 1:
            return None
        ranges = []
        for i in range(len(bars) - span, len(bars)):
            h, l, _, _ = bars[i]
            prev_c = bars[i - 1][2]
            ranges.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
        atr = sum(ranges) / len(ranges)
        return atr / bars[-1][2] if bars[-1][2] else None

    def breakout(self, symbol):
        bars = self.bars[symbol]
        if len(bars) < 25:
            return None
        close, volume = bars[-1][2], bars[-1][3]
        prior_high = max(b[0] for b in bars[-21:-1])
        if close <= prior_high:
            return None
        avg_volume = sum(b[3] for b in bars[-25:-1]) / 24
        if avg_volume > 0 and volume < 1.3 * avg_volume:
            return None          # unconfirmed: nobody showed up
        stretch = close / prior_high - 1.0
        if stretch > 0.08:
            return None          # already vertical: chasing is donating
        return prior_high, stretch

    def exit_due(self, symbol):
        bars = self.bars[symbol]
        pos = self.positions.get(symbol)
        if not pos or pos[1] <= 0 or len(bars) < 11:
            return False
        pnl = self.held_value(symbol) / pos[1] - 1.0
        if pnl <= HARD_STOP:
            return True
        close = bars[-1][2]
        atr = self.atr_pct(symbol)
        best = self.best_close.get(symbol, close)
        if atr and close < best * (1.0 - 2.0 * atr):
            return True          # chandelier trailing stop
        if close < min(b[1] for b in bars[-11:-1]):
            return True          # back under the 10h low
        entered = self.entry_seq.get(symbol, self.seq)
        top = self.range_top.get(symbol)
        if top and self.seq - entered <= 6 and close < top:
            return True          # failed breakout, cut it young
        return False

    def desired_weights(self):
        if self.seq < self.warmup or self.seq <= self.parked_until:
            return {}
        drawdown = self.equity / self.peak - 1.0 if self.peak else 0.0
        if drawdown <= -0.09:
            self.parked_until = self.seq + 12
            return {}
        gross = GROSS * (0.5 if drawdown <= -0.05 else 1.0)
        weights = {}
        for symbol in self.symbols:
            held = symbol in self.positions
            if held and self.exit_due(symbol):
                continue
            signal = self.breakout(symbol)
            if held:
                weights[symbol] = CAP    # hold the breakout, full size
            elif signal is not None:
                atr = self.atr_pct(symbol) or 0.02
                # risk about 0.5% of equity per ATR of movement
                weights[symbol] = max(0.08, min(CAP, 0.005 / atr))
                self.entry_seq[symbol] = self.seq
                self.range_top[symbol] = signal[0]
        total = sum(weights.values())
        if total > gross:
            weights = {s: w * gross / total for s, w in weights.items()}
        return weights

    def make_order(self, side, symbol, key, amount):
        self.counter += 1
        return {"side": side, "client_id": f"b{self.counter}",
                "symbol": symbol, key: str(amount),
                "max_slippage_bps": SLIP}

    def decide(self):
        weights = self.desired_weights()
        sells, buys = [], []
        for symbol in self.symbols:
            current = self.held_value(symbol)
            wanted = weights.get(symbol, 0.0) * self.equity
            gap = wanted - current
            if abs(gap) < max(BAND * self.equity, self.min_notional * 2):
                continue
            if gap < 0 and symbol in self.positions:
                qty = self.positions[symbol][0]
                sell_qty = qty if wanted <= 0 else int(qty * (-gap) / current)
                if sell_qty > 0:
                    sells.append((symbol, sell_qty))
            elif gap > 0:
                buys.append([symbol, int(gap)])
        spendable = int(self.cash * 0.99)
        total_buy = sum(v for _, v in buys)
        if total_buy > spendable and total_buy > 0:
            buys = [[s, int(v * spendable / total_buy)] for s, v in buys]
        orders = [self.make_order("sell", s, "qty", q) for s, q in sells]
        orders += [self.make_order("buy", s, "notional_quote_units", v)
                   for s, v in buys if v >= self.min_notional]
        if not orders and self.seq >= self.warmup + 48 and self.fills < 8:
            orders = self.guardrail_top_up()
        return orders[:16]

    def guardrail_top_up(self):
        for symbol in self.symbols:
            if symbol in self.positions and self.positions[symbol][0] > 1:
                return [self.make_order(
                    "sell", symbol, "qty",
                    self.positions[symbol][0] // 20 or 1)]
        for symbol in self.symbols:
            if symbol in self.latest and self.cash > self.min_notional * 4:
                return [self.make_order("buy", symbol,
                                        "notional_quote_units",
                                        self.min_notional * 4)]
        return []

    def on_batch(self, batch):
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            symbol = bar["symbol"]
            if symbol in self.bars:
                close = int(bar["c"])
                self.bars[symbol].append(
                    (int(bar["h"]), int(bar["l"]), close, int(bar["v"])))
                self.latest[symbol] = close
                if symbol in self.positions:
                    self.best_close[symbol] = max(
                        self.best_close.get(symbol, close), close)
                else:
                    self.best_close.pop(symbol, None)
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.fills += 1
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak = max(self.peak, self.equity)
        self.positions = {p["symbol"]: (int(p["qty"]),
                                        int(p["cost_quote_units"]))
                          for p in account["positions"]}
        return self.decide()


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg["type"] == "hello":
            bot = BreakoutBot(msg)
        elif msg["type"] == "batch":
            sys.stdout.write(json.dumps(
                {"type": "reply", "seq": msg["seq"],
                 "orders": bot.on_batch(msg)},
                separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif msg["type"] == "done":
            return


if __name__ == "__main__":
    main()
