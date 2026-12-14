"""对手统计：从打过的牌里累计每个玩家的打法倾向。

这相当于扑克软件里的 HUD：打得越多，对每个人的习惯了解得越准。

翻牌前：VPIP、PFR、3bet、ATS。
翻牌后：持续下注（CB）、面对持续下注时弃牌、跟注、加注的比例（FCB、CCB、RCB）、
        摊牌率（WT）、摊牌胜率（WSD），以及翻牌、转牌、河牌各自的攻击频率和面对下注的弃牌率。
"""

from collections import defaultdict

from .spot import Action, PlayerStats, Rate, StreetStats

_STEAL_POSITIONS = {"CO", "BTN", "SB"}
_POSTFLOP = ("翻牌", "转牌", "河牌")


class _Counter:
    """一项频率统计的计数：有过多少次机会，其中做了多少次。"""

    def __init__(self) -> None:
        self.chances = 0
        self.made = 0

    def add(self, made: bool) -> None:
        self.chances += 1
        self.made += made

    def rate(self) -> Rate:
        return Rate(self.made / self.chances if self.chances else None, self.chances)


class _Counts:
    def __init__(self) -> None:
        self.hands = 0
        self.vpip = 0
        self.pfr = 0
        self.size_sum = 0.0  # 每次下注占底池的百分比，加在一起
        self.size_count = 0
        self.counters: dict[str, _Counter] = defaultdict(_Counter)

    def add(self, name: str, made: bool) -> None:
        self.counters[name].add(made)

    def rate(self, name: str) -> Rate:
        return self.counters[name].rate()


class StatsTracker:
    def __init__(self) -> None:
        self._counts: dict[str, _Counts] = defaultdict(_Counts)

    def record(self, names: list[str], history: list[Action], showdown: dict[str, bool] | None = None) -> None:
        """记一手牌。

        names 是这手牌发到牌的所有玩家，history 是这手牌的全部行动，
        showdown 是打到摊牌的玩家以及他们是否赢了（没有摊牌时为空）。
        """
        for name in names:
            self._counts[name].hands += 1
        aggressor = self._record_preflop(history)
        self._record_postflop(history, aggressor)
        self._record_showdown(names, history, showdown or {})

    # ---------- 翻牌前 ----------

    def _record_preflop(self, history: list[Action]) -> str | None:
        """记翻牌前的统计，返回翻牌前最后加注的人（没人加注时为 None）。"""
        raises = 0  # 到目前为止翻牌前有过几次加注
        entered = False  # 前面有没有人跟注或加注
        vpip, pfr, acted = set(), set(), set()
        aggressor = None
        for action in history:
            if action.street != "翻牌前":
                break
            counts = self._counts[action.name]
            first_action = action.name not in acted
            acted.add(action.name)

            # 3bet 的机会：第一次行动时，前面正好有一次加注
            if first_action and raises == 1:
                counts.add("three_bet", action.kind == "raise")
            # 偷盲的机会：在后位，前面所有人都弃牌
            if first_action and not entered and action.position in _STEAL_POSITIONS:
                counts.add("ats", action.kind == "raise")

            if action.kind in ("call", "raise"):
                vpip.add(action.name)
                entered = True
            if action.kind == "raise":
                pfr.add(action.name)
                raises += 1
                aggressor = action.name

        for name in vpip:
            self._counts[name].vpip += 1
        for name in pfr:
            self._counts[name].pfr += 1
        return aggressor

    # ---------- 翻牌后 ----------

    def _record_postflop(self, history: list[Action], aggressor: str | None) -> None:
        initiative = aggressor  # 主动权：最近一次下注或加注的人，一开始是翻牌前最后加注的人
        previous_checked_through = False  # 上一条街是不是没人下注
        pot = _preflop_pot(history)  # 这条街开始时的底池
        gone: set[str] = set()  # 翻牌后已经弃牌的人
        for street in _POSTFLOP:
            highest = 0.0  # 这条街目前最高的下注额
            put_in: dict[str, float] = defaultdict(float)  # 每个人这条街已经投入的
            bets = 0  # 这条街已经有过几次下注或加注
            continuation_bet = False  # 这条街的第一个下注是不是持续下注
            checked: set[str] = set()  # 这条街已经过牌的人
            acted = False
            for action in history:
                if action.street != street:
                    continue
                acted = True
                counts = self._counts[action.name]
                facing = highest > put_in[action.name]  # 是不是正面对着别人的下注
                aggressive = action.kind == "raise"

                counts.add(f"aggression_{street}", aggressive)
                if facing:
                    counts.add(f"fold_to_bet_{street}", action.kind == "fold")
                    counts.add("raise_vs_bet", aggressive)
                elif bets == 0:
                    counts.add(f"open_bet_{street}", aggressive)
                    if action.name == initiative:
                        counts.add(f"bet_initiative_{street}", aggressive)
                    elif (initiative is not None and initiative not in gone and initiative not in checked
                          and not previous_checked_through):
                        counts.add("lead", aggressive)
                    else:
                        counts.add("stab", aggressive)
                    if aggressive and pot > 0:
                        counts.size_sum += action.to_bb / pot * 100
                        counts.size_count += 1

                if street == "翻牌":
                    # 持续下注：翻牌前最后加注的人，在翻牌圈还没人下注时轮到他
                    if bets == 0 and action.name == aggressor:
                        counts.add("cbet", aggressive)
                        continuation_bet = aggressive
                    # 面对持续下注：翻牌圈目前唯一的下注就是那个持续下注
                    elif bets == 1 and continuation_bet and facing:
                        counts.add("fold_to_cbet", action.kind == "fold")
                        counts.add("call_cbet", action.kind == "call")
                        counts.add("raise_cbet", aggressive)

                if aggressive:
                    bets += 1
                    highest = action.to_bb
                    initiative = action.name
                if action.kind in ("call", "raise"):
                    put_in[action.name] = action.to_bb
                elif action.kind == "check":
                    checked.add(action.name)
                elif action.kind == "fold":
                    gone.add(action.name)
            if acted:
                previous_checked_through = bets == 0
                pot += sum(put_in.values())

    # ---------- 摊牌 ----------

    def _record_showdown(self, names: list[str], history: list[Action], showdown: dict[str, bool]) -> None:
        folded_preflop = {a.name for a in history if a.street == "翻牌前" and a.kind == "fold"}
        saw_flop = [name for name in names if name not in folded_preflop]
        if len(saw_flop) < 2:
            return  # 翻牌前就结束了
        for name in saw_flop:
            self._counts[name].add("wtsd", name in showdown)
        for name, won in showdown.items():
            self._counts[name].add("wsd", won)

    # ---------- 读取 ----------

    def get(self, name: str) -> PlayerStats:
        c = self._counts[name]
        three_bet, ats = c.rate("three_bet"), c.rate("ats")

        total = _Counter()  # 翻牌后三条街合计的攻击频率
        for street in _POSTFLOP:
            counter = c.counters[f"aggression_{street}"]
            total.chances += counter.chances
            total.made += counter.made

        def street_stats(street: str) -> StreetStats:
            return StreetStats(c.rate(f"aggression_{street}"), c.rate(f"fold_to_bet_{street}"),
                               c.rate(f"open_bet_{street}"), c.rate(f"bet_initiative_{street}"))

        return PlayerStats(
            hands=c.hands,
            vpip=c.vpip / c.hands if c.hands else None,
            pfr=c.pfr / c.hands if c.hands else None,
            three_bet=three_bet.value,
            three_bet_chances=three_bet.chances,
            ats=ats.value,
            ats_chances=ats.chances,
            cbet=c.rate("cbet"),
            fold_to_cbet=c.rate("fold_to_cbet"),
            call_cbet=c.rate("call_cbet"),
            raise_cbet=c.rate("raise_cbet"),
            wtsd=c.rate("wtsd"),
            wsd=c.rate("wsd"),
            aggression=total.rate(),
            flop=street_stats("翻牌"),
            turn=street_stats("转牌"),
            river=street_stats("河牌"),
            lead=c.rate("lead"),
            stab=c.rate("stab"),
            raise_vs_bet=c.rate("raise_vs_bet"),
            bet_size_pct=c.size_sum / c.size_count if c.size_count else None,
            bet_size_count=c.size_count,
        )

    # ---------- 保存和载入 ----------

    def to_dict(self) -> dict:
        """全部计数，可以存成 JSON；用 merge 再读回来。"""
        return {
            name: {"hands": c.hands, "vpip": c.vpip, "pfr": c.pfr, "size_sum": c.size_sum, "size_count": c.size_count,
                   "counters": {key: [counter.chances, counter.made] for key, counter in c.counters.items()}}
            for name, c in self._counts.items()
        }

    def merge(self, data: dict, skip: tuple[str, ...] = ()) -> None:
        """把 to_dict 存下的计数加进来。用来汇总多场的统计，或者开局就载入一份已有的 HUD。"""
        for name, saved in data.items():
            if name in skip:
                continue
            c = self._counts[name]
            c.hands += saved["hands"]
            c.vpip += saved["vpip"]
            c.pfr += saved["pfr"]
            c.size_sum += saved.get("size_sum", 0.0)
            c.size_count += saved.get("size_count", 0)
            for key, (chances, made) in saved["counters"].items():
                c.counters[key].chances += chances
                c.counters[key].made += made


def _preflop_pot(history: list[Action]) -> float:
    """翻牌前结束时的底池：每个人最后一次跟注或加注到的数量，加上没再投入的盲注。"""
    put_in: dict[str, float] = {}
    blinds: dict[str, float] = {}
    for action in history:
        if action.street != "翻牌前":
            break
        if action.position == "SB":
            blinds[action.name] = 0.5
        elif action.position == "BB":
            blinds[action.name] = 1.0
        if action.kind in ("call", "raise"):
            put_in[action.name] = action.to_bb
    return sum(put_in.values()) + sum(blind for name, blind in blinds.items() if name not in put_in)
