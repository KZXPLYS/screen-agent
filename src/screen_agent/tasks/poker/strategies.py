"""策略：给定局面（Spot），决定动作（Move）。

    Baseline        基线：翻牌前查起手牌表，翻牌后按胜率和底池赔率
    Exploit         基线 + 剥削：在基线上，根据对手的统计数据调整范围
    Maniac          对手类型：特别爱 3bet 的激进玩家
    CallingStation  对手类型：只跟注、从不加注的“跟注站”

基线不是求解器算出的 GTO，只是一套简化的、不容易被占便宜的打法，用来当参照。
以后接入求解器时，只要再写一个有同样 decide() 方法的类。
"""

from .equity import equity
from .handrank import hand_percentile
from .spot import Action, Move, Spot

# 没人加注时，各位置用前百分之几的牌开池加注：位置越靠后，范围越宽
_OPEN_RANGE = {
    "UTG": 0.14, "UTG+1": 0.15, "UTG+2": 0.16, "LJ": 0.17,
    "HJ": 0.20, "CO": 0.27, "BTN": 0.42, "SB": 0.36,
}


class Baseline:
    name = "基线"

    open_scale = 1.0  # 开池范围的放大倍数
    three_bet_range = 0.015  # 面对一次加注时，用前百分之几的牌再加注（3bet）
    call_open_range = 0.10  # 面对一次加注时，用前百分之几的牌跟注
    bb_defend_range = 0.25  # 在大盲位面对加注时的跟注范围（已经投了 1 个大盲，可以更宽）
    bet_equity = 0.55  # 翻牌后没人下注时，胜率超过多少就下注

    def decide(self, spot: Spot) -> Move:
        if spot.street == "翻牌前":
            return self._preflop(spot)
        return self._postflop(spot)

    # ---------- 翻牌前：查起手牌表 ----------

    def _preflop(self, spot: Spot) -> Move:
        top = hand_percentile(*spot.hero_cards)  # 这手牌排在前百分之几
        raises = spot.raises()

        if not raises:
            limpers = sum(action.kind == "call" for action in spot.history)
            if spot.to_call_bb == 0:  # 我在大盲位，没人加注
                if top <= 0.08:
                    return self._raise(spot, 3.5 + limpers, "大盲位拿到强牌，加注")
                return Move("check", reason="大盲位免费看翻牌")
            if top <= _OPEN_RANGE.get(spot.position, 0.15) * self.open_scale:
                return self._raise(spot, 2.5 + limpers, f"{spot.position} 位开池加注")
            return Move("fold", reason="牌不在开池范围内")

        last = raises[-1]
        if spot.to_call_bb >= 25:  # 要跟一个很大的注，只用最强的牌
            if top <= 0.012:
                return self._raise(spot, spot.max_raise_to_bb or 0, "面对大额加注，拿到顶级牌，全押")
            return Move("fold", reason="面对大额加注，牌不够强")

        if len(raises) == 1:
            if top <= self.three_bet_range:
                return self._raise(spot, last.to_bb * 3, "3bet")
            limit = self.bb_defend_range if spot.position == "BB" else self.call_open_range
            if top <= limit:
                return Move("call", reason="跟注对手的加注")
            return Move("fold", reason="牌不够跟注加注")

        if len(raises) == 2:
            four_bet, call, why = self._ranges_vs_three_bet(spot, last)
            if top <= four_bet:
                return self._raise(spot, last.to_bb * 2.3, f"4bet{why}")
            if top <= call:
                return Move("call", reason=f"跟注 3bet{why}")
            return Move("fold", reason="面对 3bet，牌不够强")

        if top <= 0.012:  # 面对 4bet 或更多，只用 QQ 以上继续
            return self._raise(spot, spot.max_raise_to_bb or 0, "面对 4bet，拿到顶级牌，全押")
        return Move("fold", reason="面对 4bet，牌不够强")

    def _ranges_vs_three_bet(self, spot: Spot, three_bet: Action) -> tuple[float, float, str]:
        """面对 3bet 时：(用前百分之几的牌 4bet, 用前百分之几的牌跟注, 说明)。"""
        return 0.012, 0.03, ""

    # ---------- 翻牌后：胜率和底池赔率 ----------

    def _postflop(self, spot: Spot) -> Move:
        rivals = max(spot.active_opponents(), 1)
        win = equity(spot.hero_cards, spot.board, rivals)

        if spot.to_call_bb == 0:
            # 对手越多，要求的胜率越高
            if win >= self.bet_equity + 0.05 * (rivals - 1):
                return self._raise(spot, spot.bet_bb + 0.66 * spot.pot_bb, f"胜率 {win:.0%}，下注")
            return Move("check", reason=f"胜率 {win:.0%}，过牌")

        # 底池赔率：跟注的钱占跟注后总底池的比例，胜率高于它才划算
        odds = spot.to_call_bb / (spot.pot_bb + spot.to_call_bb)
        if win >= 0.80:
            return self._raise(spot, (spot.bet_bb + spot.to_call_bb) * 3, f"胜率 {win:.0%}，加注")
        if win >= odds + 0.12:  # 胜率是按对手随机手牌算的，偏乐观，所以多留 12% 的余量
            return Move("call", reason=f"胜率 {win:.0%} 高于赔率 {odds:.0%}，跟注")
        return Move("fold", reason=f"胜率 {win:.0%} 不够赔率 {odds:.0%}，弃牌")

    # ---------- 公共部分 ----------

    def _raise(self, spot: Spot, to_bb: float, reason: str) -> Move:
        if spot.min_raise_to_bb is None:  # 不能加注（例如对手已经全押），那就跟注
            return Move("call", reason=reason + "（不能加注，改为跟注）")
        # 加注额超过一半筹码时干脆全押，避免投入大半筹码后又弃牌
        if to_bb >= 0.5 * (spot.stack_bb + spot.bet_bb):
            to_bb = spot.max_raise_to_bb
        to_bb = min(max(to_bb, spot.min_raise_to_bb), spot.max_raise_to_bb)
        return Move("raise", raise_to_bb=to_bb, reason=reason)


class Exploit(Baseline):
    """基线 + 剥削：对手的统计数据足够多时，针对他的习惯调整范围。

    目前实现了一条：对手 3bet 的频率明显高于常规时，说明他 3bet 的牌里弱牌很多，
    于是用更宽的范围 4bet 和跟注。
    """

    name = "基线+剥削"

    typical_three_bet = 0.08  # 常规的 3bet 频率
    min_chances = 15  # 对手至少有过这么多次 3bet 机会，统计才算数

    def _ranges_vs_three_bet(self, spot: Spot, three_bet: Action) -> tuple[float, float, str]:
        four_bet, call, _ = super()._ranges_vs_three_bet(spot, three_bet)
        rival = spot.opponent(three_bet.name)
        stats = rival.stats if rival else None
        if stats is None or stats.three_bet is None or stats.three_bet_chances < self.min_chances:
            return four_bet, call, ""

        # 对手的 3bet 频率是常规的几倍，范围就放宽几倍；4bet 最多 4 倍，跟注最多 2 倍
        factor = min(max(stats.three_bet / self.typical_three_bet, 1.0), 4.0)
        if factor == 1.0:
            return four_bet, call, ""
        why = f"（{three_bet.name} 的 3bet 频率 {stats.three_bet:.0%}，范围放宽）"
        return four_bet * factor, call * min(factor, 2.0), why


class Maniac(Baseline):
    """特别爱 3bet 的激进玩家：面对加注时，用前 30% 的牌再加注。"""

    name = "爱3bet"
    open_scale = 1.3
    three_bet_range = 0.30
    bet_equity = 0.45


class CallingStation:
    """跟注站：从不加注，但很少弃牌。"""

    name = "跟注站"

    def decide(self, spot: Spot) -> Move:
        if spot.to_call_bb == 0:
            return Move("check", reason="过牌")
        if spot.street == "翻牌前":
            stay = hand_percentile(*spot.hero_cards) <= 0.60 and spot.to_call_bb <= 10
        else:
            stay = equity(spot.hero_cards, spot.board, max(spot.active_opponents(), 1)) >= 0.25
        return Move("call", reason="跟注") if stay else Move("fold", reason="弃牌")
