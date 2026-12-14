"""调用 GTOpen 求解器。

GTOpen（https://github.com/MatthewPDingle/GTOpen）是一个开源的 GTO 求解器，装在 WSL 里。
这个模块负责：在 WSL 里启动它的本地服务、把局面交给它求解、取回每手牌在某个决策点的打法。

它一次只保存一个局面：新建一个局面会替换掉上一个。
安装位置和安装方法见项目的 README。
"""

import json
import subprocess
import time
import urllib.error
import urllib.request

WSL_DISTRO = "Ubuntu-24.04"

# 在 WSL 里启动服务：先打印自己的进程号（停止时要用），再换成服务进程本身
_START = (
    'export LD_LIBRARY_PATH="$HOME/.local/cuda-nvrtc/nvidia/cuda_nvrtc/lib:/usr/lib/wsl/lib"; '
    'cd "$HOME/GTOpen" && echo $$ && '
    "PORT={port} SOLVER_GPU=1 exec ./target/release/gto-server >/tmp/gto-server-{port}.log 2>&1"
)
# 服务自己的输出写在 WSL 的 /tmp/gto-server-端口号.log 里（每次启动覆盖），它意外退出时可以去那里看原因


class GTOpenError(Exception):
    """GTOpen 没有启动、拒绝了请求，或者求解失败。"""


def action_step(index: int) -> dict:
    """路线上的一步：在当前决策点选了第 index 个动作。"""
    return {"type": "action", "index": index}


def card_step(card: str) -> dict:
    """路线上的一步：发出了一张公共牌，例如 "Ah"。"""
    return {"type": "card", "card": card}


class GTOpen:
    """一个 GTOpen 本地服务。用 with 语句可以保证用完后关掉它。"""

    def __init__(self, port: int = 3745) -> None:
        self.port = port
        self._base = f"http://127.0.0.1:{port}"
        self._process: subprocess.Popen | None = None
        self._pid: str | None = None

    # ---------- 启动和停止 ----------

    def start(self, timeout: float = 60) -> None:
        if self._process is not None:
            return
        self._process = subprocess.Popen(
            ["wsl", "-d", WSL_DISTRO, "-e", "bash", "-c", _START.format(port=self.port)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        self._pid = self._process.stdout.readline().strip()
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._process.poll() is not None:
                break  # 进程已经退出，说明没启动起来
            try:
                self.call("/api/version")
                return
            except (GTOpenError, OSError):
                time.sleep(0.2)
        self.stop()
        raise GTOpenError("GTOpen 没有启动起来。请确认它已经在 WSL 里编译好，见 README。")

    def stop(self) -> None:
        if self._process is None:
            return
        if self._pid and self._pid.isdigit():  # 只结束我们自己启动的那个进程
            subprocess.run(["wsl", "-d", WSL_DISTRO, "-e", "kill", self._pid],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._process = self._pid = None

    def __enter__(self) -> "GTOpen":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    # ---------- 请求 ----------

    def call(self, path: str, body: dict | None = None, timeout: float = 600) -> dict:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self._base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise GTOpenError(f"{path} 被拒绝（{error.code}）：{error.read().decode(errors='replace')[:500]}") from error
        except urllib.error.URLError as error:
            raise GTOpenError(f"连不上 GTOpen：{error.reason}") from error
        except OSError as error:  # 连接中途断开，通常是服务自己退出了（例如显存不够）
            raise GTOpenError(f"和 GTOpen 的连接断了：{error}") from error

    def alive(self) -> bool:
        """服务进程是否还在运行。"""
        return self._process is not None and self._process.poll() is None

    def build(self, board: str, range_oop: str, range_ip: str, pot: float, stack: float,
              bet: str, raise_: str, max_raises: int = 3, allin_threshold: float = 67) -> dict:
        """建立一个两人局面。

        board 是公共牌，例如 "Ks7h2d"（3、4 或 5 张，决定从哪条街开始解）。
        范围是文字，例如 "AA,KQs:0.5,AhKh"，冒号后面是权重。
        pot 和 stack 用同一个单位（本项目用大盲）。
        bet 和 raise_ 是每条街允许的下注和加注尺度，例如 "33,75" 表示底池的 33% 和 75%，"3x" 表示加到对方下注的 3 倍。
        allin_threshold：下注额达到剩余筹码的百分之多少时改成全押。
        返回局面的规模：节点数、需要的内存和显存。
        """
        sizes = {"bet": bet, "raise": raise_, "donk": ""}
        return self.call("/api/spot", {
            "board": board, "range_oop": range_oop, "range_ip": range_ip,
            "starting_pot": pot, "effective_stack": stack,
            "allin_threshold": allin_threshold, "add_allin": False, "max_raises": max_raises,
            "oop": [sizes] * 3, "ip": [sizes] * 3,
        })

    def solve(self, target_pct: float = 0.5, max_iterations: int = 1000, timeout: float = 600) -> dict:
        """求解当前局面，直到误差低于 target_pct（占底池的百分比）或达到 max_iterations。

        返回 {"iterations", "exploit_pct", "seconds", "gpu"}。
        """
        started = time.time()
        self.call("/api/solve", {"max_iterations": max_iterations, "target_exploit_pct": target_pct})
        while time.time() - started < timeout:
            status = self.call("/api/status")
            if status.get("error"):
                raise GTOpenError(f"求解失败：{status['error']}")
            # 必须等到它真的解过并报告完成；提前去取会得到“各动作平均分配”的初始打法
            if status["iteration"] > 0 and status["state"] == "done":
                return {"iterations": status["iteration"], "exploit_pct": status["exploit_pct"],
                        "seconds": time.time() - started, "gpu": status.get("gpu")}
            time.sleep(0.02)
        self.call("/api/stop", {})
        raise GTOpenError(f"求解超过了 {timeout:.0f} 秒")

    def lock_profile(self, player: int, stats: dict, aggressor: int | None = None, name: str = "对手") -> dict:
        """把一方（0 或 1）的打法固定成“符合这份统计”的样子。必须先 solve 过一次。

        它是在已经解出的打法上调整的：原来下注最多的牌仍然下注最多，只是总的频率改成统计里的数字。
        stats 的单位是百分数：
            cbet          [翻牌, 转牌, 河牌] 有主动权（自己是上一个下注或加注的人）时下注的比例
            fold_to_bet   [翻牌, 转牌, 河牌] 面对下注或加注时弃牌的比例
            raise_bet     面对下注时加注的比例
            lead          没有主动权、有主动权的人还没过牌时，抢先下注的比例
            stab          没有主动权、有主动权的人已经过牌时，下注的比例
            donk          lead 和 stab 没给时用它
            bet_pct       通常下多大（底池的百分比），选最接近的一档
        aggressor 是这棵树开始时谁有主动权（0、1 或 None）。
        之后再 solve 一次，另一方的打法就是针对这个对手的。返回每一项的目标值和实际调到的值。
        """
        return self.call("/api/profile_locks", {"player": player, "stats": stats, "aggressor": aggressor, "name": name})

    def set_trust(self, trust: float | None) -> None:
        """对上面那份统计信多少：1 或 None 是完全相信（最大程度针对），0 是完全不信（均衡打法）。"""
        self.call("/api/trust", {"trust": trust})

    def node(self, path: list[dict]) -> dict:
        """沿着 path 走到一个决策点，取回这里的全部信息。

        返回的内容里：
            actions            这里可选的动作，每个有 label（文字）、kind（check、bet、call、fold、raise）、amount（金额）
            player             轮到谁：0 是没有位置的一方，1 是有位置的一方
            players[p].hands   玩家 p 的每手牌：combo、weight（范围里的权重）、
                               reach（走到这里的可能性，已经乘过 weight：翻牌开始时 reach 等于 weight）、
                               eq（胜率）、ev（期望收益）、strategy（各动作的频率）、evs（各动作的期望收益）
        """
        return self.call("/api/node", {"path": path})

    # ---------- 翻牌前（2 到 9 人） ----------
    # 翻牌前是另一套接口，和上面的翻牌后局面互不影响；同样一次只保存一张牌桌。

    def preflop_build(self, config: dict) -> dict:
        """建立一张翻牌前的牌桌。config 的写法见 preflop_table.tree_config()。返回树的规模。"""
        return self.call("/api/preflop/spot", config)

    def preflop_solve(self, iterations: int = 2000, target_gap: float = 0.01, timeout: float = 900) -> dict:
        """求解当前牌桌，直到各座位“还能多赢多少”的合计低于 target_gap（大盲）或达到 iterations。

        返回 {"iterations", "gap", "seconds", "reached"}；reached 表示是否达到了 target_gap。
        超过 timeout 秒就停下来，用已经解出的结果（reached 为 False）。
        """
        started = time.time()
        self.call("/api/preflop/solve", {"iterations": iterations, "check_every": 50, "target_gap": target_gap})
        while True:
            status = self.call("/api/preflop/status")
            if status.get("error"):
                raise GTOpenError(f"翻牌前求解失败：{status['error']}")
            if status["state"] != "running":
                break
            if time.time() - started > timeout:
                self.call("/api/preflop/stop", {})
                timeout = float("inf")  # 已经叫停，等它收尾
            time.sleep(0.05)
        if status["iteration"] == 0:
            raise GTOpenError("翻牌前求解没有开始")
        return {"iterations": status["iteration"], "gap": status["gap_total"],
                "seconds": time.time() - started, "reached": status.get("stop_reason") == "target_reached"}

    def preflop_profile(self, seat: int, stats: dict, name: str) -> dict:
        """按统计给一个座位生成对手模型。必须先 preflop_solve 过（它是在解出的打法上按统计调整的）。

        stats 的单位是百分数，必填 vpip、pfr、threebet、fold_to_3bet。
        返回 {"profile": 模型本身, "implied": 这个模型实际对应的统计}。
        """
        # adaptive_from 设为空：模型里的对手不会根据我的打法再调整，这样才能把我的座位单独拿出来解
        return self.call("/api/preflop/generate", {"seat": seat, "stats": stats, "name": name, "adaptive_from": None})

    def preflop_table(self, profiles: list[dict | None]) -> None:
        """给每个座位套上对手模型（None 表示这个座位由求解器自己解）。会清掉已经解出的结果。

        之后再 preflop_solve，没套模型的座位学到的就是针对这些对手的打法。
        """
        self.call("/api/preflop/table", {"seats": [{"frozen": False, "profile": profile} for profile in profiles]})

    def preflop_node(self, path: list[int]) -> dict:
        """沿着 path（每一步是在那个决策点选了第几个动作）走到一个位置，取回这里的信息。

        返回的内容里：
            kind        "action" 是决策点；"fold_win"（其他人都弃牌）和 "pot_share"（进入翻牌或全押）是终点
            actor       轮到第几个座位
            invested    每个座位已经投入多少
            actions     可选的动作，每个有 label、kind（fold、check、call、raise、jam）、to（加到多少）、
                        freq（这个座位走到这里的全部牌里，做这个动作的比例）
            strategy    每个动作、每种起手牌的频率，排成一行：第 动作序号 × 169 + 牌类序号 个
                        （牌类序号见 preflop_table.CLASS_NAMES）；这条路线几乎不会出现时没有这一项
        """
        reply = self.call("/api/preflop/node", {"path": path})
        return reply.get("result", reply)
