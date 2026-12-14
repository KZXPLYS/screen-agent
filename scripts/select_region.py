"""框选一块屏幕区域，按名字保存它的位置，并截一张图确认。

运行方式（先 conda activate screen-agent）：
    python scripts/select_region.py            区域名字用 default
    python scripts/select_region.py poker      给区域起名 poker
    python scripts/select_region.py --list     列出已保存的区域

结果：
    data/regions/<名字>.json       这块区域的位置，后面的脚本按名字读它
    data/shots/<名字>/<时间>.png   这块区域当前的截图，每次都是新文件
"""

import argparse

from screen_agent.capture import Region, grab, select_region
from screen_agent.paths import new_shot_path, region_path, saved_region_names


def describe(region: Region) -> str:
    return f"左上角 ({region.left}, {region.top})，大小 {region.width}x{region.height}"


def list_regions() -> None:
    names = saved_region_names()
    if not names:
        print("还没有保存过任何区域")
        return
    for name in names:
        print(f"{name:<12} {describe(Region.load(region_path(name)))}")


def main() -> None:
    parser = argparse.ArgumentParser(description="框选一块屏幕区域并按名字保存")
    parser.add_argument(
        "name", nargs="?", default="default", help="区域的名字，例如 poker、wechat"
    )
    parser.add_argument("--list", action="store_true", help="列出已保存的区域")
    args = parser.parse_args()

    if args.list:
        list_regions()
        return

    path = region_path(args.name)  # 名字不合法会在这里报错，早于弹出框选界面
    region = select_region()
    if region is None:
        print("已取消，没有保存任何东西")
        return

    if path.exists():
        print(f"替换了原来的 {args.name} 区域（原来是 {describe(Region.load(path))}）")
    region.save(path)

    shot_path = new_shot_path(args.name)
    shot_path.parent.mkdir(parents=True, exist_ok=True)
    grab(region).save(shot_path)

    print(f"区域 {args.name}  {describe(region)}")
    print(f"位置已保存到  {path}")
    print(f"截图已保存到  {shot_path}")


if __name__ == "__main__":
    main()
