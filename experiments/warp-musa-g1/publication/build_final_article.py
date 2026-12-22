"""精简稿只有一个来源。导出 Markdown 和配图，不改写仓库文章。"""

import re
import shutil
from paths import export_root, repository

ARTICLE = "wechat-warp-g1.md"
IMAGE = "assets/warp-musa-g1/g1-r20.png"
SETUP = "assets/onboarding/03-ready-to-create.jpg"
IMAGES = (SETUP, IMAGE)
OUTPUT = export_root / "final-release-assets"


def build():
    source = (repository / "docs" / ARTICLE).read_text(encoding="utf-8")
    if not source.startswith("# ") or re.findall(r"^## (\d)\. ", source, re.M) != list("1234"):
        raise ValueError("请核对标题和四节教程")
    if re.findall(r"!\[[^\]]*\]\(([^)]+)\)", source) != list(IMAGES):
        raise ValueError("请核对 S4000 选卡截图和 R20 同屏图")
    if re.search(r"<iframe|\.s4kapi\.|/root/|/Users/", source, re.I):
        raise ValueError("文章中有历史播放器或实例私有路径")
    for name in IMAGES:
        output = OUTPUT / name
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repository / "docs" / name, output)
    (OUTPUT / "gpufree-g1-warp-wechat-tutorial.md").write_text(source, encoding="utf-8")
    return source


if __name__ == "__main__":
    print(f"已导出 {len(build().strip())} 个字符到 {OUTPUT}")
