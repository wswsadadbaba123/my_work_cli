"""Allow running xb as a package: python -m xb."""

# 包入口点：支持通过 `python -m xb` 方式运行本项目
from xb.main import main

# 直接调用主函数启动 CLI
main()
