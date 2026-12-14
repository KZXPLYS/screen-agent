"""读取本地配置。"""

from dotenv import load_dotenv

from .paths import PROJECT_DIR


def load_env() -> None:
    """把项目文件夹里 .env 文件的内容读进环境变量（例如 API 密钥）。

    密钥只写在 .env 里：这个文件不进版本库，也只对本项目生效。
    """
    load_dotenv(PROJECT_DIR / ".env")
