"""Capture dependency preflight, separate from modules importing native libraries."""
import importlib


def check_capture_dependencies():
    for module in ('websocket', 'numpy', 'cv2'):
        try:
            importlib.import_module(module)
        except (ImportError, OSError) as exc:
            raise ValueError('采集依赖无法加载：'+module+'。请运行 scripts/install_collector_dependencies.ps1，安装完成后重启采集端。') from exc


if __name__ == '__main__':
    try:
        check_capture_dependencies()
    except ValueError as exc:
        print(str(exc))
        raise SystemExit(1)
    print('采集依赖检查通过')
