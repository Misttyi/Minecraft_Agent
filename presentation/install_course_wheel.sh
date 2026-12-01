#!/usr/bin/env bash
# 在Ubuntu中运行 bash presentation/install_course_wheel.sh /绝对路径/minerl-0.4.4-cp38-cp38-linux_x86_64.whl
set -euo pipefail
wheel_path="${1:?请提供课程预构建wheel的绝对路径}"
test -f "$wheel_path"
actual_sha="$(sha256sum "$wheel_path" | cut -d ' ' -f1)"
case "$(basename "$wheel_path")" in
  minerl-0.4.4-cp38-cp38-linux_x86_64.whl)
    expected_sha='23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d';;
  minerl-0.4.4+local.1-cp38-cp38-linux_x86_64.whl)
    expected_sha='b03916a7d309586f2c02ee18500f4afe72eef37e83cf21a5cab15a92ea1b4a40';;
  *) echo '未知wheel名称；请先核对来源' >&2; exit 1;;
esac
if [ "$actual_sha" != "$expected_sha" ]; then
  echo 'SHA256与对应交付版本公布值不同，请核实来源/版本；未安装。' >&2
  exit 1
fi
/opt/minecraft-agent4/env38/bin/python -c 'import sys,platform; assert sys.version_info[:2] == (3,8); assert platform.machine() == "x86_64"'
/opt/minecraft-agent4/env38/bin/python -m pip install --no-deps "$wheel_path"
/opt/minecraft-agent4/env38/bin/python -c 'import minerl; print("MINERL_IMPORT_OK", minerl.__file__)'
