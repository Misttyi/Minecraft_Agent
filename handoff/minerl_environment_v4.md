# MineRL 环境文件与交付状态

4 号的[训练交接第 7 节](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md#7-环境安装与验证)记录了安装成功的 wheel。游戏端使用 WSL Ubuntu、Linux x86_64、Python 3.8.20、JDK 8 与 Xvfb。主 DAPG 和无持续 BC 对照均已在该环境完成训练。现有 WSL 能启动真实 Minecraft 时，继续使用现有安装。

文件的 SHA-256 已重新核对。公开 GitHub 交接分支提供安装说明和校验信息，环境文件本体沿用组内文件传递。

| 环境文件名 | 大小 | SHA-256 |
| --- | ---: | --- |
| `minerl-0.4.4+local.1-cp38-cp38-linux_x86_64.whl` | 272,469,691 B | `b03916a7d309586f2c02ee18500f4afe72eef37e83cf21a5cab15a92ea1b4a40` |
| `minerl-0.4.4-build-materials.zip` | 98,820,517 B | `125b410dd18b7f6d9b20c1e02fe6d6e7a6a027854301804c3a082a7a0e6c0e22` |

换机时，向 3 号取 wheel、外层 `SHA256SUMS` 和构建材料包。材料包含运行依赖、官方 MineRL 0.4.4 源码、修改后的 `build.gradle`、本地 Maven 归档和复建脚本。已有同版本且通过启动检查的环境可以直接继续使用。

## 换机安装与检查

在 WSL Linux 中准备 CPython 3.8、JDK 8 与 Xvfb。把 wheel、构建材料包和外层 `SHA256SUMS` 放在同一个目录后，在该目录执行：

```bash
uname -m
python -V
java -version
sha256sum -c SHA256SUMS
unzip minerl-0.4.4-build-materials.zip
(cd materials && sha256sum -c SHA256SUMS)
python -m pip install 'setuptools==65.5.0' 'wheel==0.38.4'
python -m pip install --no-build-isolation -r materials/requirements-runtime.txt
python -m pip install --no-deps ./minerl-0.4.4+local.1-cp38-cp38-linux_x86_64.whl
python -m pip check
xvfb-run -a python materials/check-minerl.py
```

通过标志为 `MINERL_RESET_AND_STEP_OK`，画面尺寸为 64×64×3。4 号原 WSL 固定目录的安装也可使用[原校验安装脚本](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/presentation/install_course_wheel.sh)。

环境安装包是运行依赖。提交包按[课程目录规范](../大作业2-Minecraft.md)准备。1 号现在可以验证提交结构和入口，最终模型等正式统一评测后确认。

[返回交付索引](agent3_delivery_v4.md)
