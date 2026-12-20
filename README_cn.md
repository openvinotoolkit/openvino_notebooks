[English](README.md) | 简体中文 | [日本語](README_ja.md)

<h1 align="center">📚 OpenVINO™ Notebooks</h1>

[![Apache License Version 2.0](https://img.shields.io/badge/license-Apache_2.0-green.svg)](https://github.com/openvinotoolkit/openvino_notebooks/blob/latest/LICENSE)
[![CI](https://github.com/openvinotoolkit/openvino_notebooks/actions/workflows/treon_precommit.yml/badge.svg?event=push)](https://github.com/openvinotoolkit/openvino_notebooks/actions/workflows/treon_precommit.yml?query=event%3Apush)
[![CI](https://github.com/openvinotoolkit/openvino_notebooks/actions/workflows/docker.yml/badge.svg?event=push)](https://github.com/openvinotoolkit/openvino_notebooks/actions/workflows/docker.yml?query=event%3Apush)

在这里，我们提供了一些可以运行的Jupyter* notebooks，用于学习和尝试使用OpenVINO™开发套件。这些notebooks旨在向各位开发者提供OpenVINO基础知识的介绍，并教会大家如何利用我们的API来优化深度学习推理。

🚀 您可以通过查看以下交互式的页面，对OpenVINO™ Notebooks的内容进行快速导览：
[OpenVINO™ Notebooks at GitHub Pages](https://openvinotoolkit.github.io/openvino_notebooks/)

[![notebooks-selector-preview](https://github.com/openvinotoolkit/openvino_notebooks/assets/41733560/a69efb78-1637-404c-b5ef-63974db2bf1b)](https://openvinotoolkit.github.io/openvino_notebooks/)

所有notebooks的列表可以在[索引文件](./notebooks/README.md)中找到。

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()


## 目录

- [目录](#目录)
- [📝 安装指南](#-安装指南)
- [🚀 开始](#-开始)
- [⚙️ 系统要求](#️-系统要求)
- [💻 运行Notebooks](#-运行notebooks)
	- [启动单个Notebook](#启动单个notebook)
	- [启动所有Notebooks](#启动所有notebooks)
- [🧹 清理](#-清理)
- [⚠️ 故障排除](#️-故障排除)
- [📊 遥测](#-遥测)
- [📚 其他资源](#-其他资源)
- [🧑‍💻 贡献者](#-contributors)
- [❓ 常见问题解答](#-常见问题解答)

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-installation-guide'/>

## 📝 安装指南

OpenVINO™ Notebooks需要预装Python和Git， 针对不同操作系统的安装参考以下英语指南:

| [Windows](https://github.com/openvinotoolkit/openvino_notebooks/wiki/Windows) | [Ubuntu](https://github.com/openvinotoolkit/openvino_notebooks/wiki/Ubuntu) | [macOS](https://github.com/openvinotoolkit/openvino_notebooks/wiki/macOS) | [Red Hat](https://github.com/openvinotoolkit/openvino_notebooks/wiki/Red-Hat-and-CentOS) | [CentOS](https://github.com/openvinotoolkit/openvino_notebooks/wiki/Red-Hat-and-CentOS) | [Azure ML](https://github.com/openvinotoolkit/openvino_notebooks/wiki/AzureML) | [Docker](https://github.com/openvinotoolkit/openvino_notebooks/wiki/Docker) | [Amazon SageMaker](https://github.com/openvinotoolkit/openvino_notebooks/wiki/SageMaker)|
| -------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |--------------------------------------------------------------------------- |
	
[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-getting-started'/>

## 🚀 开始

使用这个 [页面](https://openvinotoolkit.github.io/openvino_notebooks/)来探索notebooks, 选择一个跟你需求相关的开始试试，或者全部都试一遍吧。祝你好运！

**注意: 这个仓库的main分支已经升级了对于OpenVINO 2026.5 release的支持.** 请在你的 `openvino_env`虚拟环境中，运行 `pip install --upgrade -r requirements.txt` 升级到最新版本. 如果这是您第一次安装OpenVINO™ Notebooks，请参考以下的 [安装指南](#-installation-guide)。 如果您想使用上一个OpenVINO版本, 请切换至[2026.4 分支](https://github.com/openvinotoolkit/openvino_notebooks/tree/2026.4). 如果您想使用上一个长期维护 (LTS) 的OpenVINO版本，请切换到 [2023.3 分支](https://github.com/openvinotoolkit/openvino_notebooks/tree/2023.3)。

如果您有任何问题，可以开启一个 GitHub [讨论](https://github.com/openvinotoolkit/openvino_notebooks/discussions)。



如果你遇到了问题，请查看[故障排除](#-troubleshooting), [常见问题解答](#-faq) 或者创建一个GitHub [讨论](https://github.com/openvinotoolkit/openvino_notebooks/discussions)。

带有![binder 标签](https://mybinder.org/badge_logo.svg) 和 ![colab 标签](https://colab.research.google.com/assets/colab-badge.svg) 按钮的Notebooks可以在无需安装的情况下运行。[Binder](https://mybinder.org/) 和[Google Colab](https://colab.research.google.com/)是基于有限资源的免费在线服务。 如果想要获得最佳性能体验，请遵循[安装指南](#-installation-guide)在本地运行Notebooks。


[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-system-requirements'/>

## ⚙️ 系统要求

这些notebooks可以运行在任何地方，包括你的笔记本电脑，云VM，或者一个Docker容器。下表列出了所支持的操作系统和Python版本。

| 支持的操作系统                                              | [Python Version (64-bit)](https://www.python.org/) |
| :--------------------------------------------------------- |:---------------------------------------------------|
| Ubuntu 20.04 LTS, 64-bit                                   | 3.11 - 3.14                                         |
| Ubuntu 22.04 LTS, 64-bit                                   | 3.11 - 3.14                                         |
| Red Hat Enterprise Linux 8, 64-bit                         | 3.11 - 3.14                                         |
| CentOS 7, 64-bit                                           | 3.11 - 3.14                                         |
| macOS 10.15.x versions or higher                           | 3.11 - 3.14                                         |
| Windows 10, 64-bit Pro, Enterprise or Education editions   | 3.11 - 3.14                                         |
| Windows Server 2016 or higher                              | 3.11 - 3.14                                         |


[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)](#)
<div id='-run-the-notebooks'/>

## 💻 运行Notebooks

### 启动单个Notebook

如果你希望启动单个的notebook（如：Monodepth notebook），请在仓库根目录下运行以下命令：

```bash
jupyter lab notebooks/vision-monodepth/vision-monodepth.ipynb
```

### 启动所有Notebooks

在Jupyter Lab中打开索引文件 `README.md`，可以更方便地在各个notebook目录和文件之间切换。请在仓库根目录下运行以下命令：

```bash
jupyter lab notebooks/README.md
```

或者，在浏览器中，从Jupyter Lab侧边栏的文件浏览器中选择一个notebook文件，每个notebook文件都位于`notebooks` 目录中的子目录中。

<img src="https://user-images.githubusercontent.com/15709723/120527271-006fd200-c38f-11eb-9935-2d36d50bab9f.gif">

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-cleaning-up'/>

## 🧹 清理

<div id='-shut-down-jupyter-kernel'>
	
1. 停止Jupyter Kernel

	按 `Ctrl-c`结束 Jupyter session，会弹出一个提示框 `Shutdown this Jupyter server (y/[n])?`，您可以输入 `y` 然后按 `Enter`。
</div>	
	
<div id='-deactivate-virtual-environment'>
	
2. 停用虚拟环境

	停用虚拟环境：只需在激活了`openvino_env`的终端窗口中运行 `deactivate`即可。

	重新激活环境：在Linux上运行 `source openvino_env/bin/activate` 或者在Windows上运行 `openvino_env\Scripts\activate` 即可，然后输入  `jupyter lab` 或 `jupyter notebook` 即可重新运行notebooks。
</div>	
	
<div id='-delete-virtual-environment' markdown="1">
	
3. 删除虚拟环境 _(可选)_

	直接删除  `openvino_env` 目录即可删除虚拟环境：
</div>	
	
<div id='-on-linux-and-macos' markdown="1">

  - 在Linux和macOS上：

	```bash
	rm -rf openvino_env
	```
</div>

<div id='-on-windows' markdown="1">

  - 在Windows上：

	```bash
	rmdir /s openvino_env
	```
</div>

<div id='-remove-openvino-env-kernel' markdown="1">

  - 从Jupyter中删除 `openvino_env` Kernel

	```bash
	jupyter kernelspec remove openvino_env
	```
</div>


[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-troubleshooting'/>

## ⚠️ 故障排除

如果以下方法无法解决您的问题，欢迎创建一个[讨论主题](https://github.com/openvinotoolkit/openvino_notebooks/discussions)
或[issue](https://github.com/openvinotoolkit/openvino_notebooks/issues)!

- 运行 `python check_install.py` 可以帮助检查一些常见的安装问题，该脚本位于openvino_notebooks 目录中。
  记得运行该脚本之前先激活 `openvino_env` 虚拟环境。
- 如果出现 `ImportError` ，请检查是否安装了 Jupyter Kernel。如需手动设置kernel，从 Jupyter Lab 或 Jupyter Notebook 的 *Kernel->Change Kernel* 菜单中选择`openvino_env`内核。
- 如果OpenVINO是全局安装的，不要在执行了`setupvars.bat`或`setupvars.sh`的终端中运行安装命令。
- 对于Windows系统，我们建议使用 *Command Prompt (`cmd.exe`)*，而不是 *PowerShell*。
- 如果出现 `ImportError: cannot import name 'collect_telemetry' from 'notebook_utils'`，请确保notebook目录中的 `notebook_utils.py` 文件是最新版本。可以尝试删除旧的 `notebook_utils.py` 文件，然后重新运行notebook，新的utils文件会被自动下载。

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-telemetry'/>

## 📊 遥测

当您运行包含 `collect_telemetry()` 函数的notebook单元格时，我们会收集遥测数据，以帮助改进您的使用体验。
这些数据仅表明该单元格已被运行，**不**包含任何个人身份信息（PII）。

默认情况下，我们只收集匿名的遥测数据，且仅限于notebook的运行情况。
遥测**不**涉及任何英特尔软件、硬件、网站或产品。

如果您想关闭遥测，可以随时在notebook中注释掉负责收集数据的那一行代码：
```python
# collect_telemetry(...)
```
您也可以将环境变量 `SCARF_NO_ANALYTICS` 或 `DO_NOT_TRACK` 设置为 `1` 来关闭遥测：
```bash
export SCARF_NO_ANALYTICS=1
# 或者
export DO_NOT_TRACK=1
```

我们使用 Scarf 收集遥测数据。请参考 [Scarf 文档](https://docs.scarf.sh/) 了解数据是如何被收集和处理的。

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-additional-resource'/>

## 📚 其他资源
* [OpenVINO Blog](https://blog.openvino.ai/) - 包含OpenVINO最佳实践、有趣的使用案例和教程的技术文章合集。
* [Awesome OpenVINO](https://github.com/openvinotoolkit/awesome-openvino) - 精选的基于OpenVINO的AI项目列表。
* [OpenVINO GenAI Samples](https://github.com/openvinotoolkit/openvino.genai?tab=readme-ov-file#openvino-genai-samples) - OpenVINO GenAI API 示例合集。
* [Edge AI Reference Kit](https://github.com/openvinotoolkit/openvino_build_deploy) - 预构建的组件和代码示例，帮助加速零售、医疗、制造等各行业中生产级AI应用的开发和部署。
* [Open Model Zoo demos](https://github.com/openvinotoolkit/open_model_zoo/blob/master/demos/README.md) - 提供模板的控制台应用程序，帮助实现特定的深度学习推理场景。这些应用展示了如何对模型推理的数据进行预处理和后处理，以及如何组织处理流程。
* [oneAPI-samples](https://github.com/oneapi-src/oneAPI-samples) 仓库展示了oneAPI及其工具包（如oneDNN）在多架构环境中带来的性能和生产力。OpenVINO™ 工具套件借助oneAPI（一种面向多架构编程的开放编程模型）来充分利用独立显卡。

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)](#-contributors)
<div id='-contributors'/>

## 🧑‍💻 贡献者

<a href="https://github.com/openvinotoolkit/openvino_notebooks/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=openvinotoolkit/openvino_notebooks" />
</a>

使用 [`contrib.rocks`](https://contrib.rocks) 制作。

[![-----------------------------------------------------](https://user-images.githubusercontent.com/10940214/155750931-fc094349-b6ec-4e1f-9f9a-113e67941119.jpg)]()
<div id='-faq'/>

## ❓ 常见问题解答

* [OpenVINO支持哪些设备？](https://docs.openvino.ai/2024/openvino-workflow/running-inference/inference-devices-and-modes.html)
* [OpenVINO支持的第一代CPU是什么？](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/system-requirements.html)
* [在使用OpenVINO部署现实世界解决方案方面有没有成功的案例？](https://www.intel.com/content/www/us/en/internet-of-things/ai-in-production/success-stories.html)


---

\*其他名称和品牌可能被视为他人的财产。

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=README_cn.md" />

Human Rights Information: “Intel is committed to respecting human rights and avoiding causing or contributing to adverse impacts on human rights. See Intel’s Global Human Rights Principles at https://www.intel.com/content/dam/www/central-libraries/us/en/documents/policy-human-rights.pdf. Intel’s products and software are intended only to be used in applications that do not cause or contribute to adverse impacts on human rights.
