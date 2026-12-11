# Godot 4.8 正式版：让 HTML5 导出运行 Forward+ / WebGPU

调研日期：2026-12-11。本文是引擎移植方案，不是已实现的功能说明。目标是让同一个 Godot 项目在浏览器中尽量保留桌面 Forward+ 的画面、材质和效果，而不是把 Compatibility 渲染器换个名字。

**2026-12-11 复核。** 另一轮独立核对：逐条对照了本地工作树、参考仓库固定提交（浅克隆到临时目录后本地检索）、上游与分支的 Git 树、WebGPU/WGSL 规范源文件和 Dawn 的限额分级表。原文 75 个本地链接和 21 个指向参考仓库的链接全部能解析到所述代码，只有一个行号指偏；对分支行为的描述属实。本轮改了六处不准确或已过时的表述（集群构建的附件路径、High 档的绑定预算、作者测试记录的数字、“要逐项重新对齐 RD 接口”的工作量判断、分支异步读回的现状、那个行号），并新增：逐文件改动清单（§2）、实际绑定账本（§3）、分支可复用性的量化分类和它对引擎核心的改动（§6）、两条移植路线及冲突实测（§7）、复核方法与未验证项（§8）。**仍然没有构建引擎，也没有在浏览器里运行任何导出。**

**结论：可行，但需要自定义编辑器和导出模板。** 最短路线是借用 Shane-Gadsby 分支已经实现的 WebGPU 驱动、着色器转换和测试工具，移植到官方 `4.8-stable`，在高限额设备上先跑真正的 `RenderForwardClustered`。最大的覆盖率问题不是浏览器有没有 compute，而是 **Godot 现有 Forward+ 要求每着色阶段至少 48 个采样纹理，WebGPU 核心默认只保证 16 个**。想让更多设备保留集群光照，需要第二套更紧凑的绑定布局；打开一个编译开关、删除 48 检查或回退到 Mobile 都不能替代这项工作。复核补充两点：Chrome 能给出的上限恰好也是 48，每阶段 sampler 则恒为 16，所以即使在高配机上原布局也没有余量（§3）；另一方面，把分支的全部改动与正式版做一次真实的三方合并，只有 7 个文件、8 处内容冲突（§6、§7），“借用分支”比预想的便宜，难点在把它和无关功能拆开。

## 1. 版本、证据与今天就能做的验证

| 对象 | 核对结果 | 对决策的意义 |
|---|---|---|
| [官方 4.8 正式版](https://github.com/godotengine/godot/tree/6b1d9928daae3867beddb1110a99468b4b09cf34) | `4.8-stable` = `6b1d9928da`。[4.8 官方导出文档](https://docs.godotengine.org/en/4.8/tutorials/export/exporting_for_web.html)明确 Web 只支持 WebGL 2 / Compatibility。 | 正式版没有可打开的 WebGPU 导出选项。桌面项目选择了 Forward+，不代表 Web 导出也用它。 |
| 当前工作树 | `1c4f1d9768`，[version.py](../../version.py) 标为 `4.8.1-rc`。按 Git blob 比较官方标签与本地 HEAD：`platform/web`、`servers/rendering`、`editor/export`、`modules/glslang`、`main/main.cpp`、`SConstruct`、`drivers/SCsub` 合计 **432 个文件，内容相同，无增删**。 | 下文对这些入口的判断同样适用正式版。全仓比较，两者只有 9 个文件不同（`version.py` 以及安装包、.NET 工程里的版本号），没有引擎源码差异。 |
| [Shane-Gadsby/godotwebgpu，固定提交](https://github.com/Shane-Gadsby/godotwebgpu/tree/21016864dd4872788e88bfe6e4a0088323902151) | `21016864dd`，其 [version.py](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/version.py) 是 **4.8 beta**，发行说明写“Synced to 4.8 beta 1”。它与上游的合并基是 `4d0d43b77d`（2026-11-14），相对 `4.8-stable` **领先 1574 个提交、落后 340 个**。有实际 C++ 驱动、转换器、项目导出、测试场景及配套发行包。GitHub 上它是 `dwalter/godotwebgpu`（4.6.2 上的 Mobile 渲染器版本）的 fork，MIT 许可。 | 是可运行的原型和移植来源，不是官方 4.8 的补丁包。下文区分“作者曾测过”“源码能确定”“本项目还要验收”。本次未构建引擎、未在真机上复跑。 |

**先做低成本试验，再决定是否投入正式移植：**

1. 备份项目，单独建测试副本，不让 beta 编辑器重导入正式项目。取[与上述提交一致的发行包](https://github.com/Shane-Gadsby/godotwebgpu/releases/tag/main-21016864dd4872788e88bfe6e4a0088323902151)：Windows 编辑器 `godot-webgpu-editor-4.8.beta-windows.zip` 和模板 `godot-webgpu-export-templates-4.8.beta.tpz`。在**该编辑器**安装配套模板，不覆盖正式版模板，不拿 beta 模板配官方编辑器。
2. 用桌面 Forward+ 打开测试副本。确认项目设置的 Web 覆盖值如下；这是**分支或完成移植后的配置**，不是原版的解决办法：

   ```ini
   [rendering]
   renderer/rendering_method.web="forward_plus"
   rendering_device/driver.web="webgpu"
   ```

3. 建立 Web 预设，先选无线程、无扩展、开启该分支的 Shader Baker，导出 `index.html`。第一张场景放一个 PBR 物体、多个彩色局部灯、一张阴影和一个只有 Forward+ 才有明显变化的效果，例如体积雾。另存同一相机、分辨率、曝光下的桌面 Vulkan 参考帧。
4. 用 HTTPS，或在本机用 `python -m http.server 8060 --bind 127.0.0.1 --directory "C:\web-build\demo"` 服务导出目录，访问 `http://127.0.0.1:8060/`；不要双击 HTML。先用正常配置的桌面浏览器和真实 GPU。记录申请到的 device limits、实际渲染器、雾开/关图、浏览器控制台错误和首帧耗时。[分支顶层说明](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/README.md)指出其发行 Web 模板不含 WebGL；缺 WebGPU 时不要预期它自动切回 WebGL。
5. 进游戏后先确认三件事，再看画面：
   - 控制台没有 `Platform supports less than 48 textures per stage … fallback to the Mobile renderer`。出现就说明实际跑的是 Mobile，后面的 Forward+ 对比全部无效。
   - 控制台没有 `reads the N-element texture array … as if it had one element`。出现说明 lightmap 或 VoxelGI 的纹理数组被折回了元素 0（§6）。
   - 在控制台输入 `godotWebGPUShaderStats`：`baked` 应大于 0，`translated` 应接近 0。计入 `translated` 的应该只有运行时由脚本生成的 shader——分支自己的测试夹具用 GDScript 建材质，烘焙正常时也有一百多个；烘焙失效时，引擎和项目的几百个 shader 全都会落到这里。`baked` 为 0 通常是编辑器可执行文件旁边没有 `wgsl_convert_cli.exe`，或者编辑器与模板不是同一提交构建的。

**读分支的测试结论时注意环境。** 作者的自动化对照只跑在一台 Linux 机器上：Chrome 要带 `--enable-unsafe-webgpu --enable-features=Vulkan` 启动（Dawn 的 Vulkan 后端），Firefox 要改 `about:config`。Windows 只在 2026 年 9 月手工检查过，早于它 10 月 25 日更换 shader 转换器。你在 Windows 上跑到的通常是 Dawn 的 D3D12 后端（`chrome://gpu` 的 Dawn Info 一节能看到实际后端），属于没有被系统对照过的组合，结果好坏都要自己留证据。

快速筛选测试机时，可在安全上下文的浏览器控制台运行以下代码。它**只读 adapter 上限，不申请 device、不占用游戏 canvas**。它能排除不满足原布局的机器，不能证明设备已经启用了这些限额或游戏可以正常渲染。

```js
const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
if (!a) throw new Error("无可用 WebGPU adapter；检查安全上下文、浏览器及硬件加速");
const keys = ["maxSampledTexturesPerShaderStage", "maxSamplersPerShaderStage",
  "maxStorageBuffersPerShaderStage", "maxStorageTexturesPerShaderStage",
  "maxUniformBuffersPerShaderStage", "maxDynamicStorageBuffersPerPipelineLayout",
  "maxBindGroups", "maxInterStageShaderVariables", "maxColorAttachmentBytesPerSample",
  "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupStorageSize",
  "maxTextureDimension2D", "maxUniformBufferBindingSize", "maxImmediateSize"];
console.table(Object.fromEntries(keys.map(k => [k, a.limits[k]])));
console.log(a.info, [...a.features].sort(), [...navigator.gpu.wgslLanguageFeatures].sort());
```

读数时注意三点。第一，Chrome 按档位上报限额：能跑 Forward+ 的机器上 `maxSampledTexturesPerShaderStage` 就是 48，不会更高；`maxSamplersPerShaderStage` 在所有机器上都是 16（§3）。第二，`a.info` 用来确认选中的到底是哪块 GPU；`powerPreference` 只是提示，双显卡笔记本上不保证生效。第三，这些是 adapter 的上限；分支的启动脚本会把其中 22 项按上限申请，而自定义 HTML 壳如果自己建设备、只拿默认值，引擎会不报错地退到 Mobile。

游戏内可以用脚本读出 **device** 的真实限额，推出实例化的是哪个场景渲染器。`RenderingServer.get_current_rendering_method()` 只返回请求值，回退到 Mobile 之后它仍然说 `forward_plus`，不能用来验收：

```gdscript
func _ready() -> void:
	var rd := RenderingServer.get_rendering_device()
	if rd == null:
		print("没有 RenderingDevice：当前是 Compatibility / WebGL")
		return
	var tex := rd.limit_get(RenderingDevice.LIMIT_MAX_TEXTURES_PER_SHADER_STAGE)
	var requested := RenderingServer.get_current_rendering_method()
	# 与 RendererCompositorRD 的选择条件一致：请求 mobile，或纹理数不足 48，就是 Mobile。
	var actual := "forward_mobile" if (requested == "mobile" or tex < 48) else "forward_clustered"
	print("请求=", requested, " driver=", RenderingServer.get_current_rendering_driver_name(),
			" textures_per_stage=", tex, " 实际场景渲染器=", actual)
```

## 2. 从导出按钮到第一个 Forward+ 帧：具体改哪里

正确的分层是：**桌面编辑器导出 Web 资产 → HTML/JS 选择档位并异步拿设备 → WASM 中的 Web DisplayServer 创建 RD → WebGPU 驱动执行 RD 图 → 现有集群渲染器绘制**。浏览器不提供 Vulkan 设备；不建议把精力放在把 Vulkan 驱动编进 WASM、用 WebGL 2 模拟 compute，或重写一个独立的 JavaScript 场景渲染器上。

| 层 | 4.8 源码入口与当前行为 | 建议改法 |
|---|---|---|
| 编译选择 | [SConstruct](../../SConstruct#L714) 对 `platform == web` **强制关闭** RD；[Web detect.py](./detect.py#L79) 默认 `rendering_device=False`，GL 分支链接 WebGL 2；[drivers/SCsub](../../drivers/SCsub#L45) 只注册现有驱动；[glslang 模块判定](../../modules/glslang/config.py#L1) 只认 Vulkan/D3D12/Metal。 | 增加显式 `webgpu=yes`。仅该 Web 变体启用 `RD_ENABLED`、`FORWARD_RD_ENABLED` 和拟新增的 `WEBGPU_ENABLED`；要支持 Mobile 回退则也编入 `MOBILE_RD_ENABLED`。Web 上显式关 Vulkan/D3D12/Metal，不要因默认 `vulkan=yes` 误链接。注册拟新增的 `drivers/webgpu/SCsub`，让 glslang 对 WebGPU 生效。[RD 构建入口](../../servers/rendering/SCsub#L29)继续复用。 |
| Emscripten / 打包 | [Web SCsub](./SCsub) 负责 JS glue、externs、main/side Wasm 和模板 ZIP；[emscripten_helpers.py](./emscripten_helpers.py#L52) 打包 HTML、WASM、worklet 和 service worker。 | 采用[官方推荐的 Emdawnwebgpu](https://emscripten.org/docs/porting/multimedia_and_graphics/WebGPU-support.html)，`--use-port=emdawnwebgpu` 同时用于需要头文件的编译和最终 JS 链接。固定 emsdk/port/header 版本；不使用旧的 `-sUSE_WEBGPU=1`。优先单线程普通模板，再测 pthread、Closure、GDExtension 的 main/side 链接。保留原 WebGL 模板作为独立产物。 |
| 启动配置 | [main.cpp：driver 覆盖](../../main/main.cpp#L2389)、[renderer/driver 组合校验](../../main/main.cpp#L2611)、[Web method 默认值](../../main/main.cpp#L2662)。现在 `.web` 的 method 枚举只有 `gl_compatibility`，没注册 RD 的 `.web` driver。 | 桌面编辑器也应能配置目标平台的 `driver.web=webgpu`；让 `forward_plus/webgpu`、可选的 `mobile/webgpu` 通过运行时校验。仍让现有项目/官方 WebGL 预设默认走 Compatibility；不要把桌面的默认驱动换成 WebGPU。 |
| 导出器 | [export_plugin.cpp：生成 HTML 配置](./export/export_plugin.cpp#L135)、[预设特性和选项](./export/export_plugin.cpp#L348)、[项目校验](./export/export_plugin.cpp#L465)、[模板命名](./export/export_plugin.h#L59)。现有模板名区分线程/扩展，不区分图形后端；项目校验主要是纹理导入。 | 增加显式的图形后端/降级策略及 WebGPU 烘焙选项。把目标 method、driver、能力档、资产清单写进 HTML 配置和启动参数；按后端、线程、扩展、debug/release 选模板。用构建 manifest 校验模板能力及 shader 容器版本；不能让“存在一个 ZIP”冒充“支持 Forward+”。原自定义 HTML shell 和自定义模板不匹配时给出可读诊断。 |
| 页面启动 | [features.js](./js/engine/features.js#L78) 无条件要求 WebGL 2；[默认 HTML](../../misc/dist/html/full-size.html#L163) 先做该检查；[engine.js](./js/engine/engine.js#L180) 最终调用 `callMain`。 | 按所选后端检查；WebGPU-only 不因缺 WebGL 2 被提前拦住。先 `requestAdapter`，按第 3 节协商，**等 `requestDevice` 完成后**，通过所固定 emdawn 版本支持的 JS handle 导入机制把同一 device 交给 C++，再进入 `callMain`。同步更新 [config.js](./js/engine/config.js)、externs 和自定义壳协议。失败显示具体原因，不启动黑屏页面。 |
| 窗口与呈现 | [DisplayServerWeb](./display_server_web.cpp#L1010) 只枚举 `opengl3`，[构造函数](./display_server_web.cpp#L1123) 创建 WebGL context 并选 `RasterizerGLES3`，失败则选 Dummy；[帧提交](./display_server_web.cpp#L1517) 使用 WebGL。 | 增加 WebGPU 分支：`RenderingContextDriverWebGPU` → 注册主窗口 surface → `RenderingDevice::initialize(context, MAIN_WINDOW_ID)` → `screen_create()` → `RendererCompositorRD::make_current()`。参照 [Windows 的 RD 初始化](../windows/display_server_windows.cpp#L8301)和[选用 RD compositor](../windows/display_server_windows.cpp#L8565)。WebGL 的 swap 和析构只在 GL 分支执行。WebGPU 初始化失败返回真实错误。 |
| GPU 接口 | [RenderingContextDriver](../../servers/rendering/rendering_context_driver.h#L99) 管设备/surface；[RenderingDeviceDriver](../../servers/rendering/rendering_device_driver.h) 管资源、命令、队列、swap chain、能力；[RenderingDeviceGraph](../../servers/rendering/rendering_device_graph.cpp#L1484) 组织依赖。 | 新增 context driver、device driver、WebGPU shader container 和格式映射。context 管 canvas 尺寸与设备；device driver 管命令、每帧取得 surface texture 与提交。用已有 RD/图，不让游戏脚本或各个效果直接调用 JS。逐项实现 4.8 接口，不能实现的能力明确不支持。 |
| Shader Baker | [ShaderRD](../../servers/rendering/renderer_rd/shader_rd.cpp#L289) 组装材质/变体和 driver define；[现有烘焙器](../../editor/export/shader_baker/shader_baker_export_plugin.cpp#L56) 以目标 driver 选 container，但依赖编辑器 RD；[Vulkan baker](../../editor/shader/shader_baker/shader_baker_export_plugin_platform_vulkan.cpp#L35)和[注册点](../../editor/editor_node.cpp#L9725)是先例。 | 给**桌面编辑器**编入 WebGPU 目标容器/baker 和主机转换工具，不必让 Windows 编辑器自身用 WebGPU 画画。给 **Web 模板**编入容器读取、WGSL shader module 创建和需要的运行时补编。导出预设必须发布 `shader_baker` 特性，不能只加一个 UI 勾选框。 |

### 逐文件改动清单

下表把上面每一层落到文件。行号是本地 4.8 树的；“分支位置”是固定提交里做同一件事的地方，可以直接对照取 hunk。这些文件在合并基之后上游几乎都没动过（§6），分支的补丁大多能在正式版上原样套用；“取用时注意”一列写的是不该一起带走的部分。

| # | 文件（本地 4.8） | 改什么 | 分支位置 | 取用时注意 |
|---|---|---|---|---|
| 1 | [SConstruct](../../SConstruct#L714) | 新增布尔选项 `webgpu`；Web 平台由“无条件关 RD”改为 `rendering_device = webgpu`，随后照常定义 `RD_ENABLED`、`FORWARD_RD_ENABLED`、`MOBILE_RD_ENABLED`。 | [SConstruct](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/SConstruct) | 同一文件里的 `GEN_DIR`（每个构建变体独立的生成目录）是另一项改造，连带改了 `core/SCsub`、`modules/SCsub`、`platform/SCsub`，可以不取。 |
| 2 | [platform/web/detect.py](./detect.py#L79) | `get_flags()` 加 `"vulkan": False` 和 `"supported": ["webgpu"]`；`configure()` 在 `webgpu` 时定义 `WEBGPU_ENABLED`，编译和链接都加 `--use-port=emdawnwebgpu`，链接再加 `-fwasm-exceptions`（SPIRV-Cross 用异常报告不可转换的 shader）。 | [detect.py#L348](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/detect.py#L348) | 不取 `wasm64`、emsdk 补丁指纹和 `module_raycast_enabled: True`（Embree 进不进模板单独决定）。`-sOFFSCREENCANVAS_SUPPORT=1` 只有做渲染线程时才需要。 |
| 3 | [drivers/SCsub](../../drivers/SCsub#L45)，新增 `drivers/webgpu/SCsub` | 注册驱动。Web 目标编完整驱动、SPIRV-Tools 和 SPIRV-Cross；桌面编辑器目标只编容器与烘焙子集。 | [drivers/webgpu/SCsub](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/SCsub) | 分支构建 Web 模板时还会生成一张引擎 shader 的预编译表：在**主机**上运行 `glslangValidator` 和 `bin/wgsl_convert_cli`，缺任何一个都直接失败。这一级是用 Python 把变体拼装逻辑重写了一遍，属于可选优化，最小移植可以先不带。 |
| 4 | [modules/glslang/config.py](../../modules/glslang/config.py#L1) | `can_build` 增加 `env["webgpu"]`。 | — | 运行时编译用户 shader 需要 glslang 进 Web 模板，计入包体。 |
| 5 | [platform/windows/detect.py](../windows/detect.py)（Linux、macOS 同理） | `supported` 加 `webgpu`；编辑器构建且 `webgpu=yes` 时定义 `WEBGPU_SHADER_BAKER_ENABLED`。 | [windows/detect.py](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/windows/detect.py) | 桌面端不编 WebGPU 驱动本体，只编烘焙用的容器。 |
| 6 | [main/main.cpp](../../main/main.cpp#L2389) | 注册 `rendering/rendering_device/driver.web`（枚举 `webgpu`）；[组合校验](../../main/main.cpp#L2611)在 `WEBGPU_ENABLED` 下接受 `webgpu`；放宽 [`rendering_method.web`](../../main/main.cpp#L2662) 的枚举。 | [main.cpp#L2410](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/main/main.cpp#L2410)、[#L2637](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/main/main.cpp#L2637)、[#L2683](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/main/main.cpp#L2683) | 组合校验只在命令行给了 `--rendering-driver` 时才执行，从项目设置读出的值不经过它，所以 `.web` 的默认值和枚举必须自己正确。分支把 `rendering_method.web` 的默认值改成“跟随项目渲染器”，本方案保持 `gl_compatibility`。该文件其余改动（`--gdscript-*`、渲染线程）不属于最小集。 |
| 7 | [servers/display/display_server.cpp](../../servers/display/display_server.cpp#L2112) | `is_rendering_device_supported()` 和 `can_create_rendering_device()` 增加 WebGPU context 分支。 | [display_server.cpp](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/display/display_server.cpp) | — |
| 8 | [display_server_web.cpp](./display_server_web.cpp#L1123)、`display_server_web.h` | 新成员 `rendering_context`、`rendering_device`；新函数 `_create_webgpu_rendering_device()`，顺序是 context `initialize` → `window_create`（传 canvas 选择器）→ `window_set_size`、`window_set_vsync_mode` → `RenderingDevice::initialize` → `screen_create`；构造函数按驱动名分支；[驱动枚举](./display_server_web.cpp#L1010)加 `webgpu`；析构先 `screen_free` 再释放。 | [display_server_web.cpp#L1266](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/display_server_web.cpp#L1266) | 尺寸变化必须同时调 `rendering_context->window_set_size()`；分支为此把逻辑抽成 `_canvas_size_changed()`，并修了 `window_set_size()` 不触发 resize 的问题，两处一起取。`render_thread_*`、屏幕常亮、方向锁定不属于最小集。 |
| 9 | 新增 `js/libs/library_godot_webgpu.js`，在 [platform/web/SCsub](./SCsub) 登记 | `godot_webgpu_import_device()`：用 emdawnwebgpu 的 `WebGPU.importJsDevice()` 把 `Module.preinitializedWebGPUDevice` 包成 `WGPUDevice`。 | [library_godot_webgpu.js#L49](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/js/libs/library_godot_webgpu.js#L49) | 必须写成带 `__deps: ['$WebGPU']` 的 library 函数。写在 `EM_ASM` 里，Closure 压缩过的 release 模板和 dlink 模板都会找不到符号。 |
| 10 | [engine.js](./js/engine/engine.js#L180)、[config.js](./js/engine/config.js)、[features.js](./js/engine/features.js#L78)、`engine.externs.js` | `Engine.requestWebGPUDevice()`；`startGame` 在 `renderingDriver === 'webgpu'` 时先等设备，再预载和 `callMain`；配置增加 `renderingDriver`、`preinitializedWebGPUDevice`、`onWebGPUDeviceLost`；`getMissingFeatures` 增加 `webgl` 开关。 | [engine.js#L620](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/js/engine/engine.js#L620) | 分支把 22 项限额一律按 adapter 上限申请，按 §3 改成按 profile 申请并校验。WebGPU 只在安全上下文可用，这项检查不能再只跟线程开关绑定。 |
| 11 | [full-size.html](../../misc/dist/html/full-size.html#L163) | 调用 `getMissingFeatures` 时传 `webgl: renderingDriver !== 'webgpu'`；缺 `navigator.gpu` 时给出明确提示；设备丢失时显示可重载的遮罩。 | [full-size.html#L682](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/misc/dist/html/full-size.html#L682) | 分支里还有一个 [`webgpu-full-size.html`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/misc/dist/html/webgpu-full-size.html#L275)，它自己建设备且只要 16 张纹理，结果是 Mobile 渲染器；导出器并不使用它，别拿来当壳。 |
| 12 | [export_plugin.cpp](./export/export_plugin.cpp#L135)、[export_plugin.h](./export/export_plugin.h#L59) | `_fix_html` 写入 `renderingDriver`；新增 `shader_baker/enabled` 选项并在 [`get_preset_features`](./export/export_plugin.cpp#L348) 发布 `shader_baker`；项目校验里检查后端与模板是否匹配。 | [export_plugin.cpp#L260](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/export/export_plugin.cpp#L260)、[#L581](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/export/export_plugin.cpp#L581) | 分支的模板名仍不含后端，WebGL 项目配上 `opengl3=no` 的模板不会被拦下。shader 分包、纹理分包、启动按钮、加载条等几十个选项是独立功能。 |
| 13 | [project_settings.cpp](../../core/config/project_settings.cpp#L703) | 仅在采用独立 shader 包时需要：主包之后挂载同名的 `.shaders.pck`。 | [project_settings.cpp](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/core/config/project_settings.cpp) | 先把烘焙结果留在主包里，可以省掉这一项。 |
| 14 | [rendering_device_driver.h](../../servers/rendering/rendering_device_driver.h)、`rendering_device_driver.cpp`、`rendering_device_commons.h` | 15 个新 `API_TRAIT_*`、14 个带默认实现的虚函数、2 个新 `Features`。 | [rendering_device_driver.h#L1040](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/rendering_device_driver.h#L1040) | 驱动能编过的前提，清单见 §6。上游在合并基之后没有动过这些文件。 |
| 15 | [rendering_device.cpp](../../servers/rendering/rendering_device.cpp)、`rendering_device.h`、`rendering_device_graph.{h,cpp}`、`rendering_shader_container.{h,cpp}` | 异步下载等到真实的 map 完成；同步读回的“未就绪”语义；带初始数据的缓冲与分层纹理直写；`first_instance` 贯通渲染图；异步 pipeline 的就绪查询；烘焙期间的能力覆盖。 | [rendering_device.h#L1956](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/rendering_device.h#L1956) | 同上。`draw_list_draw` 的签名多了一个参数，分支为脚本接口加了兼容绑定。 |
| 16 | `drivers/{vulkan,d3d12,metal}/rendering_device_driver_*.cpp` | 两个新 `Features` 在三个现有驱动里返回 true。 | — | 每个文件 4 行。 |
| 17 | [cluster_builder_rd.cpp](../../servers/rendering/renderer_rd/cluster_builder_rd.cpp#L316)、`cluster_builder_rd.h` | `setup()` 在没有“纯副作用片元”能力时创建一张真实的颜色附件；调试用的 uniform set 改为按需创建。 | [cluster_builder_rd.cpp#L346](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/cluster_builder_rd.cpp#L346) | 见 §5 集群一行。 |
| 18 | [renderer_compositor_rd.cpp](../../servers/rendering/renderer_rd/renderer_compositor_rd.cpp#L374)、`renderer_compositor_rd.h` | 屏幕 blit 保持目标 alpha 为 1，否则 Chrome 会把 canvas 当半透明合成；`can_create_resources_async()` 受驱动限制。 | [renderer_compositor_rd.cpp#L202](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/renderer_compositor_rd.cpp#L202) | 48 判断原样保留，直到 Compact 档做完。 |
| 19 | `renderer_rd/forward_clustered/*`、`shaders/forward_clustered/*`、`shaders/scene_forward_lights_inc.glsl` | SDFGI 体素化 pass 的占位颜色输出；`modf` 的改写；用线性 sampler 读深度图的地方改成 shader 内手工插值；sampler 的 LOD bias 改由 UBO 传入。 | [scene_forward_clustered.glsl#L1024](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L1024) | 同一批文件里混有 micro shadow、灯光附加参数等私有功能，按 hunk 取。 |
| 20 | `renderer_rd/environment/{gi,fog}.cpp`、`shaders/environment/sdfgi_*.glsl`、`volumetric_fog_process.glsl` | SDFGI 在不能重解释格式的后端改存已解码的值；纹理数组改为逐元素绑定；雾的 shader group 标注烘焙条件。 | [gi.cpp](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/environment/gi.cpp) | — |
| 21 | `renderer_rd/effects/{fsr,fsr2,ss_effects,copy_effects}.cpp`、`thirdparty/amd-fsr2` | 没有 image atomics 时改用 storage buffer（补丁 0006）；不依赖视图 swizzle 的反应遮罩（补丁 0007）。 | [amd-fsr2/patches](https://github.com/Shane-Gadsby/godotwebgpu/tree/21016864dd4872788e88bfe6e4a0088323902151/thirdparty/amd-fsr2/patches) | `ss_effects` 里混有 GTAO；`tone_mapper`、`bokeh_dof` 的改动大部分是相机功能。 |
| 22 | [shader_rd.cpp](../../servers/rendering/renderer_rd/shader_rd.cpp)、`shader_rd.h`、[pipeline_hash_map_rd.h](../../servers/rendering/renderer_rd/pipeline_hash_map_rd.h) | shader group 的烘焙条件；加载后释放字节码；异步 pipeline 就绪前不进表、不绑定。 | [shader_rd.h#L299](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/shader_rd.h#L299) | `shader_rd.cpp` 是与上游有文本冲突的两个渲染文件之一：上游在缓存加载失败处加了重新编译的回退（解法见 §7）。分支在编译和缓存加载两条路径上都加了同步分支：emdawnwebgpu 的对象句柄表按线程存放，在工作线程上创建 shader 会直接 abort，带线程的模板缺了这一处就起不来。 |
| 23 | [texture_storage.cpp](../../servers/rendering/renderer_rd/storage_rd/texture_storage.cpp)、`mesh_storage.cpp` | L8/LA8、RGB8、16 位打包格式在 CPU 端展开；MultiMesh 保留 CPU 副本以免同步读回；骨骼缓冲直写。 | [texture_storage.cpp](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/storage_rd/texture_storage.cpp) | 有 `texture-component-swizzle` 的设备上 L8/LA8 可以不展开，分支没有利用。 |
| 24 | [shader_baker_export_plugin.cpp](../../editor/export/shader_baker/shader_baker_export_plugin.cpp#L61)、新增 `shader_baker_export_plugin_platform_webgpu.{h,cpp}`、[editor_node.cpp](../../editor/editor_node.cpp#L9725)、`editor/shader/shader_baker/SCsub` | 注册 WebGPU 烘焙平台；烘焙期间用目标设备的能力回答 `has_feature()`，且只在烘焙器自己的回调里生效。 | [shader_baker_export_plugin_platform_webgpu.cpp#L72](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/editor/shader/shader_baker/shader_baker_export_plugin_platform_webgpu.cpp#L72) | 分支的目标能力是“全部为 false”，所以一份烘焙产物对所有浏览器通用。编辑器当前渲染器必须与导出目标一致，[PC 导出器已有同类警告](../../editor/export/editor_export_platform_pc.cpp#L75)。 |
| 25 | 新增 `thirdparty/spirv-cross-wgsl`、`thirdparty/spirv-tools`，补充 `thirdparty/spirv-headers`，登记 [thirdparty/README.md](../../thirdparty/README.md) 和 `COPYRIGHT.txt` | 新增依赖并登记许可（Apache-2.0、MIT）。 | [thirdparty/README.md#L1155](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/thirdparty/README.md?plain=1#L1155) | 共享头 `spirv.hpp11` 被升级到更新的版本，其他用到它的模块要一起回归。 |

### RD 驱动中不能直接一对一映射的部分

- **Canvas 不是永久 backbuffer。** 用首选 canvas 格式、明确 `alphaMode`；每帧获取当前 texture/view，仅在该帧编码，submit 后让浏览器呈现。将 resize、DPR、全屏、隐藏标签页、零尺寸、设备丢失分开处理；不要缓存上一帧的 surface texture。device 丢失时停止提交，使所有 device 所属缓存失效；第一版可提示重载，不能继续假报成功。线程版在实际拥有 canvas 的执行环境创建/使用设备，不把 `GPUDevice` 当可跨 worker 转移的普通对象。
- **队列、屏障和 render pass。** 一条 `GPUQueue` 可以承载渲染/计算/拷贝；保留 RD 图的先后依赖与资源生存期，而非逐个翻译 Vulkan layout barrier。WebGPU 对同一 usage scope 的采样、attachment 和 storage 访问有验证约束。遇到 input attachment/subpass，把前一 pass 结果 store 到可采样纹理，结束 pass，再 `textureLoad`/采样；同一子资源反馈需要副本或 ping-pong。不要把材质读屏幕、透明折射、深度预通道或 Mobile 回退做成读正在写的 attachment。
- **上传、读回、fence。** `writeBuffer`/staging buffer 做上传；纹理和 buffer 间编码拷贝时，按要求将 `bytesPerRow` 填充到 256 字节并在 CPU 端去 padding，不要把该要求套到所有 `writeTexture`。用 `COPY_SRC → MAP_READ|COPY_DST` 的 staging buffer、`mapAsync`、完成回调实现[异步读回](../../servers/rendering/rendering_device.cpp#L1403)。[帧复用](../../servers/rendering/rendering_device.cpp#L8484)和同步读回原本会等 fence；浏览器主线程不能忙等 Promise。用提交序号和真实完成回调回收 ring/RID/临时资源，在途太多则让出这一帧。对要求同步返回最新 GPU 结果的调用，逐个迁为异步、提供有明确限制的模式或显式报错；不能拿上一帧数据谎称同步完成。本地 RD、截图、纹理流送和用户 compute 都要单测。RD 里真正依赖 fence 语义的位置有限，可以逐个处理：[每帧开头的 `_stall_for_frame`](../../servers/rendering/rendering_device.cpp#L8479)、[staging 环写满时的 flush/stall](../../servers/rendering/rendering_device.cpp#L1075)、[`buffer_get_data`](../../servers/rendering/rendering_device.cpp#L1356) 和 [`texture_get_data`](../../servers/rendering/rendering_device.cpp#L2736) 的同步读回、[交换链 resize](../../servers/rendering/rendering_device.cpp#L5511)、[传输 worker 的等待](../../servers/rendering/rendering_device.cpp#L7435)，以及 `finalize`。`writeBuffer` 在调用时就拷走数据，提交之后销毁资源也不影响已提交的命令，所以其中真正离不开“GPU 确已完成”的只有读回和时间戳查询。
- **资源、格式和管线。** 从 WebGPU 格式能力表建立 `format × usage × sampleCount × sampleType × viewFormat` 表；attachment 可写不等于能 storage 写、线性过滤或 blend。区分 `texture_depth_2d`/comparison sampler、浮点/非过滤浮点和整型。仅在兼容的 viewFormats 间共享；RGB/L/LA、紧凑 storage 格式、packed HDR 需要显式扩通道或另做转换 pass，连同上传、WGSL 声明和读回一起改。PSO 缓存键包含 color/depth 格式、MSAA、顶点布局、blend/stencil、特化值和 layout；后台编译可用异步 pipeline API，但不能绘制错误布局来掩盖编译未完成。具体到规范：`r8unorm`、`rg8unorm`、`r16uint`、`r16float` 等在核心格式表里不能做 storage，`texture-formats-tier1` 才给只读和只写，`texture-formats-tier2` 再给其中一部分读写；`rgb9e5ufloat` 和 4 位通道的打包格式在任何档位都做不了 storage。靠视图 swizzle 表达的 L8/LA8 可以在有 `texture-component-swizzle` 的设备上直接用视图，否则在 CPU 端展开。深度纹理只能配比较采样器或非过滤采样器（§4）。
- **间接绘制。** `drawIndirect`、`drawIndexedIndirect`、`dispatchWorkgroupsIndirect` 是有用的基础能力；不要推论桌面任意 multi-draw/count、非零间接 `firstInstance` 都可用。按 device feature 和 stride 选择：非零的间接 `firstInstance` 对应标准特性 `indirect-first-instance`；multi-draw 不在标准特性表里，分支请求的 `multi-draw-indirect` 只是 Chrome 的名字，拿不到时它逐条发命令。基础路径按已知绘制数逐条发命令，GPU 生成的数量可用有上界的命令表、无效项写零实例，不每帧同步读回 count。验证 MultiMesh、粒子、骨骼、阴影实例索引都没有偏移一项。

## 3. 两条 Forward+ 路径：先保画质，再扩设备

[Godot 的选择条件](../../servers/rendering/renderer_rd/renderer_compositor_rd.cpp#L374)是：请求 Mobile **或** `textures_per_stage < 48` 就尝试实例化 `RenderForwardMobile`；没编 Mobile 则可能没有可用 scene renderer。[分支也保留该条件](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/renderer_compositor_rd.cpp)。`navigator.gpu` 存在不等于 Forward+ 可用，`requestDevice()` 不传 `requiredLimits` 也不等于拿到 adapter 的最大限额。

**为什么 16 和 48 的差距是真的：** [原布局](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered_inc.glsl)在 set 1 binding 7 声明 `MAX_LIGHTMAP_TEXTURES * 2`，binding 8 声明 8 个 `texture3D`。[C++ 上限](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h#L72)和[实际填充](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp#L3587)表明，这是 **8 张 lightmap + 8 张 shadowmask + 8 个 VoxelGI 体纹理**。在需要全部元素的变体里，若逐个展开为 binding，仅这两组就要 **24 个** sampled texture，尚未算材质、阴影、天空等。set 0 还分别绑定多种灯的 storage buffer，set 1 还有一组不同过滤/重复方式的 sampler。空场景绑定同一张白图并不会让 layout 免费。

**实际账本（4.8-stable，Forward+ 色彩 pass，片元阶段，非多视图）。** “声明”一列直接数[场景 shader 的绑定声明](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered_inc.glsl#L184)；“单个变体引用”是剔除未被引用的绑定之后的上界——lightmap 路径与 VoxelGI、SDFGI、GI buffer 路径由 [`#ifdef USE_LIGHTMAP … #else`](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L1809) 互斥，不会同时出现。Chrome 一列取自 [Dawn 的限额分级表](https://github.com/google/dawn/blob/main/src/dawn/native/Limits.cpp)：Chrome 不上报硬件的真实上限，只上报所在档位的值。

| 每阶段资源 | 声明 | 单个变体引用（上界） | 规范默认 | Chrome 上限 |
|---|---|---|---|---|
| 采样纹理 | 48：set 0 有 7 张，set 1 有 41 张；材质另计 | 无 lightmap：32 + 材质；有 lightmap：36 + 材质 | 16 | **48** |
| sampler | 16：set 0 有 2 个，set 1 有 14 个；[材质纹理复用其中 12 个](../../servers/rendering/shader_compiler.cpp#L46)，不新增 | 不超过 16 | 16 | **16，所有档位** |
| storage buffer | 只读 11 个（set 0 有 8，set 1 有 2，set 2 有 1）；开纹理流送再加 1 个读写的 | 8–12 | 8 | 10 或 16，取决于后端 |
| uniform buffer | 5 个，材质再加 1 个 | 不超过 7 | 12 | 12 |
| bind group | set 0–3 全部用满 | 4 | 4 | 4 |
| 阶段间变量 | 引擎占用到 [location 14](../../servers/rendering/renderer_rd/forward_clustered/scene_shader_forward_clustered.cpp#L919)，自定义 varying 从 15 开始 | — | 16 | 28 |
| storage 纹理（compute） | SDFGI 预处理的 [`MODE_OCCLUSION` 要 10 个](../../servers/rendering/renderer_rd/shaders/environment/sdfgi_preprocess.glsl#L57)，[`MODE_STORE` 要 15 个](../../servers/rendering/renderer_rd/shaders/environment/sdfgi_preprocess.glsl#L83) | — | 4 | 8 |
| 每 workgroup 调用数 | SDFGI 优化 jump flood 为 512 | — | 256 | 1024 |

从这张表能读出原文没有写明的几条约束：

- **48 既是 Godot 的门槛，也是 Chrome 的天花板。** 分支作者在 RTX 4080 SUPER 和 Mali-G615 手机上读到的都是恰好 48；同一台 PC 上 Firefox 报 64，SwiftShader 报 16。所以不存在“再申请高一点”，“原布局全量展开再加材质”在 Chrome 上放不下。能跑起来靠的是按变体剔除未引用的绑定：剔除后留给材质的纹理是 16 张（无 lightmap）或 12 张（有 lightmap）。超过这个数，分支的做法是把数组折回元素 0（§6）；正确的做法是拆变体，或在严格模式下指出是哪个材质超额。
- **sampler 没有余量，也申请不到更多。** 引擎声明的 16 个正好用完 Chrome 的 16。WebGPU 又规定深度纹理不能配过滤采样器，凡是要给深度读取单独配一个非过滤 sampler 的地方，都得从这 16 个里腾位置（§4）。
- **storage buffer 贴着上限。** 无 lightmap 的变体是 8–9 个，有 lightmap 再加 2 个，开纹理流送再加 1 个读写的；用 storage ring 模拟 push 常量还要再占 1 个。规范默认只有 8，Chrome 给 10 或 16。每个变体都要实际核算，不能只算纹理。
- **阶段间变量：** 规范默认的 16 只给自定义 varying 留 1 个 location，Chrome 最多 28。分支为此把这项限额也按上限申请。
- **Mobile 回退不等于没有绑定问题。** [Mobile 的场景 shader](../../servers/rendering/renderer_rd/shaders/forward_mobile/scene_forward_mobile_inc.glsl#L403) 声明 27 张采样纹理，无 lightmap 的变体引用 11 张；在只有 16 张的设备上留给材质 5 张，有 lightmap 的变体同样放不下。
- **兼容模式不在范围内。** `featureLevel: "compatibility"` 的适配器在顶点阶段允许的 storage buffer 是 0，而 Forward+ 的顶点 shader 要读实例和变换缓冲；阶段间变量 15、每 workgroup 128 次调用也都不够。

| 档位（建议，不是已有 Godot 选项） | 准入与行为 |
|---|---|
| **High：桌面效果优先** | 在 adapter 上预检并显式申请 `maxSampledTexturesPerShaderStage = 48`（Chrome 上这已经是上限，见上面的账本），同时申请实际所需的 storage、MRT、workgroup、阶段间变量等限额；sampler 只有 16 个可用。成功后用 **device** 的真实能力和实际 shader layout 再校验。保留原集群数据结构和尽可能多的效果，但绑定必须按变体剔除未引用项；材质纹理超过 16 张（有 lightmap 时 12 张）的变体要拆分，或在严格模式下报错。48 是必要门槛，不是全效果通行证。 |
| **Compact：仍是真 Forward+** | 给 `RenderForwardClustered` 增加内部 Web 紧凑档；不是把 Mobile 改名。针对核心默认预算重排全局/材质资源，仍按 cluster 取局部灯、贴花/探针索引。只有该档的变体及布局被证明可创建，才允许它绕过原 48 检查。先支持 PBR + 多灯 + 阴影，再逐项加 GI 与屏幕空间效果。 |
| **Mobile / WebGPU；Compatibility / WebGL 2** | 是两个独立的后备，不算 Forward+ 达标。建议预设提供“必须 Forward+”和“允许列出的回退”。前者失败说明缺哪项限额；后者显示实际 renderer、降级效果与原因。无 WebGPU 时只有另编/另发的 WebGL 路径能救场；在获取实际 canvas context **之前**选路，已绑定不同类型就使用新 canvas 或重载另一个导出入口。不要假定两个后端的烘焙 shader 和纹理包相同。 |

**Compact 的实现顺序：**

1. 在导出阶段对每个实际入口/变体生成资源账本：stage、group、binding、类型、数量、访问方式、附件格式、workgroup。按显式 pipeline layout 的阶段可见性统计，而非看着色器源文件行数或当前非空纹理数。以 [WebGPU limits](https://gpuweb.github.io/gpuweb/#limits) 为准：核心默认每阶段 sampled texture **16**、sampler **16**、storage buffer **8**、storage texture **4**；每 pipeline **4** 组；颜色附件预算 **32 bytes/sample**；workgroup 默认 **256** 次调用、共享内存 **16 KiB**。这是可携核心档，不是所有 GPU 的硬件上限；WebGPU compatibility feature level 还可能更低。
2. 编译时剔除当前 pass/材质不使用的资源，并**同步收紧 bind group layout**。按效果族共享 sampler、按格式/尺寸合并 lightmap 层和 atlas、按对象实际影响的少量 VoxelGI 探针重新索引。纹理数组的**层**与多个独立 texture binding 的**数组**不同；3D 体纹理不能不经坐标、边缘和 mip 处理直接塞入 2D atlas。无法同池就分批或多 pass，而不是永远只采第 0 张图。
3. 合并只读灯/探针/贴花数据为有明确 stride 和偏移表的 storage buffer，或按 pass 拆布局，给实例、cluster、材质和 push 数据留出真实的槽位。例：16 纹理档可先给一个 PBR 色彩 pass 分配“4 个场景输入 + 6 个材质输入 + 4 个效果输入 + 2 个预留”；这是**设计预算示例**，不是现有 shader 的计数。超预算变体必须拆 pass、选择可声明的近似，或在严格模式指出哪个材质超额。
4. 分别烘焙 High/Compact 容器；在 JS 端按导出清单比较 `[所需 features、最低 limits]` 与 adapter，再用 [`requestDevice`](https://developer.mozilla.org/en-US/docs/Web/API/GPUAdapter/requestDevice) 申请。不要申请所有可枚举能力，也不要假报 limit。对失败保留拒绝原因；重建设备时重新获取 adapter。把**最终实例化的** `scene->get_name()`（[桌面集群返回 `forward_clustered`](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp#L5189)）和 profile 写入诊断；[现有首屏 banner](../../servers/rendering/rendering_device.cpp#L8643)先于 scene 选择，仅代表请求值，不足以做验收；脚本里的 `RenderingServer.get_current_rendering_method()` 同样只返回请求值（§1 有按 device 限额判断的脚本）。

**Compact 档可以先动的地方。** 以下按账本里无 lightmap 变体的 32 张引擎纹理估算，只是候选，都没有实现或验证过：VoxelGI 的 8 个 3D 纹理——单个物体最多受 [2 个](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.h#L74)影响，改成合并图集或按批重绑可以省 6 张左右；`ao`、`ambient`、`reflection`、`ssil`、`ssr`、`ssr_mip_level`、`sscs` 这 7 张屏幕空间输入，先用一个合成 pass 压成 2–3 张；`ltc_lut1` 和 `ltc_lut2` 合成一张两层的数组；`decal_atlas` 与 `decal_atlas_srgb` 是同一张图的两个视图，可改为单视图加 shader 内解码；lightmap 与 shadowmask 合进同一个数组的不同层。即使全部做到，要压进 16 张并给材质留出空间，仍然要限制同屏生效的 GI 种类。

## 4. 着色器是移植核心，不是把文件扩展名改成 WGSL

推荐保持一份 Godot 材质语义：`ShaderMaterial / VisualShader / 内置 GLSL / RD compute → Godot ShaderCompiler 与 ShaderRD → glslang SPIR-V → WebGPU 语义转换和反射 → WGSL + layout 元数据 → GPUShaderModule + pipeline`。浏览器接受 WGSL，不接收 Vulkan SPIR-V 二进制或桌面 PSO 缓存。**先移植分支已有的转换链和对应测试，不建议第一阶段给全部内置 shader 手写第二份实现。**

| 难点 | 要保留的语义与做法 |
|---|---|
| 绑定与反射 | Godot Forward+ 已把 set 0–3 用作场景、pass、变换、材质。[GLSL 声明](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered_inc.glsl)里的 combined sampler 要拆为 texture + sampler；保留 depth/comparison、multisampled、整数、可过滤性、数组下标和 stage 可见性。由同一映射器产生 WGSL、反射表、bind group layout 和 uniform set 更新；校验目标 profile 的槽数与 binding 编号。不要简单附加“第 5 组”。 |
| Push / specialization constants | 通用实现用有动态偏移的 uniform 或只读 storage ring，放进已存在的组；按所选 binding 类型的 device 对齐，验证 std430/std140 与 WGSL host-shareable 布局、矩阵 stride、bool 表示。按 draw/dispatch 分槽，直到相应提交完成再复用；特化常量优先映射到 `@id(...) override` + pipeline constants。**不应说 WebGPU 永远没有 push 常量类能力**：[immediates](https://developer.chrome.com/blog/new-in-webgpu-149-150) 可作快路，需 WGSL `immediate_address_space`、encoder/emdawn 接口及 `maxImmediateSize` 都满足；不能用它取代跨浏览器或大数据块的 ring：`maxImmediateSize` 的规范默认值是 64 字节，而 RD 允许的 push 常量上限是 [128 字节](../../servers/rendering/rendering_device.h#L1144)。分支没有使用 immediates。 |
| 控制流、导数、subgroup | WGSL 对导数/屏障有一致控制流要求。动态选择纹理时，必要时在分歧前计算梯度，用显式梯度/LOD；全组通过 barrier 后再处理边界线程。subgroup 是有条件的优化，不能把任意跨 lane 运算替换成单 lane 运算。没有 subgroups 时，集群按片元 `atomicOr` 或改 compute；归约用工作组共享内存或多 dispatch。f16 是可选运算能力，默认留 f32 变体；**使用 `rgba16float` 纹理并不要求 shader 开启 f16 算术**。分支在这一行走了两条捷径，移植时要知道：一是给**所有** WGSL 模块前置 [`diagnostic(off, derivative_uniformity)`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_site/CORRECTNESS_AND_COMPATIBILITY.md?plain=1#L265)；二是把引擎 shader 里的 subgroup 运算在 SPIR-V 层降成单 lane 写法，并去掉 `gl_HelperInvocation`，原因是 Firefox 的 naga 不接受 `enable subgroups`，而烘焙产物不知道将来在哪个浏览器里运行。4.8 里用到 subgroup 的有三处，而且都没有预处理开关：集群构建的片元 shader、纹理流送反馈，以及**场景 shader 自己的 cluster 遍历循环**（[贴花](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L1567)、反射探针和三种灯共 5 个循环，用 `subgroupMin/Max/Or` 让同一 subgroup 的片元遍历相同范围）。也就是说每一个受光的 Forward+ 片元 shader 都带着 subgroup 运算，没有 `subgroups` 特性或转换器不支持时，不是某个效果缺失，而是整个场景 shader 无法创建。前两处是为了减少原子写的竞争，第三处里每个片元仍按自己的 mask 过滤，所以降成单 lane 之后结果等价；关掉导数一致性诊断后得到的语义与原生 GLSL 相同（非一致控制流里的导数是不确定值）。两者都可以作为起点保留，但要留清单：哪些模块真的触发了该诊断，逐步改成显式梯度。屏障的一致性没有可关的开关，分支为此给 SPIRV-Cross 打了两个补丁。用户 shader 在分支里不能使用 subgroup 运算。 |
| 坐标与采样细节 | 用不对称测试图验证 framebuffer Y、front-face/cull、屏幕 UV、阴影比较与 reverse-Z，避免转换器和渲染器各翻转一次。逐项处理 `gl_PointSize`/`POINT_COORD`（可扩成 quad）、sampler border、LOD bias、深度纹理与普通浮点纹理的不同读法；不要全局关闭 WGSL 校验或把无法翻译的表达式变成常数当成成功。WebGPU 规定深度纹理不能配过滤采样器，而 4.8 的场景 shader 里有多处用 `SAMPLER_LINEAR_CLAMP` 直接读阴影图取深度的写法（[方向光透射](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L2688)、[omni、spot、面积光的遮挡物搜索和透射](../../servers/rendering/renderer_rd/shaders/scene_forward_lights_inc.glsl#L565)）。分支把其中一部分改成 shader 内手工双线性；其余撞上该规则的地方，驱动把那个 sampler 整体降为点采样并警告一次——同一个 sampler 上的其他纹理也跟着变成点采样。这属于要逐个消掉的静默降级，而每阶段 sampler 又只有 16 个，不能靠多加 sampler 解决（§3）。 |
| 导出与运行时 | 烘焙引擎 shader、可达材质、VisualShader 和项目 RD shader；把 WGSL、入口、反射、特化 ID 与目标能力签名一同打包。使用**目标 Web 档**而不是编辑器 Vulkan 能力生成 defines/变体，且只在 baker 的工作域生效。动态 `Shader.new()`/`set_code()`、程序生成材质与运行时 RDShaderSource 并不总可静态枚举：为全功能模板保留受支持的运行时 GLSL/SPIR-V→WGSL 路径；若另发瘦模板，则导出时明确约束，运行时缺变体要报名称与原因。 |
| 首屏与诊断 | 可分“模板预编译内置变体、导出烘焙项目材质、运行时补编”，分别计数命中、未命中与失败。[ShaderRD 缓存键含版本 hash](../../servers/rendering/renderer_rd/shader_rd.cpp#L180)：编辑器、模板、容器和转换工具要成套发布；键还应覆盖 profile、源码/defines、绑定映射及转换器版本。浏览器缓存 WGSL/元数据不等于可跨设备分发机器码。用错误作用域和 compilation info 报 shader 名、pass、stage、绑定与源位置；不要让错误变成一张能显示但少特效的截图。 |

## 5. 桌面效果逐项落地

以下是**移植后的目标与代价，不是原版 Web 已支持的列表**。“复用”表示可沿用 Godot 算法，仍依赖正确的 RD/WGSL 后端；“改写”表示仅翻译 shader 不够；“可选/近似”不能在统计中算桌面等价。

| 效果 | 策略、主要改动与验收重点 |
|---|---|
| **PBR、材质、动画、2D** | **复用。** 基色/法线/ORM、clearcoat、各向异性、rim、emission、bent normal、alpha scissor/hash 与透明排序走原材质编译器。验明切线、sRGB、预乘 alpha、负缩放背面、UV2、蒙皮/形变、MultiMesh、LOD。别漏掉 [RD Canvas](../../servers/rendering/renderer_rd/renderer_canvas_render_rd.cpp)：UI 字体、2D 光照/阴影、SubViewport 叠在 3D 上也应正确。 |
| **集群多灯、面积光、贴花、投影灯、ReflectionProbe** | **优先做到等价。** [cluster_builder_rd.cpp](../../servers/rendering/renderer_rd/cluster_builder_rd.cpp#L60) 为没有“纯副作用片元”能力的后端准备了 `USE_ATTACHMENT` 变体和带一个颜色附件的管线格式，但这条路径**只做了一半**：[`setup()`](../../servers/rendering/renderer_rd/cluster_builder_rd.cpp#L316) 仍然无条件创建空 framebuffer，而 Vulkan、D3D12、Metal 三个现有驱动对该能力全都返回 true，所以它在正式版里从未被执行过。WebGPU 的 render pass 至少要有一个附件，必须像[分支那样](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/cluster_builder_rd.cpp#L346)在 `setup()` 里补一张真实的颜色附件；SDFGI 的体素化 pass 同理。[cluster_render.glsl](../../servers/rendering/renderer_rd/shaders/cluster_render.glsl#L128) 用片元写 SSBO 位图，[cluster_store.glsl](../../servers/rendering/renderer_rd/shaders/cluster_store.glsl) 用 compute 整理，不是“全程 compute”。逐片元原子写的分支其实已经存在（[`sc_use_helper_check` 为 false 时](../../servers/rendering/renderer_rd/shaders/cluster_render.glsl#L155)，目前只给 Apple 的 MSAA 管线用），但它是特化常量：subgroup 内建和 `gl_HelperInvocation` 仍然留在模块里，要么在转换前折叠掉（分支的做法），要么改成编译期的 `#define` 变体。场景 shader 里遍历 cluster 的循环同样带 subgroup 运算（§4）。需要时改用 compute 按屏幕 tile 和深度区间保守分配，保持原 cluster 数据格式及透明物体覆盖。验证灯体穿过近裁面、重叠探针、贴花法线、面积光 LTC LUT 和灯数溢出；**分支的对照矩阵里没有面积光用例**，作者自己把它列为待办。 |
| **方向/级联、omni、spot 阴影与接触阴影** | **复用 + 局部改写。** 保留阴影 atlas、级联和全向立方体六面/双抛物面选择，不能为省 pass 把点光阴影一律换形。区分深度比较 sampler 与普通采样。4.8 [屏幕空间接触阴影](../../servers/rendering/renderer_rd/shaders/effects/screen_space_contact_shadows.glsl#L7) 用 64 线程、共享深度、`r8` storage 输出；不支持该 storage 格式时替换纹理和 WGSL 声明，边缘返回按算法定义而非依赖 border sampler。测细叶、屏幕边缘、正交相机和远近深度。 |
| **LightmapGI、天空/IBL、反射探针** | **复用运行时，不把编辑器烘焙搬进浏览器。** PC 烘焙光照与 shadowmask，Web 负责正确选层、过滤、曝光和探针更新。受限档用 atlas/分批；必须用两套不同颜色的 lightmap、两个探针做回归，防止第二组资源实际采的还是第 0 组。这不是假想：分支在纹理预算不足时会把数组折回元素 0（先展开 lightmap，后轮到 VoxelGI），折回之后第二个 LightmapGI 和任何 lightmap 的 shadowmask 读到的都是第 0 张；它的对照矩阵里没有多 lightmap、多 VoxelGI 或 shadowmask 的用例。 |
| **SSAO、SSIL、SSR、SSS、折射** | **复用效果，重排数据。** [ss_effects.cpp](../../servers/rendering/renderer_rd/effects/ss_effects.cpp)、[Forward+ 的调度](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp#L1450)依赖 depth、normal/roughness、颜色金字塔及部分历史帧。分别建 Hi-Z mip 视图、拆分读写冲突、隔离历史输入与输出；折射采 opaque copy。保留多次反弹 AO 和 specular occlusion 选项；SSR 半分辨率、步数、SSIL 半分辨率是质量档，不是功能缺失。测遮挡边界、细反光物、皮肤透射、屏外反射回退及摄像机运动。 |
| **体积雾、FogVolume、带阴影雾** | **改写成本中等，可争取等价。** [fog.cpp](../../servers/rendering/renderer_rd/environment/fog.cpp#L51)已有按 image atomics/Vulkan memory model 选变体的逻辑，[雾 shader](../../servers/rendering/renderer_rd/shaders/environment/volumetric_fog.glsl#L232)已有 buffer atomic 路径。让 Web 使用对应变体，核对 3D froxel 写入/过滤/积分、灯影与时域重投影；不要只验证无阴影均匀雾。按档调 froxel 尺寸、体积深度和更新频率。 |
| **VoxelGI** | **改写，优先保留高档。** [gi.cpp](../../servers/rendering/renderer_rd/environment/gi.cpp) 与 [voxel_gi.glsl](../../servers/rendering/renderer_rd/shaders/environment/voxel_gi.glsl) 涉及 3D 纹理、照明更新、多个实例和 mip。分离可写/可过滤格式或增加解码 pass；高档按预算展开探针，低档按对象重绑定/限同时影响数并声明约束。验静态烘焙、动态物体、更新光源、两个彩色重叠体。资源不够时可显式退到 baked GI，不能标 VoxelGI 等价。 |
| **SDFGI** | **最高风险之一；不是 WebGPU 天生做不了。** [体素化写 facing 位](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L3036)依赖 `imageAtomicOr`；用线性体素索引访问 `array<atomic<u32>>` 做真 `atomicOr`，下游直接读 buffer 或显式转换到纹理。[GI 纹理](../../servers/rendering/renderer_rd/environment/gi.cpp#L481)把 R32_UINT 与 RGB9E5、[R16_UINT 与 RGBA4](../../servers/rendering/renderer_rd/environment/gi.cpp#L476) 当共享视图；WebGPU 的 `viewFormats` 只允许一个格式和它的 sRGB 版本互换，而且根本没有 4 位通道的格式，Web 需解码到合法可采格式（分支的做法是在这类后端改存已解码的值）。体素化 pass 用的是[空 framebuffer](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp#L3272)，没有任何颜色或深度输出，需要占位附件；`r16ui` 和 `r8` 做 storage 依赖 `texture-formats-tier1`。[优化 jump flood](../../servers/rendering/renderer_rd/shaders/environment/sdfgi_preprocess.glsl#L7)是 **8×8×8 = 512** 调用，且 occlusion 有 **8 个 storage image** 的数组（连同其他绑定，`MODE_OCCLUSION` 一个阶段要 10 个 storage 纹理，`MODE_STORE` 要 15 个，Chrome 的上限是 8）；都超核心默认预算。按限额走已有普通 jump flood 或缩组并同步改 [CPU 调度阈值](../../servers/rendering/renderer_rd/environment/gi.cpp#L2222)、halo 和边界；occlusion 则分批、分通道打包或改 buffer。验面对同体素的并发写、跨 cascade 移动、回到原点、探针更新与漏光。 |
| **GPU 粒子、碰撞、拖尾、骨骼、用户 compute** | **复用 compute，不禁用整类功能。** [particles.glsl](../../servers/rendering/renderer_rd/shaders/particles.glsl)、[particles_storage.cpp](../../servers/rendering/renderer_rd/storage_rd/particles_storage.cpp)和[skeleton.glsl](../../servers/rendering/renderer_rd/shaders/skeleton.glsl)需要 storage/indirect、正确的实例与顶点步幅。测试粒子排序、SDF/高度场碰撞、吸引器、拖尾、暂停/重启。用户 RD compute 另用已知输入/输出和异步读回验证，不以粒子能动推断任意 SPIR-V 都可用。 |
| **Glow、自动曝光、色调映射、LUT、景深、调色** | **复用。** [luminance](../../servers/rendering/renderer_rd/effects/luminance.cpp)、[bokeh DOF](../../servers/rendering/renderer_rd/effects/bokeh_dof.cpp)、[tone mapper](../../servers/rendering/renderer_rd/effects/tone_mapper.cpp)需要正确的线性 HDR 中间值、降采样、曝光历史和输出颜色管理。先做 `rgba16float` 内部渲染 → SDR canvas；测高亮溢出、负值/非有限值、相机切换，避免黑斑扩散或二次 gamma。 |
| **MSAA、FXAA、SMAA、TAA、FSR 1/2** | **分类做。** MSAA 可携样本数是 **1 或 4**（还要格式支持）；2×/8×按策略映射并报告实际值（分支把 2× 和 8× 都当作 4×）。颜色用 resolve target；深度/normal 按 [RD resolve shader](../../servers/rendering/renderer_rd/shaders/effects/resolve.glsl)和[深度格式选择](../../servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.cpp#L811)处理，不能把深度当可写 storage depth。FXAA/SMAA/FSR1 先行；[TAA](../../servers/rendering/renderer_rd/effects/taa.cpp)需要速度、jitter、历史重置；[FSR2](../../servers/rendering/renderer_rd/effects/fsr2.cpp)还要改[重建深度的 image atomic min/max](../../thirdparty/amd-fsr2/shaders/ffx_fsr2_callbacks_glsl.h#L519)及[亮度计数器](../../thirdparty/amd-fsr2/shaders/ffx_fsr2_compute_luminance_pyramid_pass.glsl#L107)，可借分支的 buffer 路径，先确保 f32 正确。动态分辨率、相机瞬移和高速遮挡边缘必须单测；MetalFX 不能直连，FSR 是替代方案而非同一算法。 |
| **CompositorEffect、读屏/深度/法线、自定义后处理** | **保留 RD 扩展点。** 维持 [Forward+ 的 compositor 回调顺序](../../servers/rendering/renderer_rd/forward_clustered/render_forward_clustered.cpp#L2246)及 resolved color/depth、motion vector、normal/roughness 的可用时机。做一个真正读深度再写目标的自定义 compute 效果，在 MSAA 开关、多个 viewport、窗口 resize 下检查输出；不能把回调执行过当作效果已生效。 |
| **4.8 mip 纹理流送、VRAM 压缩、遮挡剔除** | **独立验收。** [流送反馈 shader](../../servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl#L1364)用导数、subgroup 和 `atomicMax`；[CPU 端异步读回反馈](../../modules/texture_streaming/texture_streaming.cpp#L413)。**它目前不可能在单线程模板上工作**：流送模块[直接起两个线程](../../modules/texture_streaming/texture_streaming.cpp#L296)，没有无线程分支，而 `threads=no` 的构建里 [`Thread` 是空实现](../../core/os/thread.h#L199)，线程体永远不会执行。要么把这项功能限定在 pthread 模板，要么把两个线程体改成在主循环里分片执行。反馈缓冲还会给片元阶段多加一个读写 storage buffer，要计入 §3 的账本。该设置[默认关闭](../../modules/texture_streaming/texture_streaming.cpp#L232)；分支的笔记和对照矩阵里没有它的任何记录。无 subgroup 可为各材质索引逐片元取最大值；先允许固定 mip，再验证相机远近往返的清晰度和驻留预算。`texture-compression-bc`、`etc2`、`astc` 对应的设备特性分别探测（实际全名后两者也带 `texture-compression-` 前缀）；按设备选 BC/ETC2/ASTC 包，无相应支持则提供 RGBA 或经验证的转码路径。官方 Web [默认不编 raycast/Embree](./detect.py#L85)，CPU 遮挡剔除不是装了 WebGPU 就有；单独衡量包体、WASM 内存和节省的绘制量。分支的 Web 模板默认编入了 Embree，并修了无线程构建下遮挡场景从不提交的问题。 |
| **截图、读回类脚本接口** | **行为会变，必须列入项目自查。** 浏览器里没有同步读回。分支的处理是：第一次同步调用返回空——`Texture2D.get_image()` 和 `RenderingServer.texture_2d_get()` 返回 null，`RenderingDevice.texture_get_data()`、`buffer_get_data()`、`Mesh.surface_get_arrays()`、`RenderingServer.multimesh_get_buffer()` 返回空数组，`GPUParticles3D.capture_aabb()` 返回空 AABB——之后的调用返回上一次读到的副本，只有调试导出才在控制台警告。它另外加了 `get_image_async`、`get_image_awaitable`、`texture_2d_get_awaitable` 等官方 4.8 没有的接口。移植时要二选一：沿用这套语义并把新增接口当作项目私有 API，或者按 §2 改成显式失败。项目里所有截图、小地图、取色、存档缩略图一类的代码都要逐个查。 |

### 不宜写进“与 PC 完全等价”承诺的项目

- **HDR 内部渲染 ≠ HDR 显示输出。** Glow、曝光、HDR 2D/3D 中间纹理可在 SDR 屏上工作。真正的 HDR canvas 是独立可选项：需 `rgba16float`、合适的色域/输出变换和 [`toneMapping.mode = "extended"`](https://developer.mozilla.org/en-US/docs/Web/API/GPUCanvasContext/configure)，还要系统、浏览器、屏幕整链路支持。该分支未实现最终 HDR 输出。不要把 `display-p3` 当成 HDR 判据。
- **VRS、硬件光追、设备地址。** 没有可依赖的浏览器核心映射来实现桌面 VRS attachment、BLAS/TLAS/SBT/`trace_rays` 或原生 GPU 指针。[4.8 的 RD 光追接口](../../servers/rendering/rendering_device_driver.h#L804)与普通 Forward+ 光照是两件事。不支持应如实上报；降分辨率、SSR/探针或另写软件 BVH 是不同功能，不叫硬件等价。
- **XR 和多视图。** 桌面能逐眼渲染不等于浏览器能提交 XR 帧。4.8 的 [WebXR 构建条件](../../modules/webxr/config.py)依赖 OpenGL，[WebXR 提交层](../../modules/webxr/native/library_godot_webxr.js#L473)使用 `XRWebGLBinding` 等对象。WebGPU/XR binding、会话生命周期及双眼提交要单独适配并用头显验证；首版保留独立 WebGL/WebXR 出口，不把单眼预览计作支持。
- **少数固定功能状态。** polygon line/point 模式、任意线宽、sampler 边框色、独立正反面 stencil mask、alpha-to-one 等不能全量照搬。能等价的在 shader 处理（如已知零边界），线框可生成线索引/重心坐标做调试近似；其余按材质给出诊断。特别注明 `alpha-to-coverage` 不是 `alpha-to-one`。

## 6. 参考仓库：哪些值得移，哪些不要搬

**值得用，而且比“当参考读一读”更值钱，但它不是“只加了一个驱动”。** “驱动 + 转换 + 测试”要三者一起用。只拷 `drivers/webgpu`，会漏掉 RD 语义、shader、导出器和网页初始化的另一半，而且根本编不过（见下面的引擎核心补丁）；整仓 merge 则会带入与 4.8 正式版无关的物理引擎、语言、导入器、音频重写及额外相机效果。

### 量化：分支相对上游到底改了什么

以合并基 `4d0d43b77d` 做三方比较（方法见 §8）：

- 分支改了 **3151 个路径**：新增 2783，修改 361，删除 7。新增里 1134 个是工作笔记（`webgpu_notes/`），444 个是测试（`webgpu_tests/`），911 个是第三方库（SPIRV-Tools 389、OpenRigLogic 374、Box3D 98、spirv-cross-wgsl 34 等）。
- 上游从合并基到 `4.8-stable` 改了 519 个路径，但**渲染设备的接口一个字节都没动**：`rendering_device*`、`rendering_device_driver*`、`rendering_device_graph*`、`rendering_context_driver*`、`rendering_shader_container*` 在合并基和正式版之间完全相同。`servers/rendering` 的 315 个文件里上游只改了 10 个，合计 +16/−22 行；`drivers/vulkan` 和 `drivers/d3d12` 是 0。所以分支的驱动面对的接口，就是正式版的接口加上它自己的补丁，不存在“beta 与正式版之间接口漂移”的问题。
- 两边都改过的文件只有 **60 个**。用 `git merge-tree` 在内存里做了一次真实的三方合并（合并基、分支、`4.8-stable`）：这 60 个文件里 53 个自动合并成功，**7 个文件留下 8 处内容冲突**，没有改名或删除类的冲突。与渲染有关的只有 `renderer_rd/shader_rd.cpp`（1 处）和 `shaders/forward_mobile/scene_forward_mobile.glsl`（2 处）；其余是 Web 音频 4 个（`audio_driver_web.cpp`、`godot_audio.h`、`library_godot_audio.js`、`servers/audio/audio_server.cpp`）和脚本编辑器 1 个，各 1 处。更严格的 `git apply --check`（把分支的补丁逐个套到本地 4.8 树上）有 12 个文件不通过，多出来的 5 个（4 个类文档 XML 和 `thirdparty/README.md`）只是上下文行有偏移。
- 仓库带有 `CLAUDE.md` 和上千个任务笔记，分支名里也有 `claude/…`，开发过程大量使用 AI 编码代理，下面引用的通过率都出自同一套流程的自测。这不影响许可（MIT；新增的第三方库是 Apache-2.0 或 MIT），但决定了 B、C 两类补丁要靠人逐个 review，而不是凭通过率数字信任。

### 四类内容，四种处理

| 类别 | 内容 | 结论 |
|---|---|---|
| **A. 可原样取用**：新增文件，不与正式版冲突 | `drivers/webgpu/`（39 个文件：驱动、context、shader 容器、SPIR-V 预处理 pass、WGSL 文本扫描、`wgsl_convert_cli` 及其 fuzz）；`thirdparty/spirv-cross-wgsl`（含 4 个本地补丁）、`thirdparty/spirv-tools`、`spirv-headers` 的补充头文件；`library_godot_webgpu.js`；WebGPU 烘焙平台插件；`webgpu_tests/` 里的转换语料、驱动单测和 Forward+ 对照 runner；`thirdparty/amd-fsr2` 的 0006、0007 两个补丁文件（它们改动的 FSR2 shader 属于 B 类）。 | 能用。前提是 B 类一起进，否则驱动编不过。驱动主体是一个约 1.16 万行、51 万字节的单文件，按接口分段 review；它的诊断日志都在默认关闭的 `WEBGPU_VERBOSE` 宏后面，不用清理。 |
| **B. 要随驱动一起移的引擎补丁**：改的是已有文件，只为 WebGPU 服务，在正式版上可直接套用 | RD 核心 10 个文件约 1300 行；构建脚本；`main.cpp` 里的 3 处；`display_server.cpp`；三个现有驱动各 4 行；集群构建、合成器、SDFGI、雾、FSR2 的 WebGPU 分支；烘焙器的目标能力覆盖。§2 清单里除 `platform/web`、导出器和场景 shader 以外的各行大多属于这一类。 | 能用，逐个 review。这是分支里真正的“另一半移植”。 |
| **C. 与分支私有功能缠在同一个文件里**：要按 hunk 拆 | `renderer_rd` 下被改的 87 个已有文件里，`tone_mapper`、`bokeh_dof`、`ss_effects`、`renderer_scene_render_rd.cpp`、`render_forward_clustered.cpp`、`render_forward_mobile.cpp`、场景 shader 和灯光 include 都混着相机、镜头、GTAO、micro shadow 等功能；`platform/web` 的 28 个文件里 WebGPU 与音频重写、加载界面、启动按钮、屏幕常亮混在一起；还有 `export_plugin.cpp`、`editor_node.cpp`、`rendering_server*`、`renderer_viewport*`。 | 只能取其中的 WebGPU 部分，不能整文件拿。这是路线 B 的主要工作量（§7）。 |
| **D. 不要移** | Box3D 物理（`modules/box3d_physics`、`thirdparty/box3d`；它把自己注册成默认 3D 物理后端，物理引擎设置为 `DEFAULT` 的项目会直接换引擎）；大括号 GDScript（`modules/gdscript` 下 78 个文件）；MetaHuman 导入（`modules/metahuman`、`thirdparty/openriglogic`）；Web 音频重写和 WebRTC 改动；相机白平衡、颗粒、LUT、镜头光学、光束、局部曝光、GTAO 等（`renderer_rd` 新增的 32 个文件里 31 个属于这一类，`drivers/gles3` 也为它们改了 25 个文件）；编辑器默认文件夹与拖放；指向分支发行页的更新检查；`wasm64`；`GEN_DIR`；`.github` 工作流。 | 与目标无关，而且会改变项目文件、脚本接口和 GDExtension 接口与官方 4.8 的兼容性。 |

### 驱动依赖的引擎核心补丁

分支的 README 说驱动之上的渲染器“原样运行”（run unchanged），实际不是。下面这些在官方 4.8 里都不存在，驱动的头文件和实现直接依赖它们：

- **`RenderingDeviceDriver` 新增 15 个 `API_TRAIT_*`**：`TEXTURE_GET_DATA_VIA_DRIVER`、`TEXTURE_INITIALIZE_DIRECT_WRITE`、`BUFFER_CREATE_MAPPED_AT_CREATION`、`STAGING_BUFFER_MAX_SIZE_MB`、`SKELETON_BUFFER_DIRECT_WRITE`、`FORCE_OMNI_DUAL_PARABOLOID`、`BATCH_INSTANCE_DRAWS`、`FIRST_INSTANCE_INDEX`、`BUFFER_MAP_RETURNS_SHADOW_COPY`、`REQUIRES_SYNCHRONOUS_PIPELINE_COMPILATION`、`MAX_SUPPORTED_TEXTURE_SAMPLES`、`RELEASE_SHADER_BYTECODE_AFTER_LOAD`、`UNIFORM_SET_PREPARE_FOR_USE`、`TEXTURE_VIEW_SWIZZLE`、`BUFFER_READBACK_ASYNC`。其中 `FORCE_OMNI_DUAL_PARABOLOID` 已经没有任何驱动设置，是遗留项。
- **14 个带默认实现的虚函数**：`buffer_create_with_data`、`buffer_flush_range`、`buffer_initiate_async_map`、`buffer_get_readback_status`、`buffer_write_direct`、`buffer_get_data_direct`、`texture_get_gpu_pixel_size`、`texture_readback_convert`、`texture_upload_convert`、`command_copy_buffer_to_texture_layered`、`texture_initialize_direct_layered`、`pipeline_set_async_creation`、`pipeline_is_ready`、`get_submit_to_done_latency_usec`；`Attachment` 结构多一个 `usage_flags`。因为都有默认实现，Vulkan、D3D12、Metal 驱动不用跟着改。
- **2 个新 `Features`**：`SUPPORTS_SHAREABLE_TEXTURE_FORMATS`（纹理能否按另一种同尺寸格式重解释）和 `SUPPORTS_TEXTURE_ARRAY_BINDINGS`（一个 binding 能否放纹理数组）。三个现有驱动返回 true，WebGPU 返回 false。WebGPU 驱动的 [`has_feature()`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/rendering_device_driver_webgpu.cpp#L11519) 对所有特性都返回 false，包括半精度浮点、image atomics、深度 resolve 和点大小，所以 FSR2 等一律走 fp32 和无原子的变体。
- **`RenderingDevice` 本体**：异步下载改为等真实的 map 完成（[`DownloadBatch`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/rendering_device.h#L1956)）；同步的 `texture_get_data`、`buffer_get_data` 多一个“未就绪”出参；带初始数据的缓冲和分层纹理走直写；`draw_list_draw` 多一个 `first_instance` 参数并贯通渲染图；异步 pipeline 的就绪查询；烘焙期间的 [`has_feature()` 覆盖及其作用域](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/rendering_device.h#L1104)。
- **按平台写死的条件编译。** 分支在渲染核心里新加了 21 处 `#ifdef WEB_ENABLED` 或 `WEBGPU_ENABLED`，分布在 `rendering_device.{h,cpp}`、`texture_storage.{h,cpp}`、两个场景渲染器、合成器、粒子存储和 tone mapper 共 9 个文件里；正式版的这些文件里一处都没有。它们在其他平台不生效，所以不改变桌面行为；问题在于把后端差异写进了平台宏而不是驱动能力，前提是“Web 上唯一的 RD 驱动就是 WebGPU”，比如 [`buffer_get_data()` 在 Web 上直接返回空数组](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/rendering_device.cpp#L1440)。review 时把能改成驱动 trait 的改成 trait，以后往上游提补丁或更换后端时不用重做。

### 按模块的证据与取舍

| 固定提交中的证据 | 取舍 |
|---|---|
| [设备启动 JS](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/js/engine/engine.js#L620)、[context driver](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/rendering_context_driver_webgpu.cpp#L69)、[Web 编译规则](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/detect.py#L348) | 可移设备预初始化、surface、emdawn 构建和错误回调；将限额申请改成项目需要的 profile，默认不带与渲染无关的改动。 |
| [设备驱动](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/rendering_device_driver_webgpu.cpp#L1020)、[格式映射](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/pixel_formats_webgpu.h) | 实际代码用 **只读 storage buffer + dynamic offset** 模拟 push。可借 buffer、texture、PSO、pass 拆分和 bind group 适配。虚函数签名不需要重新对齐（合并基之后上游没有改过 RD 接口），要逐项核对的是上面列出的引擎补丁、格式表和内存回收。不要按注释把该 binding 当 uniform。 |
| [转换预处理](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/spirv_preprocess.cpp)、[绑定展开规则](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/spirv_binding_layout.h#L43)、[baker 与运行时构建](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/SCsub)、[驱动说明](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/README.md) | 当前是 SPIRV-Tools 预处理 + **带本地补丁的 `spirv-cross-wgsl`**，不是“装标准 SPIRV-Cross 就有 WGSL”，也不是早期版本的 Tint。WGSL 后端来自第三方的 [`Ludicon/spirv-cross-wgsl`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/thirdparty/README.md?plain=1#L1155) 而不是 Khronos 主线，分支另打了 4 个没有上游化的补丁，并且是 2026-10-25 才从 Tint 换过来的。这 4 个补丁里，两个解决 compute 屏障的一致性，一个补 16 位归一化的 storage 格式，一个禁止生成 `for` 语句——Mali-G615 上从负数起步的计数循环一次都不执行，体积雾因此丢了密度。这类只能靠真机对照才找得到的规避措施，是分支里最值得保留的东西之一。主机 `wgsl_convert_cli`、运行时和离线烘焙要共用规则；固定第三方提交、补丁、许可证及版本键。在自己项目的 shader 语料上再决定是否替换转换器。 |
| [Web 导出器](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/export/export_plugin.cpp#L260)、[测试套件](https://github.com/Shane-Gadsby/godotwebgpu/tree/21016864dd4872788e88bfe6e4a0088323902151/webgpu_tests)、[原生对照 runner](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_tests/forward_plus/run_forward_plus.mjs#L22) | 可移目标能力烘焙、分离 shader pack、转换语料、真实 GPU 的 `--parity` 与 `--baked` 模式。检查 runner 的 SKIP/KNOWN、是否退成 Mobile 以及参考图是否真的生成；测试进程退出不等于每个效果都通过。runner 的文件头自己记着教训：移植到 4.8 时，SSAO 和 SDFGI 都曾在测试全绿的情况下失效，因为当时没有任何用例比较同一帧开与关效果的差别。它还把含 `float32-blendable`、`_check_capabilities` 等字样的控制台错误当作噪声忽略。 |

**不要继承的结论或捷径：**

1. **通过率是作者自述，而且三处数字不一致。** 顶层 README 写 2026-10-26 在真实 GPU 的 Chrome 上 **87/87**，烘焙和未烘焙都达到其 Vulkan 对照阈值；[测试 README](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_tests/README.md) 写 97；[作者笔记](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_notes/TASKS.md)里还有两条更晚的记录，一条是 [103/103（烘焙与未烘焙）](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_notes/TASKS.md?plain=1#L5753)，另一条是同步 4.8 beta 之后的 [103/103、烘焙 100/100](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_notes/TASKS.md?plain=1#L6150)，与固定提交的 [`FEATURES` 数组](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_tests/forward_plus/features.mjs)里的 **103 个条目**对得上。Firefox 的记录是 **69/71**，差在 SDFGI。这 103 项里至少 15 项是分支私有的相机、镜头和后处理功能；面积光、4.8 纹理流送、多个 LightmapGI 或 VoxelGI、shadowmask 都没有用例，作者在笔记里把[面积光用例列为待办](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_notes/TASKS.md?plain=1#L2815)。数量不等于通过数，更不是所有 Godot 功能或所有浏览器的证明。顶层 README 写 Safari 未测，而驱动 README 的兼容表写“Safari 100%”（那份文件连标题都还是 Godot 4.6），以顶层 README 为准；没有对应实机报告前标“未验证”。
2. [分支 SDFGI shader](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/servers/rendering/renderer_rd/shaders/forward_clustered/scene_forward_clustered.glsl)在无 image atomics 时用普通 `imageLoad → OR → imageStore`；并发写同体素会丢位，截图均值很接近也不能保证正确。数组展开超预算时也有折回元素 0 的策略：[`handle_budget()`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/spirv_opt_passes.cpp#L627) 规定一个模块已用的采样纹理超过 16 张时预算给到 48，否则只有 16；按声明顺序先展开 lightmap，再轮到 VoxelGI；长度超过 17 的数组一律不展开。被折回之后，第二个 LightmapGI、第二个 VoxelGI 和任何 lightmap 的 shadowmask 读到的都是第 0 个元素，驱动只警告一次。正式移植应分别用真 buffer atomics、分批/重绑定或明确拒绝；不要以容忍画错来提高“支持率”。
3. [分支的 `fence_wait`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/rendering_device_driver_webgpu.cpp#L3920)在一次事件处理后仍未收到完成信号时，会自行标记 signaled。它能避免在页面主线程死等，**不是 GPU 已经完成的证据**。分支对此已经补了一半：`RenderingDevice` 的异步下载改为通过 `buffer_get_readback_status()` 等到真实的 `mapAsync` 完成才回调，这部分可以沿用。没有补的一半是同步接口：第一次调用返回空，之后返回上一次的副本（§5 最后一行）。正式移植要么保留这个语义并写进项目约束，要么改成显式失败；不要把上一帧的数据当作同步结果交付。
4. **全局关闭导数一致性诊断。** 分支给所有 WGSL 前置 `diagnostic(off, derivative_uniformity)`，并把 subgroup 运算降成单 lane。它换来的语义与原生 GLSL 相同，可以作为起点，但不能当作“shader 已经符合 WGSL 规则”的证据（§4）。
5. **不报错、继续画的路径。** 驱动里至少有这些，多数只警告一次，有的连警告都没有：缺 `float32-filterable` 时（例如 Adreno），只用于采样的 float32 纹理在创建时被降成 float16，降不了的（storage、渲染目标）一旦绑到需要过滤的槽位，就被换成 4×4 的全零占位图，数据直接丢失；缺 `float32-blendable` 时关掉该目标的混合；线性 sampler 与深度纹理共用时把整个 sampler 降为点采样；纹理视图的通道 swizzle 被丢弃；`command_resolve_texture` 遇到不支持的格式或深度/模板格式时留着目标不 resolve；正反面 stencil mask 不同时只用正面的；混合常量的颜色和 alpha 只能共用一个；`alpha_to_one` 和 sample shading 不映射也不警告；烘焙容器里缺 SPIR-V 时特化常量回退到默认值；`get_total_memory_used()` 恒为 0，显存监视器读不到数。每一条在严格档都应该是失败，而不是一张少了东西的截图。
6. **默认值和模板选择。** 分支把 `rendering_method.web` 的默认值改成跟随项目渲染器，Forward+ 项目的 Web 导出因此一律变成 WebGPU，而它的模板又不含 WebGL。模板文件名不区分后端，导出器只按该设置往 HTML 里写 `renderingDriver`。按 §2 的要求，这两处都要改。
7. **证据的环境比看上去窄。** 自动化对照只在一台机器上跑：Linux、RTX 4080 SUPER、Chrome 带 flag 走 Vulkan 后端；手机只测过一台 Mali-G615；对照用的画面是 640×360。Windows 是 2026 年 9 月手工看的，早于换转换器；macOS 和 Safari 从未运行；Adreno 的回退路径没有在真机上跑过。带线程的模板测得最少：CI 只构建 `threads=no dlink_enabled=yes`，[构建脚本的注释](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/build-linux.sh#L20)把 `threads=no` 称作“有文档、测试过的配置”，`threads=yes` 加 `dlink_enabled=yes` 只验证到无头环境下能启动。可是带线程的导出默认会走独立渲染线程（导出选项 [`variant/separate_render_thread`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/platform/web/export/export_plugin.cpp#L592) 默认开），渲染线程自己另建一个 WebGPU device 并持有 `OffscreenCanvas`。
8. **文档与代码不一致时以代码为准。** 除了上面的兼容表：驱动 README 说 `threads=yes` 只是构建配置、不改变渲染，而代码里有上一条说的独立渲染线程；`rendering_device.h` 的注释说未就绪的 `buffer_get_data()` 返回全零，实现返回的是空数组；README 说驱动之上的渲染器原样运行，而分支改了 `servers/rendering` 下 154 个文件。

## 7. 移植顺序、构建和发布验收

先固定官方 stable 与分支 SHA，各建独立工作分支；按依赖迁移而非覆盖目录。以下每步都应能单独验收，且 `webgpu=no` 时不改变原版行为。

**两条路线，建议先 A 后 B。**

- **A. 把分支整体接到正式版上，当作对照基线，不当作交付物。** 在分支上合并 `4.8-stable`。按 §6 的实测，真实三方合并只有 7 个文件、8 处冲突，渲染相关的两个都很小。`shader_rd.cpp`：上游在 `_load_from_cache()` 里给 `group_loaded_from_cache = true` 这一句加了一行注释，分支在同一处插入了同步加载的分支，两边都保留即可；合并后要复查这条同步路径在缓存加载失败时，是否同样走到上游新加的“重新编译并回写缓存”。`scene_forward_mobile.glsl` 的两处：上游给 `inv_view_precision` 补了 `.xyz`，分支把同一行的 `draw_call.instance_index` 改成了 `batch_instance_index`，两个改动都要。得到的是“正式版 + 分支全部功能”，用它做三件事：确认分支的结论在正式版上仍然成立；在自己的 Windows 环境重跑它的对照矩阵；给路线 B 提供逐项可比的参考输出。重跑之前要改它的 runner：[Chrome 的路径和启动参数是写死的](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/webgpu_tests/forward_plus/run_forward_plus.mjs#L177)（`/usr/bin/google-chrome-stable`，加 `--enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan --ignore-gpu-blocklist`），去掉这组参数才是在测浏览器默认的后端；原生参考默认找 Linux 的编辑器二进制，用 `--godot` 或 `GODOT_EDITOR_BIN` 指定；导出脚本是 bash。条件不满足时它以退出码 2 报 SKIP，不要当成通过。文本冲突少不代表语义没问题：上游这 340 个提交改了 519 个路径，除去约 200 个文档和翻译文件，其余集中在编辑器、模块、场景层和第三方库，而分支的私有功能也大量改动这些子系统，要以构建和测试结果为准。
- **B. 最小移植分支，这才是交付物。** 从正式版出发，只取 §6 的 A、B 两类和 C 类里的 WebGPU hunk，按 §2 的清单逐文件进。每进一组，用路线 A 的构建做同场景对照。下面的 P1–P4 都在这条分支上验收。

| 阶段 | 交付与通过条件 |
|---|---|
| **P0 建基线** | 在项目副本导出官方 WebGL 基线、同视角桌面 Vulkan 基线、配套分支的 WebGPU 实验。采集本项目用到的材质、后处理、必需效果、测试机 limits。若目标机都低于 48 且必须 Forward+，把 Compact 提到首期，不赌换台独显能解决发布问题。 |
| **P1 打通设备** | 接编译门、JS 协商、context、RD driver 最小资源/命令。真实浏览器同时通过：带已知颜色的三角形、compute 写已知序列并异步读回、canvas resize、重新进入页面、设备丢失可见提示。一个三角形不叫 Forward+。 |
| **P2 打通 High 的最小集群场景** | 带入转换器、反射、材质与 PSO、cluster render/store、阴影、线性 HDR → SDR、Canvas。记录实际 driver=`webgpu`、scene=`forward_clustered`；同一像素随多个局部灯开关变化，近裁面不漏灯，测试中不接受 Mobile/Dummy。同步做目标烘焙，避免“能运行但发布首帧不可用”。 |
| **P3 铺开桌面效果** | 按依赖推进：深度/法线/速度与 resolve → 屏幕空间效果与 TAA → 雾/粒子 → 多探针 GI、SDFGI、FSR2。把项目自定义 compositor、动态 shader 和 4.8 纹理流送放进相同回归；高风险功能未过可独立标实验，不能让一个坏变体拖垮基础档。 |
| **P4 扩大覆盖并交付** | 用显式接近核心默认的 device limits 运行 Compact（不只是在高配机减少画质），再用真实集显与手机验证。测预设允许/禁止回退、无 adapter、格式缺失、纹理包切换、线程/无线程、冷/热缓存和旧 service worker。保留原 WebGL/桌面构建与图像回归。 |

**移植分支的构建接口示例**（拟采用分支的 `webgpu=yes` 命名；以下不是能直接在未改的官方源码开启功能的命令，也不是本次已运行记录）：

```powershell
scons platform=windows target=editor webgpu=yes
scons platform=web target=template_debug webgpu=yes opengl3=no threads=no dlink_enabled=no
scons platform=web target=template_release webgpu=yes opengl3=no threads=no dlink_enabled=no
```

固定 6.0.12 或已验证的更新版 emsdk，先确保 `emcc`、Python、SCons 以及原生 `wgsl_convert_cli` 及其依赖能在各自的主机/目标工具链工作；见[官方构建说明](https://docs.godotengine.org/en/4.8/engine_details/development/compiling/compiling_for_web.html)。**Windows 主机还有两个额外前提**（[分支的 `build-windows.ps1`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/build-windows.ps1#L363) 就是这样做的）：`wgsl_convert_cli.exe` 不是 SCons 目标，要在 Git for Windows 的 bash 里用 LLVM 的 `clang++` 运行 [`drivers/webgpu/wgsl_cli/build.sh`](https://github.com/Shane-Gadsby/godotwebgpu/blob/21016864dd4872788e88bfe6e4a0088323902151/drivers/webgpu/wgsl_cli/build.sh#L11)，产物放到编辑器可执行文件旁边——编辑器找不到它时只警告一次，然后导出一个完全没有烘焙的包；如果保留分支的构建期预编译表，构建 Web 模板还要求主机上有 `glslangValidator`（Vulkan SDK 自带，或用 `GLSLANG=<路径>` 传给 scons）。顺序是：编辑器 → `wgsl_convert_cli` → Web 模板。模板内含 JS、WASM、HTML 壳等，不是只换一个 `.wasm`。在同提交桌面编辑器的 Web 预设指定对应的 debug/release ZIP；普通 WebGL 另发一个预设/入口。烘焙要用有可用 RD 的宿主编辑器或实现专用离线 baker，不能未经验证就假设 headless/dummy 模式也完整烘焙。

**部署：** 正式站点用 HTTPS，WASM 以 `application/wasm` 提供，JS/WASM/PCK 与可选 shader/纹理包按同一构建版本发布、压缩并显式更新 PWA 缓存。**WebGPU 本身不要求** SharedArrayBuffer 或 COOP/COEP；**pthread 模板**才要满足跨源隔离（例如 `Cross-Origin-Opener-Policy: same-origin`、`Cross-Origin-Embedder-Policy: require-corp`，并检查跨源资产的 CORS/CORP）。先交付单线程，再谈 worker/OffscreenCanvas；自定义宿主页、iframe、离线重开分别测。图形后端移植不会自动解决官方 4.x 的 .NET Web 导出限制。

### 如何判定“PC 端的效果真的留下来了”

| 维度 | 可执行的验收办法 |
|---|---|
| **正确性** | 同一正式版场景、导入资产、相机、曝光、光源、时间步/随机种子，在 PC Vulkan 与 WebGPU 各截“关 / 开”。既检查效果在 Web 对目标区域产生预期变化，又比较该状态与原生参考；不能只算两张网页图是否不同。对 SSR/雾/TAA/FSR2 比较预热后的静帧以及固定相机轨迹的连续帧。建立每个效果的 ROI 与阈值，例如静态 SDR 场景初始门槛平均绝对通道差 ≤ `2/255`、ROI 的 P95 ≤ `6/255`，先用原生重复运行测噪声再固定；深度/ID/原子位图等离散输出用精确值，HDR 中间量在线性空间比较。 |
| **组合与负例** | 至少覆盖“多盏灯 + 贴花 + 透明”“两张不同 lightmap + 两个探针”“4× MSAA + 读深度 + compositor”“雾 + 阴影 + 动相机”“流送 + 快速往返”“SDFGI + 跨 cascade”“FSR2 + 改分辨率”。加过预算材质、第二个纹理下标、无 f16/subgroups、无压缩格式、无 WebGPU、设备丢失用例。严格档任何未预期降级/跳过/验证错误即失败。 |
| **性能与容量** | 记录尺寸/DPR、效果档、浏览器/系统/GPU、**device** limits/features、draw/dispatch/submit 数、每帧 JS↔WASM 调用与上传量、WASM 峰值和估算 GPU 驻留。分开量下载/解包、WGSL 烘焙命中、pipeline 冷编译、首个可交互帧、稳态帧时间。例：固定场景预热 120 帧后测 600 帧；以高档 1080p P95 ≤ 16.7 ms、紧凑档 720p P95 ≤ 33.3 ms 作**项目目标示例**，不是实测保证。`timestamp-query` 不可用时单列 CPU/整帧时间，不假报 GPU 毫秒；分支里 GPU 时间戳也是异步取回的，`viewport_get_measured_render_time_gpu()`、可视化分析器和动态分辨率看到的是几帧之前的值，缺该特性时读数为 0。单张 1080p RGBA16F 约 15.8 MiB，4× MSAA 加一张 resolve 约 79 MiB，尚未算深度、速度和历史帧；特效不能不计成本全开。 |
| **发布矩阵** | 桌面 Chromium（Chrome/Edge，独显及集显）、Firefox、macOS Safari；移动端至少 Android Chrome 真机、iOS Safari 真机。记录浏览器正常默认设置与实际后端；软件 GPU/强制 flag 只作诊断，不算发布通过。每个实现至少有烘焙/运行时编译、单线程、降级的证据；承诺线程版再加隔离环境。设备不足就标“未测”，不以另一个 Chromium 浏览器代替 Safari 或 Firefox。按 [gpuweb 的实现状态页](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)（2026-10 修订），默认开启 WebGPU 的范围是：Chromium 在 Windows x64、macOS、ChromeOS（113 起）和 Android 12+ 的 ARM/高通/Intel GPU（121 起），Linux 只有 Intel Gen12+（144）和 NVIDIA 加 Wayland（147），Windows ARM64 仍在 flag 后；Firefox 在 Windows（141）和 Apple Silicon 的 Mac（145/147），Linux 只在 Nightly，Android 在 flag 后；Safari 从 26 起覆盖 macOS、iOS、iPadOS 和 visionOS。不在这个范围内的组合只能算诊断。 |

**给这个项目的建议：** 先用固定发行包在项目副本上跑 P0。若自定义材质、雾、SSR、TAA 和烘焙 GI 在目标 PC 的浏览器里已接近原生，就把资源投入稳定版移植、SDFGI 原子正确性和低限额布局，而不是从零写驱动。移植本身先走路线 A 拿到正式版上的对照基线，再做路线 B。交付标准应是“哪些设备、哪个档位、哪些效果通过了同场景对照”，不是“打包成功”。

## 8. 复核方法与未验证项

**做了什么（2026-12-11）。** 参考仓库没有加进本仓库的 remote，而是在临时目录里浅克隆固定提交；正式版和合并基只取树对象：

```powershell
git init godotwebgpu-ref; cd godotwebgpu-ref
git remote add origin https://github.com/Shane-Gadsby/godotwebgpu.git
git fetch --depth 1 origin 21016864dd4872788e88bfe6e4a0088323902151
git checkout --detach FETCH_HEAD
git remote add upstream https://github.com/godotengine/godot.git
git fetch --depth 1 --filter=blob:none upstream 6b1d9928daae3867beddb1110a99468b4b09cf34   # 4.8-stable
git fetch --depth 1 --filter=blob:none upstream 4d0d43b77dd2ffbd7dc867c08bcc3dd9962fd7e7   # 合并基
```

- 合并基和领先/落后的提交数来自 GitHub 的 compare 接口：`GET /repos/Shane-Gadsby/godotwebgpu/compare/6b1d9928daae...21016864dd48`（基准在前，三个点），返回 `ahead_by`、`behind_by` 和 `merge_base_commit`。
- 三方比较：对合并基、正式版、分支和本地 HEAD 各做一次 `git ls-tree -r`，按路径比 blob SHA。
- 冲突实测：在上面的临时克隆里运行 `git merge-tree --write-tree --name-only --merge-base=<合并基> HEAD <4.8-stable>`。这是一次不动工作树的真实三方合并，直接输出冲突文件清单；再在它给出的结果树里对每个冲突文件数 `<<<<<<<`，得到冲突处数。另外对两边都改过的 60 个文件逐个 `git diff --binary <合并基> <分支> -- <文件>`，在本地 4.8 树上 `git apply --check`，作为更严格的对照。两步都只检查，不写入任何工作树。
- 文档链接：用脚本逐个解析本地相对路径和参考仓库固定提交的路径，打印行号处的代码后人工核对。
- 规范与实现：WebGPU 规范源文件 `spec/index.bs` 的限额表和特性枚举、WGSL 的 `wgsl/index.bs`、Dawn 的 `src/dawn/native/Limits.cpp`、gpuweb 的实现状态页、Chrome 的 WebGPU 更新日志，以及 Emscripten 和 Godot 4.8 的文档。

**没有做，因此仍是推断的部分。**

- 没有构建任何东西，也没有在任何浏览器里运行分支的发行包。三方合并只在内存里做过，8 处冲突没有实际解决，合并结果也没有编译过；“文本不冲突”不等于能编过，更不等于行为正确。
- Chrome 的 48、16、10/16 等上限来自 Dawn 源码的档位表，与分支笔记里两台设备的读数吻合，但没有在本机读过。Firefox 的 64 只出自分支笔记。macOS 上的 Chrome 和 Safari 没有任何来源的读数。
- §3 账本里“单个变体引用”的数字，是按 shader 源码的预处理条件推出的上界，不是对编译产物做反射得到的。导出期的资源账本工具做出来之后，以它的输出为准。
- §6 里“只为 WebGPU 服务”和“私有功能”的划分，文件级的结论核对过差异内容，hunk 级的比例只用关键字估过量级；逐个 hunk 的归属要在路线 B 实际拆分时确认。
- 分支的测试结论全部是作者自述，本文没有复现其中任何一条。

规范入口（草案与发布快照可互为备用）：[WebGPU 编辑草案](https://gpuweb.github.io/gpuweb/) · [W3C WebGPU](https://www.w3.org/TR/webgpu/) · [WGSL 编辑草案](https://gpuweb.github.io/gpuweb/wgsl/) · [W3C WGSL](https://www.w3.org/TR/WGSL/) · [WGSL 规范源文件](https://github.com/gpuweb/gpuweb/blob/main/wgsl/index.bs) · [Godot 4.8 渲染器对比](https://docs.godotengine.org/en/4.8/tutorials/rendering/renderers.html) · [Dawn 限额分级表](https://github.com/google/dawn/blob/main/src/dawn/native/Limits.cpp) · [gpuweb 实现状态](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status)。
