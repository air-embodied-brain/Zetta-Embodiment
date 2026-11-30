# PickUpTestTube：当前 Codex 会话驱动的多 episode refinement

当前运行已升级为 `runs/pickup_refinement_v2`；本轮执行结果和相机接口见 `docs/pickup_refinement_continuation.md`。以下早期运行记录保留用于追溯。

工作目录：`/home/user/gkj/astra_modeling_agent`。输入只读：`/home/user/chenfu/data/lerobot/PickUpTestTube`。
用户指定前 10 个完整 episode：0–9，共 3054 个时间步、9162 个三视角图像。全部属于本轮开发集，不宣称独立测试集泛化。

## 已实现的闭环

```mermaid
flowchart TD
    D["10 episodes：视频 / state / action"] --> O["冻结观测：可见区域 mask / 初态 / 轨迹观测"]
    L["共享场景：29 个 link 的 geo / texture / physics"] --> C["编译同一个 MJCF revision"]
    O --> R["每段独立 reset；action 推进物理状态"]
    C --> R
    R --> M["三视角 RGB / segmentation / PSNR / SSIM / mask IoU"]
    M --> W["按连续 1 秒窗口排序；导出最差片段"]
    W --> Q["request.json + prompt.md + 视频证据"]
    Q --> A["当前 Codex 会话：诊断 / 参数修改建议"]
    A --> P["agent_proposal.json"]
    P --> G["10 段完整 gate"]
    G -->|接受| L
    G -->|拒绝，保留当前版本| Q
    R --> B["同一状态可由 Blender Cycles 重渲染"]
```

没有新启动的 Codex CLI、模型 API 或自动伪造的 agent 回复。
`next-request` 立即返回；当前会话通过 SSH 读取请求、查看证据、编写候选，并调用 `submit`。
`submit` 执行确定性的完整回归，最后产生下一条请求。停止交互后不会自行唤醒桌面会话；恢复时再次读取请求。
长时间仿真可用 nohup 启动并读取日志，不要让一个工具调用阻塞等待同一个会话回答。

## 场景与位姿分开保存

- `revisions/<sha256>/scene.json`：29 个 link 的固定 ID、父子关系、geometry scale/mesh overrides、各视觉部件材质、mass/friction/solref、共享控制映射与 solver 配置。
- `scene.xml`：相同 revision 的编译产物；原始 mesh、URDF、Blender 文件有 SHA256 清单。
- `link_catalog.json`：完整的有效几何、材料与物理参数，包含每个 geom、质量/质心/主惯性、惯性坐标、关节阻尼、摩擦、接触软化、碰撞位和 margin。
- `observations/episode_XXXXXX/initial_state.json`：该 episode 的初始 position/pose，不改变共享几何或材质。
- `evaluations/.../episode_XXXXXX/rollout.npz`：每帧所有 link 的 position/quaternion、qpos/qvel、控制、接触力和相机变换。
- `observed_tracks.npz`：可以多视角一致性检验的粉色标签中心观测，单独存放。不可观测的完整 6D pose 不伪装成真值。

几何支持共享 link 缩放、替换已注册的视觉或碰撞网格；网格可以由任意建模程序生成，路径和内容哈希必须记录。
第一版不自动增删 link，也不自动改变碰撞片数量；结构拆分属于后续扩展。
质量变更更新惯性；非均匀缩放使用二阶矩变换更新完整惯性张量。非均匀缩放圆柱等 primitive 需要先显式替换为合适的碰撞 mesh。

材质支持各部件 RGBA、roughness、metallic。Blender 桥保留原节点图并修改暴露的标量；第一版没有自动 UV 重绘或纹理生成模型。

## 初始化与动作语义

实读数据：前 7 维置零，活动臂为右侧 7 维；与元数据中残留的原始统计不可混用。
`action[t] == state[t+1]`，这是下一关节反馈构造的代理动作，不是真实控制器命令。
机器人使用右臂六转动关节和夹爪编码映射；左臂使用原资产中的显式静止先验。

时刻 t 先保存状态，再用 action[t] 推进一个 1/30 秒区间，得到时刻 t+1。
因此 N 帧观测对应 N-1 个可验证转移；最后一条 action 不额外伪造一个没有真实观测的评分帧。
种子场景仅启用夹爪及其附件的机器人碰撞，未启用完整机械臂自碰撞/环境碰撞。
关节由有限力 position actuator 驱动，物体为 freejoint；reset 后只用 mj_step 求解，未来真实物体位置不注入物理状态。
渲染时读取保存的仿真 qpos 是缓存渲染，不是把真实轨迹喂回求解器。

当前初始化以 episode 0 的原始场景为锚点，拟合其他 episode 相对于 episode 0 的首帧可见区域变化。
这样不会将原有相机/形状误差全部吸收到物体初始位置。
坐标系保持原 Blender 世界坐标、米、z 向上；初态在开始共享参数 refinement 前冻结。

这仍是估计的配准：相机标定来自原资产，透明物体的旋转与遮挡存在歧义。
机器人每帧 pose 来自 FK/物理求解；其他 link 的完整物理 pose 是仿真预测，不能当作已测得的真实 6D 标签。

## Mask 与指标

首版内置两种可见表面 mask：
1. 粉色试管标签，对应 `pink_labelled_target_tube` 的标签几何；
2. 黄色试管架，对应架子的黄色表面。

内置方法是 HSV + 连通区域，**不是 SAM，也不是完整透明试管的人工真值**。
每帧记录置信度、覆盖数；检测不到的弱标签视为未知。空 mask 不记为完美 IoU。
其他 link 仍有共享参数与每帧物理状态，但没有因此自动获得可靠真实 mask。

可以在配置中提供 `external_masks`，用经过检查的 SAM/人工掩膜替换内置观测，目录为：

```text
<external_masks>/episode_000000/front/pink_label/000000.png
<external_masks>/episode_000000/front/yellow_rack/000000.png
... left / right；每帧单通道 PNG，0 为背景，255 为前景
```

默认整个评测使用 MuJoCo 的 RGB 和实例几何 segmentation。PSNR/SSIM 在解码的真实 RGB 与直接渲染 RGB 上计算，不使用再压缩视频做像素指标。
当前可见范围内的 mask loss 权重 0.7，光度项权重 0.3；光度项组合归一化 MSE 与 SSIM。
所有 3054 帧、三个视角均计算；episode 等权汇总，不让长片段自动拥有更大权重。
最差片段是连续 1 秒滑窗的平均误差，导出排名和互不重叠的代表窗口。

`metrics.npz` 中：
- rgb 维度 N×3×3，末维依次 MSE、PSNR、SSIM；
- mask_iou 为 N×3×2，未知值为 NaN；
- loss 为 N×3；
- 另存真实与仿真可见表面的平均颜色，辅助诊断。

独立 gate 检查协议/观测哈希、episode 与帧覆盖、数值警告、执行器力限、穿透退化、各 episode 和最差窗口退化。
总误差改善不足、单个 episode 超容差退化，或改动观测/评分代码，均不能直接采纳。
穿透检查包含相对基线容差，不能据此声称基线具有实测物理正确性。
每条建议、候选、接受/拒绝原因都保留；真实任务成功尚未认证。

## 在 dodo 上运行

现成 Python：
`/home/user/chenfu/.venv_data_collect_py312/bin/python`。
本次复用其中的 MuJoCo 3.8.1、NumPy、SciPy、PyAV、OpenCV、PyArrow；没有修改该环境。
Blender 4.5.3 保存在本仓库 `.runtime/blender-4.5.3-linux-x64/blender`。

```bash
cd /home/user/gkj/astra_modeling_agent
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl
RP=/home/user/chenfu/.venv_data_collect_py312/bin/python

# 当前运行：查看状态与读取待决策请求
"$RP" -m modeling_agent.refinement status --run runs/pickup_refinement_v2
"$RP" -m modeling_agent.refinement next-request --run runs/pickup_refinement_v2

# 当前会话生成符合请求编号、base_revision 的建议 JSON 后提交
"$RP" -m modeling_agent.refinement submit \
  --run runs/pickup_refinement_v2 --response /absolute/path/agent_proposal.json

# 中断后恢复：会重新执行未完成的确定性评测，不追加模型调用
"$RP" -m modeling_agent.refinement resume --run runs/pickup_refinement_v2
```

新运行需复制配置并使用一个新的 run_root：

```bash
"$RP" -m modeling_agent.refinement init --config /absolute/path/new_config.json
"$RP" -m modeling_agent.refinement evaluate --run /absolute/path/new_run
```

建议 JSON 的最小形式：

```json
{
  "request_id": "从 next-request 读取",
  "base_revision": "从 next-request 读取",
  "rationale": "根据哪个失败片段提出什么可检验假设",
  "evidence": ["片段、图像和数值证据的路径"],
  "hypotheses": [{"cause": "可能原因", "test": "如何区分其他原因"}],
  "operations": [
    {
      "target": "pink_labelled_target_tube",
      "section": "physics",
      "changes": {"mass_kg": 0.02}
    }
  ]
}
```

这里的质量只是格式示例，不是本次辨识得到的参数。过期 revision 和无变化候选会被拒绝。
修改 controller 时 target 使用 `controller`，changes 指定共享映射字段。
如果修改了初始化/观测/评价代码，建立新运行和新基线；不要原地重写旧协议让旧分数继续可比。

## Blender 状态桥

`scripts/render_blender_states.py` 关闭源动画与刚体烘焙，按 rollout 的全部 link 和相机位姿更新源 Blender 资产。
已实际渲染 episode 0 的全部 300 帧、三个视角，并检查首帧、中间帧和末帧。它不是旧 Blender 视频与新 MuJoCo 视频按时间拼接。
可以渲染指定帧，也可用 `--frames all` 渲染整个 episode：

```bash
.runtime/blender-4.5.3-linux-x64/blender --background --disable-autoexec \
  --python scripts/render_blender_states.py -- \
  --scene-spec /absolute/path/revisions/<revision>/scene.json \
  --episode-dir /absolute/path/evaluations/<evaluation>/episode_000000 \
  --frames 0,149,299 --output /absolute/path/blender_render --samples 4
```

当前自动 gate 的主渲染器是 MuJoCo；Blender 桥输出高保真材质的 RGB 诊断结果，尚未替代所有回合的默认渲染器。
最低成本阶段主要验证动作、状态、指标与会话接口闭环，不宣称视觉或物理收敛。

## 代码入口与验证

- `modeling_agent/refinement/data.py`：LeRobot v3 路由和逐帧时间校验。
- `scene.py / runtime.py`：共享场景编译、有限力回放和状态缓存。
- `observations.py`：弱 mask、相对初始化、多视角标签中心观测。
- `metrics.py / evaluation.py`：全帧指标、片段排序、视频证据、独立 gate。
- `session.py / cli.py`：非阻塞文件请求、候选提交、恢复。
- `scripts/probe_pickup_controls.py`：初始化与夹爪映射的控制对照。
- `scripts/export_link_catalog.py`：有效 link 参数导出。
- `tests/test_refinement.py`：指标、时间窗口、过期修改、回归 gate 与文件请求行为。

全新环境可安装项目的 `refinement,test` extras；它使用本次核验的 MuJoCo 3.8.1，不与 legacy `mujoco` extra 的 3.3.7 固定版本混装。
初始化运行需要先准备 `assets/pickup_seed`，其中是用户提供的源资产及其导出；这些二进制文件和运行结果保留在服务器，未自动加入 Git。

## 调试过程中保留的有效发现

早期运行 `runs/pickup_refinement` 使用绝对图像框拟合初态。材质修改降低图像误差并通过当时的回归；但随后控制对照发现初态被标定误差拖偏：同一 episode 0、同一较小夹爪开度，图像框拟合初态不能抬升，原种子初态能抬升约 0.244 m，保持动作对照不抬升。
因此新运行 `runs/pickup_refinement_v1` 使用 episode 0 锚点的相对初始化，重新计算基线。不同初始化协议的分数不能当作同一 gate 的直接改进量。

新基线下，12.5 mm 闭合坐标候选虽然降低总体图像损失，但 episode 2 的穿透从 3.886 mm 增加到 6.375 mm，被拒绝。随后提出更保守的 21.25 mm 候选，也完成同样的 10 段 gate；因总体误差没有改善而被拒绝。当前保留新基线，等待 request_000003，完整数值见 `docs/pickup_refinement_results.md`。

所有提案均由当前 Codex 会话根据图像与数值证据写出；规则代码只计算指标和执行 gate，没有把规则文本冒充大模型决策。
