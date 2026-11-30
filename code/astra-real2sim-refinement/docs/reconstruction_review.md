# 三视角重建与点云 loss 审核实验

代码与所有原始输出位于 H20 的 `/opt/external/astra_modeling_agent`。旧路径 `/opt/external/astra_modeling_agent` 是兼容软链接。此实验不修改机器人、场景参数、VLA 评测协议或 promotion gate。

## 实际执行范围

对 PickUpTestTube 的 episode 0、3、6 的完整视频按 5 Hz 采样，分别为 50、50、47 个同步时刻，共 147 个时刻、441 张图片。每个模型都处理完全相同的输入，共 441 次三视角推理。源视频为 30 fps。保留每个时刻的 action、机器人 state、原始时间字段和视频 SHA-256。这里的“同步”指数据集提供的共同帧序号；没有独立硬件同步误差标定，source_time 字段仅有两个通道，不能据此断言三台相机硬件同步。

每个时刻独立输入 front、left、right 三张图，**本批是逐帧多视角 3D，尚不是跨时间联合优化的 4D**。右腕相机会运动。模型估计所有相机位姿后，点云统一表达在固定 front 相机坐标下；没有逐帧 ICP、中心归一化、尺度平滑、深度补全或注入仿真几何。

| 实跑模型 | 输入分辨率 | 输出/选择理由 |
|---|---|---|
| DA3-Large-1.1 | 每视角 504×378 | 多视角深度、相机内外参；使用修正版本的官方权重 |
| Pi3X | 每视角 518×392 | 点图、置信度和相机位姿；支持以后增加深度、相机先验 |
| VGGT-1B | 每视角 518×392 | 相机参数与深度反投影点云，作为广泛使用的基线 |

这是按各模型常用分辨率进行的功能比较，不是严格等算力或同分辨率排行榜。Pi3X 的显示内参由其 camera-space point map 拟合，只用于投影展示，拟合残差随帧记录。三个权重均使用固定 revision，并通过 Hugging Face 官方 LFS SHA-256 校验；源码提交和权重校验记录在 `deliverables/reconstruction_review_20260921/model_versions.json`。

## 视频怎么读

每个模型 × 每个 episode 一段视频，共九段，播放速度对应原始时间，重建更新为 5 Hz。最后一个采样间隔可能比源 episode 多不到 0.2 秒，输入索引和原始时长均保留。

- 第一排：真实 front、left、right。
- 第二排：三视角点云融合后，分别从该时刻模型估计的三个相机投影。
- 第三排：真机 front 的固定试管架裁剪、对应点云裁剪、固定 +18° 斜视点云。
- 点云颜色直接来自输入 RGB；透明玻璃上的颜色可能属于透射背景，不能当作物体表面颜色真值。
- 视频保留所有有限点，不按置信度剔除玻璃区域；使用最近深度的 z-buffer，没有补洞。
- 斜视相机只由首帧确定，之后保持不变；没有为了好看逐帧追踪/缩放点云。

原相机投影与真实图片接近，是深度反投影的自然结果，不能用它证明三维结构正确。重点审核斜视角下玻璃是否成为空心管、是否被当成桌面/背景、左右视角是否重合、接触抬升阶段的几何和尺度是否稳定。

逐帧未筛选点云、置信度、相机和颜色在 `runs/reconstruction_review_20260921/{da3,pi3x,vggt}/episode_*/`。审核包包含每段首、中、末三帧的 PLY，支持独立旋转检查；PLY 最多均匀保留 350,000 点，完整 NPZ 留在服务器。

## 调研候选及后续路线

| 工作 | 能力 | 对当前输入的使用方式与限制 |
|---|---|---|
| [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3) | 任意视角深度与相机重建，可输入相机先验 | 已实跑同步三视角；跨时间直接堆输入会引入动态场景假设问题 |
| [Pi3X](https://github.com/yyfz/Pi3) | 多视角点图、相机、可选多模态条件 | 已实跑；近似公制输出仍需校准验证，不能直接当作精确毫米真值 |
| [VGGT](https://github.com/facebookresearch/vggt) | 联合相机、深度、点图、跟踪 | 已实跑每时刻三图；静态多视角模型不能自动保证物体跨帧身份和运动一致 |
| [MapAnything](https://github.com/facebookresearch/map-anything) | 多模态公制重建，可使用已知标定/位姿/深度 | 未实跑；适合下一轮把真实标定与机器人运动学先验显式输入 |
| [CUT3R](https://github.com/CUT3R/CUT3R) | 带持久状态的在线三维重建 | 未实跑；更适合时序，但不能把同一时刻三相机随意串成三个不同时间 |
| [MonST3R](https://github.com/Junyi42/monst3r) | 动态视频重建与全局优化 | 未实跑；可比较时序稳定性，需明确多相机与时间的对应关系 |
| [V-DPM](https://github.com/eldar/vdpm) | 随时间变化的稠密点图与运动 | 未实跑；官方演示以视频时间索引运行，多相机同步条件仍需专门适配 |

本次选择前三个，理由是用户允许“每帧三视图过 3D 重建”，可以先验证玻璃几何是否足够可信，再支付时序联合重建的适配成本。没有把未运行的模型写成实验结果。

## 接入 refinement 的建议

新增实验模块 `modeling_agent/refinement/pointcloud_loss.py`，暂不改变现有 gate。

1. **形状项**：对同一物体、匹配可见面的点云，分别去中心并除以 RMS 半径，再计算双向 trimmed Chamfer。它对平移、正的等比缩放不变，保留朝向差异。该项不评价管径的绝对大小或抓取是否抬起；遮挡导致的可见面不同也会使归一化有偏。
2. **动作状态项**：仅用对应的静态锚点求一次 `s,t`，对整个 episode 固定 `s P_real + t`。逐帧物体点云与 MuJoCo 对应可见表面比较，并除以固定锚点长度。对真实重建整体坐标平移/缩放不敏感，但保留目标相对试管架的位移和尺寸比例。此实现不允许额外旋转；坐标朝向必须先依据相机/标定统一。
3. **接触与任务项**：保留实际物理解算的抬升高度、持续夹持、滑落和碰撞信息。不要用每帧对试管独立做最佳对齐的 Chamfer 替代这些项。
4. **视觉项**：标签和试管架 mask、RGB/SSIM、材质/光照 loss 继续存在。玻璃点云质量通过审核后再逐步提高 3D 项权重，不立即全量替换 mask。
5. **质量门控**：分物体评价点数、跨视角一致性、遮挡覆盖和时间稳定性；不足时返回 unavailable，不能算零误差。背景需剔除或降低权重，六根试管、三色标签与试管架分别加权，不能让墙面的大量点淹没动作区域。
6. **相机分支**：采用独立重投影/相机标定目标，并延续减少相机 propose 的约束；禁止依靠相机变化吸收物体状态误差。机器人参数保持既定 md 约束。

如果标定尺度尚不可得，可先使用上述固定锚点归一化的状态项；若要判定是否真实抬升 8 cm，仍必须有可靠公制尺度。真实 video 重建不是 ground truth，尤其玻璃的折射、反光、低纹理和夹爪遮挡均可能造成系统偏差。

已有 `world_loss.py` 的静态配准、物体运动、任务成功和组合权重保持原样。本次四项单元测试覆盖全局平移/缩放不变、非等比形变可识别、固定锚点后抬升失败可识别、缺失/退化点云不伪造零损失。

## 复现

运行器从仓库内 `.runtime/reconstruction_sources` 读取锁定的官方源码，从 `models/reconstruction` 读取校验过的权重。模型依赖安装在仓库 `.runtime/reconstruction_deps`；借用已有 Python/Torch 解释器进行只读运行，不向 `/opt/external` 安装或写文件。

```bash
cd /opt/external/astra_modeling_agent
PYTHON=/opt/external/cosmos3-edge-arx5-inference/.venv/bin/python
RUN=runs/reconstruction_review_20260921
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" scripts/prepare_reconstruction_review.py \
  --dataset datasets/PickUpTestTube --output "$RUN/inputs" --episodes 0 3 6 --stride 6
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 "$PYTHON" scripts/run_reconstruction_review.py \
  --model da3 --inputs "$RUN/inputs" --output "$RUN/da3"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" scripts/render_reconstruction_review.py \
  --model da3 --inputs "$RUN/inputs" --predictions "$RUN/da3" \
  --output deliverables/reconstruction_review_20260921
.venv/bin/python -m unittest discover -s tests -p test_pointcloud_loss.py -v
```

将模型名改为 pi3x/vggt 即可运行另两个候选；使用空输出目录或保留输入/模型完全相同才能安全复用已计算帧。完整实验不需要在线 API 调用，也没有自动修改场景参数。

## 本次结果与限制

九段视频均完成。目视检查了初始、接触、抬升和末帧：三者都能形成大体试管架/机械臂结构，但透明管壁、试管与夹爪的接触处仍存在缺面、重影、背景混合；未得到可直接当作高精度物理真值的玻璃表面。

固定 front 画面左上墙面 ROI 的预测中位深度，在每个 episode 内的相对标准差如下。它混合了模型尺度漂移与局部深度变化，只是稳定性诊断；没有真实深度真值，不能称为几何精度或用它独立决定哪个模型最好。

| 模型 | ep 0 | ep 3 | ep 6 |
|---|---:|---:|---:|
| DA3-Large-1.1 | 6.53% | 7.89% | 6.09% |
| Pi3X | 6.95% | 7.29% | 6.17% |
| VGGT-1B | 3.92% | 4.98% | 4.41% |

当逐帧独立预测存在不同尺度规范时，仅首帧的一次静态配准不能消除后续重建漂移。本原型刻意保留该问题，不把它误当成可靠动力学证据。下一轮应测试已知真实相机标定/机器人运动学条件下的重建，或时序模型；也可以仅依靠固定世界中的静态对应锚点校正每帧的重建规范，但绝不能对运动目标独立拟合或利用目标运动来求这个校正。

推理平均耗时约 DA3 0.207 s、Pi3X 0.246 s、VGGT 0.263 s/三视角时刻（H20，包含预后处理，不含模型加载、NPZ 压缩和视频渲染；不同模型并行运行，这些数值不是严格性能基准）。
