# 整段三路视频统一输入的点云重建

工作目录：`/opt/external/astra_modeling_agent`。本实验沿用上一轮的 episode 0、3、6，**每个 episode 独立重建**，其三个相机、所有采样时刻共同组成一个模型输入。

## 实际输入和计算

| Episode | 视频时长 | 采样时刻 | 每次统一输入图片 | 每模型前向次数 |
|---|---:|---:|---:|---:|
| 0 | 10.00 s | 50 | 150 | 1 |
| 3 | 9.83 s | 50 | 150 | 1 |
| 6 | 9.37 s | 47 | 141 | 1 |

直接复用上一轮 5 Hz 采样图片，三个模型和两种运行模式使用完全相同的图片/帧索引。排序为时间优先：`front(t0), left(t0), right(t0), front(t1), ...`。

- DA3-Large-1.1：真实输入 tensor 为 `[1,150,3,378,504]`（ep 6 为 141）。
- Pi3X、VGGT：真实输入 tensor 为 `[1,150,3,392,518]`（ep 6 为 141）。
- 注册 forward hook，逐次验证实际前向次数恰为 1、图像维度等于 150/141；记录在各 episode 的 `joint_summary.json`。
- 模型所有时刻输出仅使用第一张 front 图片的相机坐标变换一次。没有逐时刻重新对齐、缩放、ICP 或时序平滑。输出尺度未通过公制校准，不能将 PLY 直接当作毫米级几何真值。
- 没有改变权重、机器人、MuJoCo 场景、物理参数或 refinement gate。
- 先做了每段 16 时刻 / 48 图片的容量检查，随后主实验扩展到全部 5 Hz 采样；仅保留容量检查的紧凑统计，删除其临时点云和输入。

这三个模型的此调用方式没有显式时间 token 或运动物体跟踪。它是**整段多视角图片联合重建**，尚不等于完成动态物体约束的 4D 重建。

## 视频怎么读

每个模型 × 每个 episode，共九段完整对照视频。编码为 30 fps、按源帧间隔保持采样画面，视频时长与源 episode 一致；内容更新为 5 Hz。

1. 上排：当前时刻真实 front / left / right。
2. 中排：联合重建中当前时刻那三张图对应的点云，从模型预测的三个相机投影。
3. 下排左：上一轮“每次仅三张同步图”的固定斜视角。
4. 下排中：本轮“整段 150/141 张图共同输入”的当前时刻点云，固定斜视角。
5. 下排右：整个 episode 所有时刻点云的合并，绕场景旋转。这里故意保留不同时刻的运动姿态叠加，不代表一个真实瞬时物理场景。

独立模式和联合模式的斜视相机各自由首帧试管架确定，并在整段保持不变；它们只是便于观察的相似视角，没有用真实 3D 真值将两份点云强制配准。

整段合并点云包含约 2700–3000 万个原始预测点。PLY 和旋转预览使用固定随机种子、各时刻等额的均匀随机采样，总计约 100 万点；完整逐时刻点云均留存。规则间隔的像素抽样会产生条纹，因此最终展示改为随机均匀采样。未按置信度剔除点、未进行补洞或去除运动重影。

## 实测稳定性

固定 front 左上墙面 ROI 的预测深度相对标准差（越低表示这个诊断区域更稳定）：

| 模型 | ep 0：逐帧 → 联合 | ep 3：逐帧 → 联合 | ep 6：逐帧 → 联合 |
|---|---:|---:|---:|
| DA3-Large-1.1 | 6.53% → 2.55% | 7.89% → 2.08% | 6.09% → 1.90% |
| Pi3X | 6.95% → 3.45% | 7.29% → 4.36% | 6.17% → 2.52% |
| VGGT | 3.92% → 4.59% | 4.98% → 4.32% | 4.41% → 4.44% |

DA3 和 Pi3X 在这三个片段的该诊断上改善；VGGT 没有一致改善。**这不是几何准确度**，也不能证明试管管壁、夹爪接触或抬升轨迹正确。透明/折射表面仍有缺面、重影和背景混合，所有时间直接合并还会包含不同运动姿态。

固定 front 相机在联合估计中仍出现少量漂移：最大平移相对墙面深度约 0.36–1.41%，最大旋转约 0.29–0.61°。上一轮模式逐帧把 front 强制作为坐标原点，因此其零相机漂移是人为规范，不能当作更准确的相机估计。详细逐帧统计见 `comparison_metrics.json`。

## 对后续 loss 的含义

静态资产可使用跨时间的多视角信息增加覆盖率，但合并前仍需做静态/动态分离和质量检查。动作状态 loss 应使用各时刻对应的点云，在共同坐标系里与该时刻仿真对比；不能拿整段所有运动姿态的并集去评价一个时刻的抓取状态。当前结果未进入参数 promotion，等待目视审核。

## 文件和复现

- 输入：`runs/reconstruction_review_20260921/inputs`，沿用上一轮。
- 联合推理：`runs/reconstruction_joint_20260921/dense_5hz/{da3,pi3x,vggt}/episode_*`。
- 每个 episode 下：逐帧 NPZ 点图/颜色/置信度/相机、帧记录和 `joint_summary.json`。
- 展示：`deliverables/reconstruction_joint_20260921`，九段视频、九份整段合并 PLY、预览图、输入和版本记录、同步对比页面。
- 48 图容量检查：`runs/reconstruction_joint_20260921/pilot_48_images_summary.json`，非主结果。

```bash
cd /opt/external/astra_modeling_agent
PYTHON=/opt/external/cosmos3-edge-arx5-inference/.venv/bin/python
BASE=runs/reconstruction_review_20260921
JOINT=runs/reconstruction_joint_20260921/dense_5hz
CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 "$PYTHON" scripts/run_joint_reconstruction.py infer \
  --model da3 --inputs "$BASE/inputs" --output "$JOINT/da3"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" scripts/render_joint_reconstruction.py \
  --model da3 --inputs "$BASE/inputs" --joint "$JOINT/da3" --baseline "$BASE/da3" \
  --output deliverables/reconstruction_joint_20260921
```

将模型名替换为 pi3x/vggt，选择空闲 GPU 即可。权重沿用已校验的官方版本，没有重新下载。模型选择、来源和上轮 point-cloud loss 原型见 `docs/reconstruction_review.md`。
