# PickUpTestTube 首轮运行结果

本文件是首次交付的历史快照；后续已经执行降力、相机和顶板厚度试验，最新进度见 `docs/pickup_refinement_continuation.md`。

工作目录：`/home/user/gkj/astra_modeling_agent`。本次交付是已执行的当前会话驱动 refinement 闭环，场景尚未收敛；当前保留版本尚未复现完整抓取。

## 覆盖与实际执行

- 用户指定数据集前 10 个完整 episode（0–9），全部三个视角：3054 个时间步、9162 个视频帧观测。
- 场景抽象为 29 个 link，共享 geometry、材质、物理参数与控制配置；每个 episode 单独冻结初态，物理求解后记录每帧 pose。
- 当前 Codex 会话通过 SSH 读取最差片段及指标，写入建议 JSON；没有启动另一个 Codex CLI 或调用模型 API。
- 已执行早期基线、外观候选、修正配准后的完整基线、两次控制候选；每次 gate 都覆盖 10 段全长数据。
- 首轮外观修改曾通过早期协议的 gate。随后发现绝对框拟合初态存在偏差，改用 episode 0 锚点的相对配准，并创建独立运行重新建立基线；不同协议的分数不能直接作为改进量。

## 当前协议下的结果

损失越低越好。mask 分别是可见粉色标签和黄色试管架的弱标签，不是完整物体的 SAM 真值。当前全量 gate 使用 MuJoCo RGB。

| 版本 | 平均损失 | PSNR / dB | SSIM | 标签 IoU | 架子 IoU | 决策 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| baseline | 0.511193 | 14.3222 | 0.561443 | 0.044284 | 0.438929 | 保留的基线 |
| closed_12_5mm | 0.509898 | 14.2853 | 0.560002 | 0.049281 | 0.438521 | 拒绝：penetration_regression:2 |
| closed_21_25mm | 0.511459 | 14.3107 | 0.560686 | 0.044228 | 0.438339 | 拒绝：insufficient_improvement |

12.5 mm 候选减少图像误差，但 episode 2 最大穿透从 3.886 mm 增加到 6.375 mm，故拒绝。21.25 mm 候选未改善总体误差，也拒绝。没有为接受候选放宽 gate。

保留版本的最差窗口为 episode 0，第 94–123 帧（3.133–4.133 秒，结束帧排他），右侧相机。它提示相机投影/可见轮廓偏差，不能仅凭该图像残差推断质量或摩擦。

四组控制对照另见 `reports/pickup_refinement/control_ablation.json`：原种子初态配合 12.5 mm 闭合坐标能使 episode 0 目标抬升约 0.244 m，而保持动作对照不能；偏移的绝对框初态不能。这是动作因果性及配准问题的证据，不等同于十段任务成功。

## 对照视频与可复现产物

以下路径均相对于本远程仓库；全部文件保留在 dodo：

- `reports/pickup_refinement/final_comparison/real_blender_mujoco.mp4`：episode 0 全部 300 帧，30 fps，960×720。上中下分别真机、Blender、MuJoCo；左中右分别 front、left、right。
- `reports/pickup_refinement/final_comparison/scene.blend`：导入共享参数后的 Blender 初始帧场景；逐帧动画来源是下述 rollout 状态缓存，不是恢复原始关键帧动画。
- `reports/pickup_refinement/final_comparison/contact_sheet.jpg`：首帧、中间帧、末帧的九视图检查图；Blender 和 MuJoCo 使用完全相同的 link/相机状态。真实视频仍显示待优化的状态差异。
- `runs/pickup_refinement_v1/evaluations/baseline/episode_XXXXXX/`：十段各自的逐帧状态、指标和真机/MuJoCo 对照视频。
- `runs/pickup_refinement_v1/revisions/2ef0b1c5c59ca8e7a005090cd8870eca34e7c26c43b404e18b97bf4b48ba07ce/link_catalog.json`：全部有效 link 几何、材质、惯性、关节和碰撞参数。
- `runs/pickup_refinement_v1/requests/`：最差片段请求、当前会话建议、两个候选 gate 和下一步诊断。
- `reports/pickup_refinement/results.json` 与 `verification.json`：机器可读结果与独立校验。

重新输出该视频：

```bash
cd /home/user/gkj/astra_modeling_agent
MUJOCO_GL=egl /home/user/chenfu/.venv_data_collect_py312/bin/python \
  -m scripts.render_refinement_comparison \
  --run runs/pickup_refinement_v1 --episode 0 \
  --blender .runtime/blender-4.5.3-linux-x64/blender \
  --output reports/pickup_refinement/comparison_new
```

Blender 本轮 Cycles 使用低采样快速验证，存在噪声；未把这段压缩对照视频用作像素评分。默认全量 gate 尚未改成 Blender 渲染。

## 验证与限制

pytest：77 passed、3 skipped；跳过项为系统 Python 没有 PyAV、未安装 Codex CLI、Linux 上的 Windows job 测试。真实数据的 PyAV 解码在现有 Python 环境中已另行全量执行。

独立审计重建了全部 3054 帧、29 个 link 的姿态，缓存位置误差为 0，四元数点积误差约 2e-15；确认静态初态恢复、动作具有因果影响、非法控制不推进仿真、所有输入与观测哈希未变。300 帧三行视频也完成帧数验证。通过这些校验不等于真实任务成功。

当前限制：action 是下一帧关节反馈代理；相机和不可见物体姿态仍依赖种子先验；只提供两类可见表面的弱 mask；尚无全物体逐帧实测 6D pose；碰撞沿用原资产的夹爪/附件范围。几何替换、材质和物理标量可 patch，但自动 link 拆分、UV 重绘与相机 patch 类型尚未实现。

## 下一条会话请求

`request_000003/diagnosis.json` 已记录当前会话诊断：优先检查右侧腕部相机外参与投影，再判断是否需要修改试管架顶板/导轨厚度；物理方向可测试 12.5 mm 闭合配合较低力上限，但该建议尚未运行。几何变化必须同时处理视觉与碰撞并再过全集 gate，不能用每段初态吸收共享相机误差。

```bash
cd /home/user/gkj/astra_modeling_agent
/home/user/chenfu/.venv_data_collect_py312/bin/python \
  -m modeling_agent.refinement next-request --run runs/pickup_refinement_v1
```

读取、提交与中断恢复的完整用法见 `docs/pickup_refinement.md`。停止当前会话后，文件队列不会自行唤醒桌面会话。未执行 Git commit 或 push。
