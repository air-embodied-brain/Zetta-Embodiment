# V01 成功率 28% 与 22% 的审计

审计日期：2026-09-21。工作仓库：`/opt/external/astra_modeling_agent`。

原始 28% 确实来自 100 条审计记录中的 28 次成功，不是汇总算错。两次复测均为 22/100，且 100 条完整策略动作和物理轨迹逐元素一致。未发现被测场景、机器人控制、成功判据或固定种子改变。已确认最早分歧发生在 episode 3、6 的初始渲染图像；当时负责这两个 episode 的 GPU 7 正持续报告图形引擎错误。不能把原始 28% 当成已经稳定复现的改进。

## 逐项检查

| 项目 | 结果 |
|---|---|
| 100 个 episode/seed 组合 | 三次完整且唯一，同一批种子 |
| frozen protocol | 三次 JSON 完全相同，包括控制规则、512 步上限、成功判据 |
| 283 个几何/纹理资产文件 | 逐文件 SHA256 一致 |
| episodes 下 31 个文件 | 逐文件一致 |
| 场景目录 290 个文件 | 逐文件一致，包含上述资产 |
| 源包运行配置和加载/执行代码 | 一致 |
| 10 个留存的编译模型 | SHA256 全部一致；诊断恢复的模型再次校验 |
| 准备后的 scene.xml、task.yaml、mapping.json、reset_state.npz | 10 个 episode 全部一致 |
| 100 条初始 qpos/qvel/ctrl/time | 全部精确一致 |
| 权重配置、权重索引、策略配置哈希 | 三次记录一致；未保存原始全量权重分片哈希，不能据此声称完成了跨时点全权重字节校验 |
| 当前运行时文件与 data4 参考代码 | 20 个受检文件中仅批量调度脚本不同；差异为 EGL 选择物理 GPU 的既有补丁，在原始 V01 启动前已存在，三次记录该脚本的哈希相同 |

V10 导出的源包与 V01 并非整个 ZIP 字节相同：除展示视频外，337 个文件相同；V01 多两个校验脚本 `verify.py`、`verify_scene_bundle.py`；`manifest.json` 对应反映这两项及 `videos/episode_000006.mp4` 的哈希变化。该展示视频没有被 rollout 评测器作为策略输入读取。被测场景参数和资产没有因此变化。V10 准备目录的 metadata 仅来源路径不同；最近一次复测直接使用原始 V01 的源目录。

## 28% 的具体来源

| Episode | 原始 V01 | V10 复测 | 本次 V01 复测 |
|---|---:|---:|---:|
| 3 | 4/10 | 0/10 | 0/10 |
| 6 | 3/10 | 1/10 | 1/10 |
| 其余 8 个合计 | 21/80 | 21/80 | 21/80 |
| 总计 | 28/100 | 22/100 | 22/100 |

共有 8 条成功/失败翻转：7 条由成功变失败，1 条由失败变成功，净减少 6 条。全部位于 episode 3、6。它们的首条 raw action 已经不同，物理状态从执行第一个动作后开始不同。原始与复测其余 80 条的完整动作、轨迹和最终评价均一致。

原始运行在服务器中断前已完成 98 条，其中 28 条成功。中断后仅恢复了缺少终止审计的 episode 8、9 的 seed 738428；两条都失败。没有通过重复已完成的失败样本抬高 SR。

更明确的异常是：每个 episode 的 10 条运行在初始完整物理状态（qpos/qvel/ctrl/time）上完全一致，但原始 episode 3、6 分别产生 10 套不同的初始图像。其余 8 个 episode，以及重启后的两次复测，每个 episode 都只有一套固定初始图像。原始结果因此混入了未控制的渲染变化，不能简单解释为同一确定性实验的随机成功率波动。

## 渲染、策略、物理的独立核验

1. 在当前 GPU 1、2、4、7 上分别恢复原始编译模型，测试 episode 0、3、6，共 12 组渲染。所有三视角图像逐像素匹配当前 22% 的输入，且同一环境重复 reset 一致。episode 3、6 的旧图像无法在当前标准设置下重现。
2. 将保存的原始 28% 图像和当前 22% 图像，分别连同保存的初始 robot state 和 seed 送给当前四个策略服务。覆盖 episode 3、6，seed 547339、845876，共 32 次查询；32 次首个 32-action chunk 与各自历史输出完全一致，最大误差 0。
3. 对出现结果翻转的 seed 845876，将 episode 3、6 的旧/新动作序列分别交给当前 MuJoCo 求解器，完成 4 条物理对照。没有强制回写物体位姿，也没有重新评估策略。每一步 qpos、qvel、ctrl、time 全部精确一致，终止步数、成功/失败和完整最终评价字段也一致。
4. 在独立诊断模型副本上测试 0、2、8、16 的抗锯齿采样数，均未复现旧输入；没有把任何采样设置修改写回正式场景。

这些实验确认：同样图像产生同样的首个策略输出，同样动作产生同样的物理轨迹。已观察到的首个变化点是渲染输入，不能归因于场景物理参数或成功判据改变。

## 时间线与 GPU 证据

时间均为北京时间：

- 9 月 20 日 16:36：EGL 物理 GPU 映射补丁已写入；早于原始 V01。
- 9 月 20 日 17:21：原始 V01 开始。
- 17:21:42–17:47:43：GPU 7 先后执行 episode 3、6。
- 在上述两个 episode 的运行时间内，GPU 7 的 PCI 地址 `0000:d7:00` 记录了 508 条 Xid 31，日志明确包含 `ENGINE GRAPHICS` 和 MMU fault。当日该卡共 1123 条 Xid 31，之前另有 76 条 Xid 109。
- 9 月 21 日 09:55:49：H20 重启。
- 9 月 21 日 11:21、14:25：两次得到 22% 的完整复测开始。

NVIDIA 将 Xid 31 定义为 GPU memory page fault，Xid 109 定义为 context-switch timeout。这些代码本身不唯一定位软件、驱动或硬件根因。[NVIDIA 官方 Xid 说明](https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html)

当前渲染指纹为 NVIDIA H20、OpenGL 4.6.0 NVIDIA 590.48.01、MuJoCo 3.8.1、4 个 offscreen samples。旧运行没有保存完整 GL 上下文/驱动运行指纹，无法事后完全复原其状态。GPU 7 图形异常是与现有证据一致的主要解释，尚不能证明某个具体驱动缺陷或硬件故障就是像素差异的唯一原因。

此前 `input_identity.json` 中的 `same_policy_processes` 仅证明最近两次、重启后的运行使用同一批服务进程，不能证明它们与 9 月 20 日使用同一进程。

## 应如何使用这几个数字

- 当前固定的 10 个场景 × 10 个种子下，22% 可精确重复。
- 两次完全相同的确定性轨迹不是两批独立统计样本，不能合并宣称 200 次独立实验的泛化成功率。
- 保留原始 28% 记录，并标注其在 GPU 图形错误期间采集，暂不将其作为可重复的最佳结果。
- 后续正式评测应保存每个 worker 的 GPU UUID、boot ID、GL/驱动指纹、实际模型及运行时代码哈希，并在首帧哈希发生变化或评测 GPU 出现 Xid 时中止可比性认定。
- 本次没有修改正式场景或重算覆盖三次原始 SR，也没有重新启用定时任务。

## 证据与复现

远程证据目录：

`/opt/external/astra_modeling_agent/reports/v01_sr_audit_20260921/`

其中包含 `audit.json`（逐样本动作和轨迹对比）、`evidence_summary.json`、四张 GPU 的渲染核验、32 次保存图像的策略查询、四条物理诊断记录、图像差分、当天内核日志和精简错误时间线。历史视频、动作和审计仍在原来的 `runs/vla/` 目录。

![episode 3：原始、复测和放大 8 倍的像素差分](images/v01_initial_render_difference.jpg)

诊断脚本在工作仓库的 `scripts/audit_policy_repeatability.py`、`scripts/probe_policy_rendering.py`。以下命令均在工作仓库内运行，所有输出必须在该仓库内：

```bash
.venv/bin/python scripts/audit_policy_repeatability.py --output reports/your_audit
.venv/bin/python scripts/probe_policy_rendering.py --mode prepare --output reports/your_audit
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 \
  .venv/bin/python scripts/probe_policy_rendering.py --mode render --gpu 1 --output reports/your_audit
.venv/bin/python scripts/probe_policy_rendering.py --mode policy --seed 845876 --output reports/your_audit
.venv/bin/python scripts/probe_policy_rendering.py --mode physics --episodes 3 \
  --versions v01_task_weighted --seeds 845876 --tag ep3_original --output reports/your_audit
```

策略查询需要项目的四个策略服务已运行。prepare 将从留存归档中校验并恢复临时模型副本；诊断后可移除目标报告目录内的 `working_inputs/`，留存报告和图像。
