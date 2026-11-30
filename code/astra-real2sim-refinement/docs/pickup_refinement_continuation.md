# PickUpTestTube：执行此前未执行的建议

工作路径：`/home/user/gkj/astra_modeling_agent`。本轮继续执行已有权限覆盖的候选，而不是停在 diagnosis.json。

## 继续执行的范围

1. 对 episode 2 进行求解器子步接触追踪，并测试 12.5 mm 闭合、force_scale=0.5（夹爪上限 4 N 降至 2 N）。
2. 实现共享相机 patch；用偶数 episode 的早期可见架子边界拟合右腕相机，奇数 episode 边界做辅助验证，再进行十段全量 gate。
3. 生成顶板 9 mm 和 11 mm 两个候选；保留孔位置、孔布局、板中面，并同时修改视觉网格和全部 216 个对应碰撞凸块；逐个执行全量 gate。

新增代码：`modeling_agent/refinement/camera.py`，以及 `scripts/diagnose_pickup_contacts.py`、`scripts/fit_pickup_camera.py`、`scripts/build_pickup_geometry_candidate.py`。相机参数进入 scene revision，保存 camera_fovy 到 rollout，Blender 同步相同垂直视场角。

## 当前会话负责的判断

降力实验的 episode 2 子步追踪显示，先前最大穿透对应架子后方底座与另一根试管，并非直接夹爪—目标接触。该接触的记录位置远离实际物体、法向力为 0，需要继续核查接触几何/数值返回的可靠性；不能将其简单解释成夹爪真实压入 6.375 mm。旧 gate 原样保留，本轮并未通过删掉该接触放宽检查。

半力候选已经通过旧协议的十段 gate：平均损失 0.5111928401 → 0.5097344071，episode 0 目标最高抬升 0.243721 m；大部分其他 episode 尚未复现抓取。这是一个局部改善，不是全部真实任务成功。

相机拟合仅用未被图像边缘截断的弱标签边界。辅助验证边界 RMSE 19.8963 → 6.9769 像素，拟合参数包含约 +15.52/-20.00/-0.04 mm 的 link 局部平移增量、局部旋转分量约 -5/+2.06/-1.25 度、fovy 53.0784 → 58.0784 度。部分参数触及界限，不能把该结果视为精确测量得到的相机标定；完整 gate 决定是否采纳。

## 协议升级与恢复

`runs/pickup_refinement_v1/protocol_source/modeling_agent` 留存升级前代码。新运行 `runs/pickup_refinement_v2` 原样复制冻结观测和初态、保留所有源输入哈希，重新计算新基线。

升级审计位于 `reports/pickup_refinement/continuation/upgrade_verification.json`：全部物理状态数组逐位一致；RGB 渲染统计存在微小重复运行差异，平均损失差约 3.3e-10，远小于 0.0002 的采纳阈值。该差异已记录，不宣称像素逐位一致。

```bash
cd /home/user/gkj/astra_modeling_agent
RP=/home/user/chenfu/.venv_data_collect_py312/bin/python
"$RP" -m modeling_agent.refinement status --run runs/pickup_refinement_v2
"$RP" -m modeling_agent.refinement next-request --run runs/pickup_refinement_v2
```

相机提案格式示例（数值需使用实际提案，以下仅说明字段）：

```json
{
  "target": "camera:right_cam",
  "changes": {
    "position": [0.0593576457, -0.0233716152, 0.1148990637],
    "quaternion_wxyz": [0.6588423585, 0.3650121594, -0.3486890527, -0.5577712924],
    "fovy": 58.0783599009
  }
}
```

相机父 link 不允许通过 patch 修改；四元数须归一化，位置、视场角须有限且在范围内。所有候选仍须提供 request_id、base_revision、证据和假设。

83 项测试通过，3 项环境相关测试跳过。最终候选决策、审计和视频路径在本文件末尾记录。

## 最终运行结果

| 候选 | 平均损失 | PSNR / dB | SSIM | 决策 |
| --- | ---: | ---: | ---: | --- |
| lower_force | 0.509734 | 14.2915 | 0.560207 | 接受 |
| right_camera | 0.481120 | 15.2209 | 0.568303 | 接受 |
| plate_9mm | 0.483182 | 15.2197 | 0.568366 | 拒绝：insufficient_improvement |
| plate_11mm | 0.479638 | 15.2234 | 0.568325 | 接受 |

保留 revision：`a1b59915668a202f5ae3a8be5275b23a2fe301d69a67abe63611ed8c32badd3e`。最终标签/架子平均 IoU 分别为 0.053942 / 0.512818。

此前未执行的三类建议均已实际测试；最终保留 12.5 mm 闭合+2 N 力上限、共享右腕相机修正、11 mm 顶板。9 mm 顶板因图像误差增加被拒绝。
episode 0 目标最高抬升 0.243621 m，但多数其他 episode 尚未抓起目标；最大抬升不等于抓取保持或任务成功。

产物（均在远程仓库内）：
- `reports/pickup_refinement/continuation/results.json`：全部候选与最终数值。
- `reports/pickup_refinement/continuation/verification.json`：3054 帧全部 link、相机与 FOV 审计。
- `reports/pickup_refinement/continuation/final_comparison/real_blender_mujoco.mp4`：300 帧真机/Blender/MuJoCo 对照视频。
- 同目录 `scene.blend`、`contact_sheet.jpg`、`manifest.json` 和 `bridge_verification.json`。Blender 文件内的相机与初态缓存匹配，顶板实测局部厚度约 0.0110000074 m。
- `assets/pickup_refinement_candidates`：两组视觉与碰撞网格、哈希清单。
- `runs/pickup_refinement_v2/revisions/<revision>/link_catalog.json`：有效 link 与相机参数。

当前仍是开发集 refinement，未宣称独立测试集泛化。未 commit/push，未新增模型 API 或 Codex CLI 调用，未向真机发送动作。
