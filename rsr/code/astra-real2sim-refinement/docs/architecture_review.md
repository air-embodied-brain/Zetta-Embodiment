# 架构与运行流程核查

核查日期：2026-09-16（Asia/Shanghai）。
远程仓库：`/home/user/gkj/astra_modeling_agent`。
上游：`git@github.com:crabxiexy/astra_modeling_agent.git`。
基准：`main`，`b5ba4fa914744b65974177cc4163d3f85483b204`，版本 0.2.0。
本次只增加分析文档，不修改现有实现，不调用付费模型，不运行完整建模任务。

## 1. 结论

这是围绕 Codex CLI 的可恢复串行建模任务执行框架，附有 Blender → MuJoCo 迁移工具。
调度器管理任务、预算、日志与验收；实际读取数据、编写 Blender 建模程序、标定和建模由单个 Codex 执行进程完成。
仓库没有固定 GPT-6 模型，默认继承执行机器的 Codex 配置；也没有现成的 supervisor/link-agent、多 episode 共享场景优化器或视觉—物理损失驱动的 refinement 循环。

“有 physics 提示词要求”“文件和数值检查通过”“动作后果与真机一致”是三个不同层次，当前代码没有把它们等同。
核心验收器在未配置独立 validator 时主要校验文件、JSON 和模型自报 checks。
物理迁移验证器明确输出 `task_success_certified: false`。

## 2. 代码地图

| 模块 | 当前职责 | 关键位置 |
| --- | --- | --- |
| CLI / 配置 | init、doctor、run、status、stop；路径解析、字段和输入/输出隔离 | `modeling_agent/cli.py:65`；`config.py:113` |
| 调度 | 固定顺序执行任务、预算、恢复、停止和失败重试 | `scheduler.py:30`、`:112` |
| 持久化 | 冻结 manifest、原子 state、事件日志、运行目录文件锁 | `storage.py:30`、`:76` |
| 执行器 | 生成提示词；启动 Codex 子进程或显式 Mock | `executors.py:24`、`:42` |
| 进程管理 | 心跳、超时、取消和进程树清理；Windows Job 适配 | `process.py:61`；`windows_job.py` |
| 结果验收 | 校验 JSON、非空产物与 SHA256、模型 checks，可选外部 validator | `validation.py:27` |
| 环境检查 | 检测 CLI、认证状态和输入存在性，不发送模型请求 | `doctor.py:41` |
| 建模工作流 | 描述如何检查数据、建模、物理验证和导出 | `prompts/modeling.md` |
| 视频拼接 | 保留时间信息，检查帧数，标记缺失画面 | `media.py` |
| MuJoCo 迁移 | 顺序规划并执行导出、构建、仿真、渲染、验证命令 | `migration.py:52` |
| MuJoCo 物理模型 | 五个任务的专用适配器；自由刚体、URDF 机器人和控制目标 | `scripts/build_mujoco_physics.py` |

源码路径以上述基准提交为准。现有 README、架构文档与实际代码基本一致。

## 3. 从输入到输出

```mermaid
flowchart TD
    C["JSON 配置：一个 task 对应一个 episode"] --> P["校验配置与执行环境"]
    P --> L["run_root 锁 / manifest / state"]
    L --> T["逐个 task；为每次 attempt 建立独立日志"]
    T --> E["新 Codex CLI 进程"]
    E --> B["读取视频和状态 / 编写脚本 / Blender 建模"]
    B --> A["scene.blend / 三路 real 与 sim 视频 / 参数与报告"]
    A --> V["结果契约 + 模型 checks + 可选独立 validator"]
    V -->|接受| N["标记 succeeded，处理下一 task"]
    V -->|失败且有预算| T
    A --> M["可选 MuJoCo 迁移"]
    M --> R["位姿 replay"]
    M --> D["接触驱动的 rigid dynamics"]
```

1. `load_config` 将配置里的路径相对配置文件解析；Task 当前只有 id、input_dir、episode、instruction。
2. `run` 先做环境检查，再进入 Scheduler。一个 run_root 同时只能有一个调度器。
3. 首次运行保存配置、prompt、结果 schema 的 manifest。相同目录恢复时要求 manifest 不变。
4. 每个 task 有稳定 workspace 和逐次 attempt 目录。prompt 注入输入路径、episode、产物要求和上次错误。
5. `CodexExecutor.command` 调用 `codex -a never exec --json --sandbox ... --cd ... --output-schema ... --output-last-message ... -`。
6. 单个执行进程自行组织建模工具。提示词要求从真实视频检查起，遵循原始帧率和长度，用同一物理缓存渲染三视角。
7. 返回结构化 result 后执行验收。默认最多三次尝试；中断也计入预算。再次运行跳过已成功项，失败/blocked 需显式追加预算。
8. 恢复依赖 `checkpoint.md` 与磁盘产物，不是恢复上一轮模型对话。
9. `external_assignments.json` 只是跳过手工分配任务的登记，不具备远程任务执行和结果回收能力。
10. MuJoCo driver 独立于 scheduler；迁移不会自动把结果反馈给 Codex 再建模。

典型运行记录：

```text
runs/<queue>/
  manifest.json
  state.json
  events.jsonl
  summary.md
  tasks/<task>/
    workspace/checkpoint.md
    workspace/artifacts/
    attempts/0001/
      prompt.md
      command.json
      provider.json
      result-schema.json
      codex.events.jsonl
      stderr.log
      result.json
      execution.json
      validation.json
```

## 4. MuJoCo 的两个分支

### 4.1 位姿 replay

`export_blender_mujoco.py` 导出 mesh、相机和逐帧 transforms。
`replay_mujoco.py:32` 把 transforms 写入 mocap，调用 `mj_forward` 渲染。
用途是验证动画/外观迁移；这一分支不能评价新动作的物理后果。

### 4.2 --physics

命令链为：

```text
export_blender_mujoco.py
→ extract_blender_physics.py
→ build_mujoco_physics.py
→ simulate_mujoco_physics.py
→ render_mujoco_physics.py
→ verify_mujoco_physics.py
```

- 提取隐藏 collision mesh、层级、属性和 source_poses。
- 根据任务专用参数文件与对象命名装配 MJCF；操作物体使用 freejoint。
- 从 Blender 机器人 link 序列反解关节参考值（特殊任务读取原有轨迹），生成 `controls.npz`。
- position actuator 有有限力/力矩，控制目标进行插值；物体在初始化后通过 `mj_step` 求解。
- 默认时间步 1/960 秒，机器人重力补偿；手指力上限 4 N，机械臂关节上限受 URDF/100 Nm 约束。
- 初始有 0.25 秒 settling；其偏移被记录，后续做真实初态比较时必须显式考虑。
- 仿真保存 `dynamics.npz`、物体位姿、接触与数值诊断，再由 MuJoCo renderer 生成三视角和九宫格对照。
- 当前不是“MuJoCo 求解后回 Blender 重渲染”：九宫格中的 Blender 行读取已有 sim_rgb 视频。

### 4.3 必须保留的边界

| 边界 | 代码依据与影响 |
| --- | --- |
| 五个专用任务适配器 | PickUpTestTube、PlaceBeaker、PourWater、PrepareSaltSolution、Titration；依赖特定对象名与参数文件，不能直接接任意新 blend |
| 控制目标来自参考运动 | 多数任务从 source_poses 恢复目标；不代表已还原原始控制器 command |
| 物理参数含固定经验值 | 增益、阻尼、接触软化和部分摩擦固定在 builder 内；不是自动系统辨识 |
| 碰撞范围有限 | 上臂环境碰撞与机器人自碰撞被排除；未明确声明动态的装饰/夹具保持固定 |
| 材质有损迁移 | material_record 近似节点输入；save_obj 写顶点/法线但没有 UV；传输/折射被近似为透明度 |
| 无流体 | 液体/盐粒代理部分被排除；不能验证倒水量、溶解或滴定化学过程 |
| 验证不等于任务成功 | 检查自由体、力限、重力、有限状态、缓存重积分和视频完整性；缺少真实轨迹误差、SAM mask 指标和跨 episode gate |

因此未来 geometry/texture/physics refinement 需要补充统一场景契约、通用编译器、物理状态到 Blender 的桥，以及独立的真实数据比较器。

## 5. dodo 上的实际核查

- 通过专用 SSH key 拉取，完整工作树约 15 MB；使用 depth=1 的浅克隆，历史未完整拉取。当前跟踪文件含实际 MP4/Parquet，不是 LFS 指针。
- 下载前可用空间约 6.2 GB；使用最多 1 GiB / 可用量 25% 的下载监测预算。未安装额外大依赖。
- 系统 Python 3.12 已有 psutil、pytest、numpy、cv2；当前检查的 PATH 没有 Codex 和 Blender，系统 Python 没有 MuJoCo。其他未检查的环境不据此判定。
- 两张 RTX 4090 可见；本次未占用其运行建模任务。
- `python3 -m pytest -q -rs -p no:cacheprovider --basetemp <repo>/.analysis_tmp/pytest`：64 passed，3 skipped。
- 跳过原因：PyAV 缺失导致媒体测试模块跳过、Codex CLI 不在 PATH、Windows Job 测试不适用于 Linux。
- 初次 pytest 因我未先创建临时目录的父目录而报 fixture 错误；创建父目录后同套测试通过，未更改源码。
- demo doctor 和 pickup dry-run 通过。MuJoCo physics 命令规划通过；未安装包时需设置 `PYTHONPATH=<repo>` 运行 scripts 入口，正式使用应安装项目。
- pickup doctor 如实返回未就绪：Codex executable not found。
- 借用已有 `/home/user/chenfu/.venv_data_collect_py312/bin/python` 执行 sample verifier：完整 300 行、3×300 个解码帧和时间戳通过，并与原始 PickUpTestTube episode 0 逐值/逐像素一致。
- 原始数据只读，未调用大模型，未声称 Blender/MuJoCo 真正端到端运行通过。测试临时文件在交付前清理。

## 6. 现有数据对后续方法的约束

服务器原始说明 `/home/user/chenfu/data/lerobot/readme.md` 明确：
`state[t]` 是测量关节反馈；`action[t] = state[t+1]` 是行为克隆用代理，不是实际下发 command。
数据为 30 fps、三路 320×240 RGB、14D 双臂状态/动作；部分任务把不活跃的一侧置零，不能将其当作该机械臂的实测零位。
同任务的不同 episode 也不自动保证物体实例、相机标定和液体载荷相同，应先分组和注册。

可先在测得的机器人运动条件下做接触/物体模型 refinement。
端到端动力学辨识和新动作沙盒验证还需要真实指令、控制频率、夹爪映射及额外辨识/测试数据。
具体扩展方案见 [multi_rollout_refinement_plan.md](multi_rollout_refinement_plan.md)。
