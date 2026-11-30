# 多 rollout 的 link refinement 设计草案

日期：2026-09-16。基于 `b5ba4fa914744b65974177cc4163d3f85483b204` 的代码核查。
状态：设计草案，尚未实现。代码现状见 [architecture_review.md](architecture_review.md)。

## 1. 目标与建模单位

输入：同一任务、可注册到同一固定世界坐标系的一组 episode，包含视频、时间戳、机器人状态，尽可能提供真实 command、相机标定、物体初态和可选 3D。
输出：一个可复用、可版本化的场景模型；每个 episode 只改变被允许的初始状态、相机观测条件和控制输入。
同任务不一定是同场景：先确定实例对应、布局、载荷、相机是否改变，再合并数据。不能把每个 episode 都独立生成的 scene.blend 误当成共享模型。

几何、纹理/材质、质量/惯性等长期属性归共享场景；初始位姿归 episode。
同类实例可以继承模板，但质量、装液量、磨损等保留实例或 episode 覆盖值并记录依据。
新增或拆分 link 必须保持稳定 ID 与旧版本映射，不能仅靠 Blender 对象名对应。

## 2. 共享场景契约应先于多 agent

建议新增可审计的 scene specification，统一编译到 Blender 与 MuJoCo：

| 层级 | 拥有的数据 |
| --- | --- |
| scene | SI 单位、固定世界坐标、重力、时间步、solver、全局光照/色彩约定 |
| class template | 类别公共几何程序、材质先验、允许共享的参数及分布 |
| instance/link | stable id、parent/joint、geometry program、visual mesh、collision geometry、材质纹理、质量/质心/惯性 |
| interaction edge | 接触材料对、支撑/连接关系、碰撞策略；不能完全拆到单个 link |
| robot/controller | URDF 映射、关节与夹爪编码、控制类型/频率/延迟、增益和力限 |
| episode | 数据路由、相机、时间对齐、初始状态、输入语义、观测置信度 |
| revision | parent hash、变更集、作用域、数据 split、验证报告、软件/求解配置版本 |

几何不限定为几个预设半径/高度参数。允许 agent 改写建模程序、布尔操作、网格拓扑、部件分解和表示。
编译器执行统一检查：尺度、坐标、体积、惯性正定、碰撞空腔是否保留、薄壁分辨率、部件映射和资源预算。
视觉与碰撞模型可以采用不同表示，但接触关键区域必须检查两者差异。
几何变更后重新校验质量/密度/惯性之间的物理一致性，不能让旧惯性无意沿用。

## 3. 角色与权限

- Supervisor：维护共享场景版本；选择失败簇/代表片段；比较因果假设；提出受限任务；决定接受、拒绝和传播。
- Link worker：长期维护该 link 的证据和程序；根据指定问题提出 geometry/texture/physics patch，而不是直接覆写全局场景。
- Contact/controller worker：处理摩擦材料对、夹爪和接触几何，以及控制映射、延迟和增益等耦合问题。
- Class owner：提出同类实例参数共享方案，保留实例残差；共享必须再次验证所有受影响实例。
- Deterministic evaluator：只读取候选版本和冻结数据，运行 solver、渲染和计算指标；无权改变阈值、数据或候选模型。

第一版先用串行、持久化 worker workspace 实现角色分工。
“一个 link 一个 agent”不意味着每个 link 各自拥有互不协调的物理 solver。
一个相互接触的系统应在统一求解状态下计算；未来更换 solver 属于场景级迁移，必须整体回归。

当前 modeling prompt 禁止 worker 再派生 agent。新 supervisor 应在宿主层调用有明确角色和作用域的 executor；不要靠子 agent 自行递归分派。
保留现有通用进程管理与日志能力，同时为 refinement 新建调度循环。

## 4. 每轮流程

```mermaid
flowchart TD
    E["同任务多 rollout / 注册与观测缓存"] --> S["共享场景 revision"]
    S --> X["逐 episode 初态 reset + 输入机器人控制"]
    X --> P["统一物理 solver 自由推演"]
    P --> R["状态桥 → Blender RGB / mask / depth"]
    R --> L["真实-仿真指标：逐 link / 接触 / 片段"]
    L --> M["失败聚类：medoid + 严重/稀有样本"]
    M --> D["supervisor 诊断 / 敏感度探测"]
    D --> W["指定 worker 提交候选 patch"]
    W --> V["编译检查 → 局部测试 → 全开发集 gate"]
    V -->|拒绝| D
    V -->|接受| S
    V --> C["同类传播提案"]
    C --> V
```

1. 注册世界坐标和跨 episode 实例身份；提取三视角 mask、置信度、可选 pose/depth、动作阶段和接触候选。
2. 初始化共享模型。通过静态/未接触片段先约束相机、尺度、时间偏移和初态，减少误差混淆。
3. 对每个 episode 从真实初态开始求解。物体未来 pose 只作为监督，不逐帧写入求解器。
4. 保存求解状态，再由 Blender 渲染，不能用旧 Blender 动画替代 MuJoCo rollout 的结果。
5. 计算逐 link、视角和阶段的残差；记录失配首次出现时间、接触事件、控制误差与置信度。
6. 聚类失败签名，每簇取 medoid，同时保留严重失败、稀有接触和高不确定性样本。
7. Supervisor 根据证据提出多个原因假设，用单参数扰动或局部数值拟合区分几何、相机、摩擦与控制因素。
8. Worker 在候选副本中修改，输出结构化 patch、依据、预期影响、涉及 link/edge、验证命令和不确定性。
9. 先低成本验证，再在完整开发 episode 集上验证；合格后原子更新 accepted revision。
10. 同类传播作为新的候选修改，执行同样 gate，失败则保留实例差异。

数值拟合应承担连续参数搜索；agent 主要负责选择参数、范围、结构变更和实验。
任何候选不得改变当前回合的评价标准、掩膜真值或待比较动作。

## 5. 物理与渲染分离

新增 `rollout.npz` 或等价结构，包含稳定 link id、时间戳、世界位姿、qpos/qvel、实际执行控制与接触事件。
Blender 渲染端只读取求解后的 link 位姿，绑定对应 visual asset；同时输出实例/部件 ID mask、深度和 RGB。
高保真 PBR、玻璃与纹理留在 Blender，不受当前 MuJoCo 材质近似限制。
collision 仍由通用 MuJoCo 编译器负责，禁止为了改善外观而静默改变碰撞体或物理状态。

相机有两种明确标注的评价模式：
- 诊断模式可锁定参考相机，便于隔离物体模型误差。
- 部署模式的腕部相机由仿真机器人 FK 决定，不能偷用未来真实腕部位姿。

应从编译/渲染契约中消除任务名和对象名的硬编码。
旧五个任务 adapter 可以作为导入 legacy scene 的入口，不继续扩展成大量 if/else。

## 6. Loss、gate 和数据划分

建议损失由置信度加权并按尺度归一化：

```text
L = w_mask * mask_loss
  + w_pose * pose_or_depth_loss
  + w_rgb * photometric_loss
  + w_event * contact_and_task_event_loss
  + w_robot * robot_tracking_loss
  + w_prior * parameter_and_complexity_regularization
```

- mask：优先考虑可见实例 IoU 与边界误差；区分遮挡、可见/完整物体 mask、透明容器及 SAM 错分，不能将所有 mask 当成同等可信真值。
- geometry：静态多视角/深度/轮廓约束；接触点、孔洞、薄壁和夹持面单独检查。
- physics：物体平移/旋转、速度、滑移、抬升、倾倒、接触时刻、任务结果；避免只优化最后一帧。
- texture：优先在已对齐的固定状态下比较 RGB/SSIM 等，再回到自由物理 rollout 检查整体效果。相机曝光和光照不应无界补偿纹理错误。
- 非观测或对称方向的状态不能伪装成高精度真值，应采用适当的不确定性或对称等价误差。

gate 不仅比较加权总分：
1. 结构/数值硬约束通过：可编译、正质量/有效惯性、有限状态、碰撞和力限检查。
2. 目标开发集指标改善，且其他 episode/link 的关键指标没有超容差退化。
3. 新增严重失败、接触异常或任意 episode 初态作弊直接拒绝。
4. 记录整个候选版本、参数、输入摘要、随机种子及 solver 配置，保证可重现和回滚。

数据应预先分为 fit、development gate 和最终 frozen test。
Supervisor 可以反复看 fit/development，但最终 test 只在冻结版本上评价，不能当作每轮调参反馈。
同一视频切出的高度相关子段不能随机分散到训练和测试来夸大泛化。
测试至少包含未拟合的动作/初态，避免只证明历史轨迹重放。

## 7. 可辨识性与当前数据的限制

目前 LeRobot `action[t]=state[t+1]`，没有真实 controller command。
第一阶段应明确命名为 reference-motion-conditioned object identification：
机器人参考运动已知，验证在该运动条件下物体接触与动力学是否接近观测。
端到端 controller/latency/force 辨识需要补采真实 command、反馈、时间和夹爪控制信息。
单侧置零数据是缺失/掩码语义，不能作为未参与机械臂的实际零姿态；有必要时从 raw 恢复。

静态 RGB 无法唯一确定质量/摩擦；即使多段相似准静态动作也可能不能分离所有参数。
保留先验、可辨识参数子集和不确定性。对于无法区分的假设，应设计额外推、滑、抬升等辨识动作，而不是让 agent 给出虚假的唯一参数。
第一版从 PickUpTestTube 或 PlaceBeaker 这样的刚体任务开始；PourWater 等若评价液体结果，需额外流体状态与求解能力。

## 8. 推荐代码改造边界

以下均为待新增/重构，而非已有实现：

| 建议模块 | 与当前代码衔接 |
| --- | --- |
| `scene_spec.py` / `schemas/scene.json` | 提供 stable id、资产程序、物理/视觉/关系统一契约 |
| `datasets/lerobot.py` | 将单 episode 输入扩展为 episode 集合；支持真实分片路由与语义记录 |
| `refinement.py` | 独立迭代控制器；复用 process/storage，不绕过旧 manifest 不变约束 |
| `workers.py` / `prompts/link_refinement.md` | 有作用域的 worker context、证据与 patch schema |
| `compilers/blender.py` / `compilers/mujoco.py` | 编译同一 scene revision，逐步替换 task-specific builder |
| `rollout.py` | reset/step/snapshot；接受 episode 输入和候选动作，复用已有求解与接触记录 |
| `render_bridge.py` | 将 solver 输出绑定到 Blender，保留 PBR 与相机约定 |
| `metrics.py` / `diagnosis.py` | mask/状态/事件残差、置信度、失败簇和 medoid |
| `gates.py` / `revisions.py` | 全集回归、不可变候选、原子采纳、回滚和同类传播 |
| `schemas/patch.json` | base hash、target id、修改内容、影响范围、验证证据与成本 |

候选、接受版本与 worker workspace 分离；run manifest 仍不可原地重写。
新配置用独立 schema version 或独立 refine 配置加载器；不要把多个 episode 塞进现在只接受整数的 episode 字段。
当前核心 validator 可保留作产物完整性入口，真实比较器应作为独立 evaluator 运行。

## 9. 分阶段落地和最小验证

- 阶段 A：数据/场景契约、实例注册、可靠 reset、单场景多 episode baseline。
- 阶段 B：MuJoCo 状态回 Blender，三视角 RGB/ID mask，统一报告。
- 阶段 C：固定 geometry 的数值 physics fitting + 单 link 有限结构修改；明确真实数据不足之处。
- 阶段 D：supervisor/worker、失败 medoid、全集 gate、版本回滚和同类共享。
- 阶段 E：冻结场景后验证未见动作；比较候选动作排序与真机执行结果，形成 test-time sandbox 评测。

首个开发 smoke 可先选同场景 3 个 fit episode + 2 个 development episode，最终测试另行冻结。
不能在读取、分组和确定数据质量之前承诺任意编号可组成这个 split。
先验收“修一个 link 后，多个 episode 的物体轨迹/轮廓误差降低，其他 link 不退化”；随后再开放拓扑变更和类别传播。

最关键的对照：
固定场景 / 数值优化 / 单 agent / 分工 refinement，在相近仿真与模型调用预算下比较。
medoid 与随机/最大误差选择比较；类别共享与实例独立比较；几何可变与仅数值参数比较。

面向运行时沙盒的终局指标：
同动作 sim/real 的状态与事件误差、候选动作排序、sim 判成功但 real 失败的条件比例、最终真机任务成功率、准备/规划延迟和更新成本。
历史 replay、在线观测校正后的 tracking、预测新动作后果必须分别报告。
