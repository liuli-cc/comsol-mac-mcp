# COMSOL Agent 仿真 MCP 协议规范（v2.0.0）

- **协议名称**：`comsol-simulation-mcp`
- **协议版本**：`2.0.0`
- **参考实现版本**：`comsol-autonomous 0.3.0`（`mcp 2.4.0` + `mph 1.4.0`）
- **规模**：**59 个 Tools · 9 个 Resources（6 静态 + 3 URI 模板）· 5 个 Prompts · 20 个标准错误码**
- **核心设计哲学**：不是把鼠标 GUI 生搬硬套给 AI，而是让 Agent 发挥它真正超越顶级人类建模手的优势——**先自省零幻觉、96 份官方 PDF 全文秒查、空间/逻辑选择器抗拓扑编号抖动、自动网格收敛（Richardson/GCI）、全局守恒硬门槛校验、多视角视觉 QA、高通量并发扫算与 Model-as-Code `.java` Diff 版本追溯**。

---

## 一、总体架构

```mermaid
flowchart LR
    A["AI Agent Client\n(Antigravity / Claude Code / Codex)"] -->|"MCP JSON-RPC\nstdio / streamable-http"| B["comsol-mcp v0.3.0 (MCPServer 2.4)\n59 Tools · 9 Resources · 5 Prompts"]
    B --> C{"Backend"}
    C -->|"live"| D["SingleThreadJVMWorker\n(JVM 亲和单线程)"]
    C -->|"mock"| E["MockComsolBackend\n(零许可证 CI)"]
    D --> F["MPh 1.4 + 安全 Java 桥\n(1D/2D 矩阵 & JInt/JBoolean 装箱)"]
    F --> G["COMSOL 6.x mphserver\n(multi='on' · ARM64 MUMPS)"]
    G -.->|"comsol mphclient -port P"| H["COMSOL Desktop GUI\n(人机协同查看)"]
    B --> I["SQLite FTS5 手册引擎\n96 PDFs / 46 Modules (BM25)"]
    B --> J["Verification 引擎\nRichardson/GCI · Sweep · Java Diff"]
    B --> K["BatchJobManager\n异步 comsol compile / batch + CSV Gate"]
```

---

## 二、12 大工具分组全景清单（59 Tools）

| 分组 | 数量 | 工具名 | 核心能力 |
|---|---|---|---|
| **1. 会话与探测** | 5 | `comsol_discover`, `comsol_session_start`, `comsol_session_attach`, `comsol_session_status`, `comsol_session_stop` | 探测环境、懒启动/挂载 `mphserver`、返回 `mphclient` 协同命令、安全清理进程 |
| **2. 模型生命周期** | 7 | `comsol_model_create`, `comsol_model_load`, `comsol_model_list`, `comsol_model_save`, `comsol_model_remove`, `comsol_model_tree`, `comsol_model_inspect` | `.mph/.java/.m` 创建/加载/保存/移除与树结构检查 |
| **3. 运行时自省与手册引擎** | 5 | `comsol_node_schema`, `comsol_reference_lookup`, `comsol_manual_list`, `comsol_manual_index`, `comsol_manual_search` | 语言无关 Java 标签路径实时吐出 `properties/value_type/allowed_values/entry_keys/methods`；SQLite FTS5 + BM25 检索本机 96 份官方 PDF（首次自动索引 `COMSOL_ProgrammingReferenceManual.pdf`） |
| **4. 参数、选择器与定义** | 6 | `comsol_param_set`, `comsol_param_list`, `comsol_selection_create`, `comsol_variable_set`, `comsol_function_create`, `comsol_coupling_create` | `Box/Ball/Cylinder/Disk/Adjacent/Union/Intersection/Difference/Complement/Explicit` 命名选择器、全局/组件变量、解析/插值/分段函数、`Integration/Average/Maximum/Minimum` 非局部耦合算子 |
| **5. 几何、材料、物理与多物理场** | 9 | `comsol_component_create`, `comsol_geometry_add`, `comsol_geometry_boolean`, `comsol_geometry_build`, `comsol_material_library`, `comsol_material_create`, `comsol_physics_add`, `comsol_physics_feature_add`, `comsol_multiphysics_add` | 15 种 SI 工程材料预设（支持覆盖）、自动盒选边界条件、`Multiphysics` 耦合节点（如 `ThermalExpansion`, `FluidStructureInteraction`） |
| **6. 专业网格架构** | 2 | `comsol_mesh_build`, `comsol_mesh_feature_add` | 全局 `hauto`/`hmax`/`hmin`/`hgrad` + `BndLayer`/`BndLayerProp`、局部 `Size`、`Distribution`、`Swept`、`Mapped`、`Refine` |
| **7. 研究、求解器调优与自愈** | 6 | `comsol_study_create`, `comsol_solver_configure`, `comsol_study_solve`, `comsol_model_validate`, `comsol_study_diagnose`, `comsol_model_submit_batch` | `hasProperty` 动态匹配 `rtol`/`stol`/`dtech`/`maxiter`/`tstepsbdf`、macOS ARM64 `PARDISO→MUMPS` 自动切换、诊断问题并给出可执行工具修复建议、交互式模型一键保存转交后台 `batch` |
| **8. 后处理、派生值与视觉 QA** | 6 | `comsol_dataset_create`, `comsol_results_evaluate`, `comsol_results_derived_value`, `comsol_results_plot_export`, `comsol_results_export`, `comsol_visual_inspect` | `CutPlane`/`CutLine3D`/`CutPoint3D` 数据集、`IntSurface`/`IntVolume`/`AvSurface`/`MaxVolume` 数值积分、数组摘要截断保护上下文、网格质量 + 物理场 PNG 导出（支持内联返回 MCP `Image`） |
| **9. 自动化科研验证** | 3 | `comsol_mesh_convergence_study`, `comsol_parametric_sweep_batch`, `comsol_model_diff` | 粗/中/细网格自动求解 + **Richardson 外推 & Roache GCI ($F_s=1.25$)**；笛卡尔参数网格有界并发批处理 + CSV 门槛；Model-as-Code `.java` 统一 Diff |
| **10. 多物理场蓝图** | 2 | `comsol_blueprint_list`, `comsol_blueprint_build` | 6 套带解析解参考公式的参数化科研骨架（传热/悬臂梁/层流通道/热固耦合/电容/声腔特征频率） |
| **11. 通用安全 Java API 桥** | 1 | `comsol_api_invoke` | 起点锁定 `model.java`、中间对象限定 `com.comsol.*`、黑名单拦截反射/OS 命令，支持 1D/2D `JArray` 自动装箱 |
| **12. 异步批处理与门槛** | 7 | `comsol_batch_compile`, `comsol_batch_start`, `comsol_batch_status`, `comsol_batch_log`, `comsol_batch_cancel`, `comsol_batch_list`, `comsol_check_csv_gate` | 异步 `comsol compile/batch` 子进程管理与持久化 `job.json`（服务重启后按 `jobs_dir/*/job.json` 恢复跟踪，`running` 且进程已不在的作业标为 `unknown`）、纯 Python CSV 硬门槛（`min_rows`, `no_nan`, `min_ge`, `max_le`, `abs_max_le`） |

---

## 三、Resources（9 个）与 Prompts（5 个）

### 3.1 MCP Resources
- 静态（6）：`comsol://status`, `comsol://models`, `comsol://jobs`, `comsol://materials`, `comsol://blueprints`, `comsol://protocol/spec`
- 模板（3）：`comsol://model/{name}/tree`, `comsol://model/{name}/parameters`, `comsol://model/{name}/problems`

### 3.2 MCP Prompts
- `comsol_simulate_workflow(goal, physics_domain="general")`
- `comsol_diagnose_convergence(model_name, error_summary="")`
- `comsol_batch_java_workflow(java_path, cores=4)`
- `comsol_autonomous_research_loop(research_question, model_name="study_model")`
- `comsol_mesh_independence_workflow(model_name, observable_expr)`

---

## 四、新增错误码（v2.0 共 20 个）

在 v1.0 的 15 个错误码基础上新增：
- `E_MANUAL_INDEX_ERROR` — PDF 索引工具缺失或 FTS5 查询异常
- `E_BLUEPRINT_NOT_FOUND` — 指定物理蓝图不存在
- `E_CONVERGENCE_STUDY_FAILED` — 网格收敛研究参数缺失或少于 2 级网格
- `E_SWEEP_FAILED` — 批处理参数扫描规模超出 `max_cases` 或执行异常
- `E_DIFF_FAILED` — 缺少对比基准 `.java` 文件或对比模型名

---

## 五、本机 COMSOL 6.4.0.293 (`macarm64`, `--cores 1`) 实测结果摘要

通过 [test_live_v2_superhuman.py](../tests/test_live_v2_superhuman.py) 真实 MCP Stdio 验证（`30.364s`，`OK`，零残留 `mphserver`）：
- **官方手册 FTS5 引擎**：自动发现 **96 份 PDF / 46 模块**；首次查询自动索引 `COMSOL_ProgrammingReferenceManual.pdf` 并精确命中 `getAllowedPropertyValues`（**第 33 页**）。
- **蓝图 + 运行时 Schema 自省**：`heat_conduction_3d`（`copper` 预设）验证通过；标签路径 `comp1/physics/ht/temp_cold` 成功返回 9 项属性（`T0=T_cold`）。
- **自动 3 级网格收敛与 Roache GCI**：`hauto=[8, 7, 6]` → 单元数 `[111, 404, 676]`、均值温度 `[350.065, 350.057, 351.551] K`、加密比 `r21=1.1872, r32=1.5382`、`gci_fine_pct=0.530954%`。
- **物理能量守恒硬校验**：`IntSurface(ht.ntflux)` 得 **`Q_cold = 640.000 W`、`Q_hot = -640.000 W`**（解析解 `640.0 W`，**平衡误差 `0.0000%`**）。
- **2D 矩阵属性与数据集**：`CutLine3D.genpoints` 通过二维字符串矩阵装箱 `JArray(JString, 2)` 一次成功。
- **视觉 QA 导出与已知限制**：`comsol_visual_inspect` 成功导出 4 张合法 PNG（`mesh` 61.2 KB、`field` 52.0 KB）；注：`macarm64` 无头导出下 `view("view1").camera()` 视角预设在部分配置中可能与默认视角重合（实测 `iso`/`xy` 文件大小一致，后续版本可进一步优化 `view.run()`/独立 View 节点）。
- **Model-as-Code Java Diff**：修改 `T_hot` 后成功捕获精确 `+5/-3` 行差异。
