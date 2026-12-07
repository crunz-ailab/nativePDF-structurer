# 工程架构

**简体中文** | [English](architecture_EN.md)

NativePDF Structurer 是一个面向数字原生 PDF 的零 OCR、零模型依赖结构化器。
它的输出不只是 Markdown 转换结果，而是：

```text
Markdown + 引用资源 + triage_manifest.json + 结构化 IR + provenance
```

解析器直接使用 PDF 中已有的文字、字体、图片、drawing 和坐标层，不要求
OCR、GPU 或外部语言模型。

## 工程结构

下面的目录树展示发布仓库中的主要内容。为避免与后文的模块职责清单重复，
同类模块合并在一行表示，未逐个展开全部测试文件：

```text
nativePDF-structurer/
├── README.md / README_EN.md          # 中文主说明与英文说明
├── pyproject.toml                    # 包元数据、依赖范围和 CLI 入口
├── LICENSE / THIRD_PARTY_NOTICES.md  # 项目许可证与第三方授权边界
├── environment.yml / requirements.txt
│                                      # Conda 环境与验证依赖版本
├── nativePDF_structurer/             # Python 主包
│   ├── __init__.py / __main__.py / cli.py
│   │                                  # 公共 API、模块入口和命令行接口
│   ├── config.py / run_state.py / page_context.py
│   │                                  # 文档配置、文档状态和单页状态
│   ├── pipeline.py                    # 文档与页面阶段总编排
│   ├── inventory.py / claims.py
│   ├── output_ownership.py / text_ownership.py
│   ├── cross_detector_ownership.py    # 图元清单、Claim 和跨检测器归属
│   ├── table_detection.py / table_structure.py
│   ├── table_skeleton.py / table_output.py
│   │                                  # 表格检测、结构、骨架和输出
│   ├── visual_assets.py / visual_processing.py
│   │                                  # 原始图片、矢量区域及附着关系
│   ├── layout_geometry.py / geometry.py
│   ├── rule_geometry.py / rule_bands.py / rule_preclassification.py
│   │                                  # 版面几何与规则线预分类
│   ├── reading_order_backend.py       # 页面原子的空间阅读顺序
│   ├── header_footer.py / heading_detection.py
│   ├── outline_headings.py / figure_captions.py / formula_regions.py
│   │                                  # 页边模板、标题、图题和公式区域
│   ├── page_reflow.py / markdown_formatter.py / text_normalization.py
│   ├── artifacts.py / emitter.py / ir.py / triage.py / result.py
│   │                                  # Markdown、文本规范化、资源、IR、分流清单与结果
│   ├── page_contract.py / debug_reports.py / regression_manifest.py
│   │                                  # 调试契约、审计报告和输出回归
│   └── _vendor/
│       ├── gap_tree.py                # 内置阅读顺序基础实现
│       └── GapTree_LICENSE.txt        # 对应的 MIT 许可证
├── docs/
│   ├── architecture.md / architecture_EN.md
│   │                                  # 中英文工程架构文档
│   └── assets/examples/               # README 使用的精简转换示例
├── tests/                              # 通用单元测试和契约测试
└── .github/workflows/tests.yml         # GitHub Actions 测试流程
```

这棵树用于回答“代码大致放在哪里”。具体算法边界、状态所有权和各模块职责，
以后文说明为准。

## 运行路径

```text
CLI / RunConfig
    -> pipeline
    -> 文档运行状态
    -> pipeline / 每页一个 PageRunContext
    -> 检测器与所有权阶段回调
    -> 页面提交
    -> ParseResult / ArtifactEmitter
```

运行路径完全位于 `nativePDF_structurer` 包内，所有阶段依赖均由 `pipeline.py`
显式构造并注入。本地私有回归资产与临时调试产物不进入发布源码树。

## 状态归属

| 对象 | 负责保存 | 不应保存 |
|---|---|---|
| `ParseRunContext` | 已验证的文档选项和从 1 开始的选定页码 | 可变页面对象 |
| `DocumentRunState` | 已打开文档、输出布局、共享缓存、计时指标、目录和字体统计状态 | 其他页面的候选所有权 |
| `PageRunContext` | 当前页的原始/工作对象及全部页面中间结果 | 文档级结果列表 |
| `ParseResult` | 已完成页面、Markdown 章节、IR 输入和 provenance 集合 | 检测器临时状态 |

`PageRunContext.raw_drawings` 保存未经修改的页面图元清单；`drawings` 是确认
过滤页眉页尾矢量后的工作视图。两者同时存在，可以防止后续检测器把已过滤对象
误认为源 PDF 中不存在。

## 页面阶段

调试模式下，每页都会记录以下阶段历史：

```text
initialization
  -> header_footer
  -> geometry
  -> rule_bands
  -> table_detection
  -> table_candidates
  -> table_finalization
  -> visual_protection
  -> visual_detection
  -> output_proposal
  -> source_images
  -> claim_resolution
  -> boundary_ownership
  -> semantics
  -> reading_order
  -> finalization
```

阶段名称只在 `nativePDF_structurer.page_contract.PageStage` 中定义一次。若某个
阶段被跳过、重复执行或顺序发生变化，调试契约会报告不一致。

## 模块边界

模块按算法主题和流水线执行顺序划分为六组，每组保持清晰职责边界；下述阶段名均
对应 `PageStage` 中的公开定义：

### 1. 入口、配置与编排
- `__init__.py` / `__main__.py` / `cli.py`：暴露公共 Python API（`RunConfig`、`ParseRunContext`、`PageRunContext`、`run`）、模块入口与命令行参数解析。
- `config.py` / `run_state.py` / `page_context.py` / `result.py`：定义已校验的不可变运行配置、文档级共享状态、单页中间状态以及最终结果模型 `ParseResult`。
- `pipeline.py`：总编排边界，定义页面阶段顺序、阶段适配器、不可变单次运行配置解析（零模块级 `global` 写操作）、`drawings_cache` 逐页释放、选定页面循环、可选 `ProcessPoolExecutor` 页级分块并行（`--workers`），以及最终 summary、IR、`triage_manifest.json` 与 `ArtifactEmitter` 调用。
- `page_commit.py` / `page_finalize.py`：在单页 `finalization` 阶段完成扫描页评估、资产绑定，并将页面结果提交到文档级 `ParseResult`。

### 2. 图元台账、Claim 与归属
- `claims.py`：规范化 Claim 清单并定义检测器优先级策略。
- `inventory.py`：生成稳定页面图元 ID，维护逻辑容器与惰性 64pt 2D 空间网格索引（含超大框溢出桶），缓存单页端点标记网格，按需展开 drawing item，并按检测器优先级、置信度、特征数和稳定 ID 解决 Claim 冲突。
- `cross_detector_ownership.py`：在 `output_proposal` 与 `claim_resolution` 阶段处理跨检测器 overlap 关系、视觉文本块键、source cluster 连接证据、表格/视觉复合输出组、冲突仲裁后的复合结果确认（保留并集 `composite_structure_bbox`）以及失效复合组中的独立表格输出恢复；不转移原始图元所有权，也不直接裁决 inventory 冲突。
- `output_ownership.py`：在 `claim_resolution` 后判断各候选输出是否存活，并抑制父子视觉区域的重复输出及释放被抑制项的延迟缓存。
- `text_ownership.py`：在 `boundary_ownership` 阶段、所有结构边界确定之后，统一计算并分配原生文字行归属，避免同一文字行被多个检测器重复认领。

### 3. 几何与规则线预分类
- `geometry.py`：提供矩形、中心点、并集和 drawing item 等共享几何原语。
- `layout_geometry.py`：负责原生文字行提取、PDF 目录页名、规则线拓扑、文字分隔符、矩形 overlap、空间辅助查询和预聚簇对象关系。
- `rule_geometry.py`：把原始 drawing path item 转换为轻量轴向线段，合并精确共线片段，构建页面级横向/纵向逻辑规则线，并在调试模式下记录审计映射。
- `rule_bands.py` / `rule_preclassification.py`：检测视觉框架带，并在 `rule_bands` 阶段预分流成对水平规则带（纯文字分隔符或视觉说明带）；仅消费注入的几何证据与阈值，不直接读取 PDF 页面。

### 4. 表格与视觉检测
- `table_detection.py`：表格检测主入口，包含小掩码预聚簇、原生检测、几何补检、局部框架检测、候选去重、页面级编排、结构候选构建和 Table Claim 准备；阈值与回调通过显式依赖对象传入。
- `table_structure.py`：负责表格候选策略、Claim 构建、纯几何单元格提取、原生/补检表格兼容对象及互补片段合并、规则线位置分组、原生单元格边界检查、显式轴向网格覆盖评估（`evaluate_table_grid_evidence`，以闭区间相交判断兼容单多线段网格与独立零厚度线段网格）、视觉主导稀疏假表过滤（`classify_table_visual_dominance`）、父容器 Claim 与局部证据审计。
- `table_skeleton.py`：独立承载性能敏感的大簇轴向骨架拓扑与预算选择算法，便于单独分析与调优。
- `table_output.py`：负责 CSV 序列化、纯文本 Markdown 网格（支持可选表头行检测）、主文字方向推断、矩阵规范化、CSV 旋转、直角 PNG 无损旋转、表格原子构建，以及在 `boundary_ownership` 阶段仅对最终存活项执行单次延迟落盘（`materialize_surviving_table_artifacts`）。
- `visual_assets.py`：负责原始图片输入与规范化、尺寸/变换过滤、crop padding、内容摘要、矢量候选过滤、掩码坐标、封闭视觉容器检测、OpenCV 初始连通域构建、矢量与原图候选合并、几何文字附着、一跳连接件提升、图内原生文字 Markdown 格式化，以及基于 `render_bbox`、`sort_bbox` 的视觉输出原子构建。
- `visual_processing.py`：负责原始图片处理、矢量端点/标记规则、粗粒度视觉区域编排、预分类视觉带处理，以及 `boundary_ownership` 阶段的视觉区域/原图最终边界重建与单次延迟渲染落盘。

### 5. 页面语义与阅读顺序
- `header_footer.py`：按页面尺寸分桶并执行全书确定性分层奇偶配对采样（必要时对灰色支持率区间执行二次补采），对称提取页眉/页尾图片与合并后的相邻 drawing 候选，结合奇偶页分桶、单对象页眉护栏与受控的小字号重复文字/顺序页码模板学习独立的页眉/页尾模板；逐页过滤确认命中的装饰矢量与精确匹配图片外框，并支持剔除重复页眉页脚文本或显式保留页眉文字。
- `heading_detection.py` / `outline_headings.py`：在 `semantics` 阶段基于 PDF 大纲精确匹配（及可选的全文档字号聚类推断）识别章节标题层级，并对页首大纲标题做正文去重。
- `figure_captions.py`：根据标签结构、垂直邻近、竞争正文排除和“一图一题”规则，将外部图题行分配给最终存活的视觉区域与原始图片。
- `formula_regions.py`：依据原生字体和符号证据提取公式行、判断双栏布局、垂直聚合候选并附着公式编号，完成渲染图或保守原生 LaTeX 输出及精确公式文字归属。
- `reading_order_backend.py`：提供可替换的阅读顺序接口、虚拟正向坐标变换、同行窄列附着、左窄栏小标题与右正文交错重排、全宽未认领水平线垂直切分屏障、跨列首行修复、水平文字碎片合并、第二阶段横向 XY-Cut（分离视觉对象与下方短文本带同时保持复合视觉组），以及分隔符优先于标题的顺序规则；视觉区域内部原生文字通过局部 GapTree 排序，避免左右标注框逐行交错。

### 6. 文本治理、输出、分流与审计
- `text_normalization.py`：负责康熙部首（`U+2F00–U+2FD5`）与部首补充区独立汉字（`U+2E80–U+2EFF`，含基于字体/上下文的 `⼾ → 户/戶`）的安全规范化，以及块级触发器与严格行内 HTML 标签的最小必要 Markdown 转义。
- `page_reflow.py`：过滤已分类文字行、按方向分组、调用注入的阅读顺序与几何判据，并生成方向性 Markdown 章节。
- `markdown_formatter.py`：将已排序的页面原子渲染为 Markdown，负责标题（含可选物理 `(Page N)` 来源标注）、图题、非文字原子、文字缓冲（含可选自然段落重排与可关闭固定说明 blockquote）和语义分隔符，不读取 PDF 几何或检测器状态。
- `triage.py`：基于原生几何、图像并集覆盖率与文字编码指标执行扫描页检测、整页资产复用或补渲、子项防重复升级去重（`superseded_by_page_escalation`）以及相对输出根目录 POSIX 路径归一化，生成 `triage_manifest.json`。
- `artifacts.py` / `emitter.py` / `ir.py`：管理输出目录布局、资源写出、结构化中间表示（`schema_version = "0.2"`，包含页面与项级 triage 元数据）与 provenance。
- `page_contract.py`：仅在调试模式下执行的阶段顺序、Claim、bbox 与资源一致性契约检查。
- `debug_reports.py`：生成视觉区域、原始图片、公式、Claim 冲突、逻辑规则线、标题、图题与页眉页尾模板的可读调试报告；最简输出模式不调用。
- `regression_manifest.py`：通用的输出目录校验工具，按相对路径、文件大小与 SHA-256 生成和比对 manifest。

## Claim 与所有权模型

每个检测器 Claim 区分三组 ID：

- `input_element_ids`：检测器检查过的对象；
- `claimed_element_ids`：候选希望拥有的对象；
- `feature_element_ids`：一旦全部丢失，候选就应失效的特征对象。

`inventory.py` 依据检测器优先级、置信度、特征数量和稳定 Claim ID 解决结构
冲突。文字归属延迟到结构边界确定后执行，避免同一文字行同时被表格、视觉区域
和图片检测器认领。

输出原子带有两个空间框：

- `render_bbox`：完整截图或 crop 范围；
- `sort_bbox`：用于阅读顺序的锚点，通常是顶部的一条窄带。

后续修改不能把这两个 bbox 合并为同一个字段。

## 调试契约

调试模式会检查以下内容，但不会改变正常输出：

- 页面阶段顺序完全一致；
- Claim ID 存在且唯一，feature/claimed 集合关系有效；
- inventory owner 引用有效；
- `bbox`、`render_bbox` 和 `sort_bbox` 非反向、位于页面范围内；
- Markdown 输出文件、provenance 记录和资源路径存在；
- 活跃输出路径不重复。

最简模式只写入主 Markdown、最终存活且被引用的资源（通过延迟单次落盘避免孤儿
文件），以及默认开启的 `triage_manifest.json`。调试 JSON、报告、阶段历史及契约
警告均为可选输出。

## 安全扩展流程

修改检测器或所有权规则时：

1. 除非有意修改 schema，否则保持稳定图元 ID 和 Claim 字段不变。
2. 修改检测器或模块策略，不要把算法判断放进页面提交或 emitter 层。
3. 保持 `render_bbox` 与 `sort_bbox` 的不同语义。
4. 为新增几何或所有权情况添加专项单元测试。
5. 在覆盖相关几何结构的聚焦页面上运行调试契约。
6. 先运行聚焦 manifest，再运行配置范围的 full-range manifests。
7. 在把结果交给视觉检查前保存输出快照与回归 manifest，便于前后对比。

本地回归可以使用通用 manifest 命令：

```bash
python -m nativePDF_structurer.regression_manifest verify \
  /path/to/parser-output /path/to/manifest.json
```

项目专用 PDF、页码选择、manifest 和视觉问题记录应放在私有本地回归目录，而
不是发布源码树。字节级 manifest 可以验证输出契约，但相同 hash 不能证明页面
布局在语义上更合理，因此仍需要视觉检查。

## 阅读顺序后端

包对外只暴露一个窄的阅读顺序后端契约。它接收虚拟正向坐标中的页面原子，
返回排序后的原子和版面元数据：

```text
页面原子 -> 已排序原子 + 版面元数据
```

任何替代实现都必须保持 Markdown、非文字资源 hash、图元顺序和页面级
provenance，才能进入正式发布包。
