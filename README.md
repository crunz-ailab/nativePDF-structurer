# NativePDF Structurer

**简体中文** | [English](README_EN.md)

[![PyPI](https://img.shields.io/pypi/v/nativePDF-structurer?logo=pypi&logoColor=white)](https://pypi.org/project/nativePDF-structurer/)
[![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://github.com/crunz-ailab/nativePDF-structurer/actions/workflows/tests.yml/badge.svg)](https://github.com/crunz-ailab/nativePDF-structurer/actions/workflows/tests.yml)

**一个确定性、零 OCR、零模型依赖的 Native-First PDF 结构化与区域级分流前端，面向 RAG 入库与按需 VLM 路由。**

项目主要服务于大体量数字原生技术文档（设备操作手册、维修手册、安装说明、电气手册与产品选型目录）。它直接基于 PyMuPDF 的原生文字、字体、位图、矢量路径与 PDF 大纲，输出干净的 Markdown、完整不裁边的视觉区域截图、CSV 表格以及机器可读的 `triage_manifest.json`——无需 GPU、OCR 引擎、版面 ML 模型或外部服务。

---

## 为什么选择 NativePDF Structurer？

把数百页厂商手册的每一页都送进 OCR 或 VLM 会带来高昂的耗时、成本和幻觉风险——数字原生 PDF 本身就保存着精确的型号、公差与正文文字层；而朴素的文本提取又常导致阅读顺序错乱、爆炸图被切碎、引线标注丢失，或把 CAD 矢量图误切成假表。

NativePDF Structurer 定位在文档入库流水线的最前端，将**可零幻觉原生直出**的内容与**真正需要 VLM/OCR 理解**的区域精确分流：

```text
数字原生 PDF
  └─▶ NativePDF Structurer（零 OCR · 零模型 · 确定性几何分析）
        ├─▶ 干净正文与低复杂度纯文本表 ──▶ 直接进入 RAG 分块检索
        └─▶ triage_manifest.json + 完整不裁边 PNG + 原生文本 / CSV 锚点
              ├─▶ escalation_target: "visual_region"  ──▶ 爆炸标注图、CAD 尺寸图、插图
              ├─▶ escalation_target: "table"          ──▶ 复杂、合并单元格、旋转或含图表格
              └─▶ escalation_target: "scanned_page"   ──▶ 全页栅格扫描页 / 编码乱码页
```

| 内容类型 | 默认输出方式 | 下游 `escalation_target` | 防幻觉原生锚点 |
| --- | --- | --- | --- |
| 正文、标题、图题 | 重建阅读顺序后的原生文字 | *（无 — 直接入 RAG）* | PDF 原生文字层 |
| 低复杂度纯文本表（`--force-pure-text-table-to-markdown` 且合并单元格比例低） | 行内 Markdown 表格 + CSV | `"none"` | 原生 CSV（`tables/*.csv`） |
| 复杂、含合并单元格、旋转或含图表格 | 自动转正 PNG + CSV | `"table"` | 原生 CSV + 旋转角度元数据 |
| 爆炸标注图、CAD 尺寸图、原图、公式 | 完整复合 PNG + 图下引用原生文字 | `"visual_region"` | `native_text_anchor` 文本行 |
| 全页栅格隔页 / 扫描页 / 乱码页 | 复用整页原图或补渲整页 PNG | `"scanned_page"` *（覆盖页内子项）* | 页面图像占比与编码指标 |

不要求图像语义理解时，可直接**独立使用**产出的 Markdown、图片与 CSV；若下游需要多模态理解，可直接消费 `triage_manifest.json` 按类型调用 VLM/OCR，并用与 Markdown 逐字一致的相对 POSIX 路径回填替换。

---

## 核心能力

### 区域分流与完整切分
- **基于 Claim 的所有权仲裁**：为每个文字行、图片和矢量 drawing 分配稳定的页内 ID（`inventory.py`），在表格、视觉区域、原图与分隔符之间做确定性冲突裁决，避免重复输出。
- **显式网格边界校验**：拦截无真实表格骨架、由 CAD 轮廓或爆炸图误触发的稀疏假表；同时基于轴向线段共线覆盖率（`evaluate_table_grid_evidence`）保护真实图形表格——无论整张网格保存在单个多线段 drawing 中，还是拆分为多条零宽/零高独立线段。
- **复合视觉区完整保真**：通过 `composite_structure_bbox` 并集收口，将相连的位图、矢量引线、警告图标、内嵌参数表与周边标注框保留为一张完整不裁边的 PNG。
- **统一 `triage_manifest.json`**：即使在最简模式下也默认输出，提供可解释的 `escalation_target`、`escalation_priority`、`native_confidence`、`reason_codes`、`superseded_by_page_escalation` 防重复升级标记，以及与 Markdown 链接逐字一致的相对 POSIX 路径。

### 面向 RAG 的文本治理与阅读顺序
- **康熙部首安全规范化**：精准规范化康熙部首区（`U+2F00–U+2FD5`）和部首补充区独立汉字（`U+2E80–U+2EFF`，含基于字体/上下文的 `⼾ → 户/戶`），同时覆盖 Markdown 与 CSV；不做全量 NFKC，完好保留 `m²`、`℃`、`①` 等工程符号。
- **Markdown 最小必要转义**：仅转义块级行首触发器（整行 `=`/`-`、行首 `#`/`>`/代码围栏、图内引用行首列表符号）与严格行内 HTML `<tag>`，不盲目转义型号中的 `=`、`_`、`-` 或数学不等式。
- **页眉页脚与印刷页码治理**：按页面尺寸分桶并执行**全书确定性分层奇偶配对采样**（与 `--pages` 子区间及 `--workers` 无关，支持灰色地带自适应二次补采）；页眉/页尾对称提取位图与合并相邻矢量碎片，结合奇偶页分桶、单对象页眉非标题护栏与精确图片外框排除；同步学习受控的小字号重复文字与顺序印刷页码模板（支持阿拉伯数字、罗马数字、章-页号及混排内嵌页码），默认剔除噪声并通过 `--page-number-output {json,field,inline}` 控制印刷页码输出（默认 `json`，仅写入 JSON 元数据）。大纲命名页默认追加物理 `(Page N)` 来源定位；图题识别同时覆盖矢量视觉区与原始图片；可选 `--no-page-notes` 与 `--reflow-paragraphs`。
- **通用阅读顺序重建**：基于扩展 GapTree 空间后端，支持旋转文字、多栏、窄编号列、视觉区内部局部 GapTree 排序（防止左右标注框逐行交错）、左窄栏小标题与右正文交错重排，以及全宽水平分割线作为垂直切分屏障。

### 轻量、高效与确定性
- **单次延迟渲染（零孤儿文件）**：将 PNG 与 CSV 落盘推迟到 Claim 仲裁与最终边界/文字归属确定之后，只对最终存活项渲染写入一次，彻底消除未引用的残留孤儿文件。
- **2D 空间网格索引与低内存占用**：在 `PageInventory` 中引入惰性 64pt 2D 网格索引（含超大框溢出桶），单页复用端点标记网格，最简模式跳过调试审计 dict 构造，并逐页弹出释放 `drawings_cache`。
- **无全局状态与 `--workers` 多进程并行**：彻底移除 `pipeline.py` 中的模块级 `global` 写操作，支持 `--workers N` 页级分块并行，与单进程输出保持**逐字节完全一致**。
- **完整调试与审计链路**：可选 `--debug-output` 输出 `document_ir.json`（schema `0.2`）、各检测器 JSON 台账、可读审计报告、GapTree 调试叠加图及页面阶段契约检查。

---

## 转换结果示例

以下图片直接取自三份厂商技术手册回归结果，未经过 OCR 或模型二次修复。原始内容、图形和商标归对应权利人所有。

### 复杂设备图与附着信息
维修手册中相连的位图、矢量轮廓、引线、警告符号、小型参数框和图内文字会被保留为一个完整视觉区域，避免拆成顺序错乱的多张小图：

<p align="center">
  <img src="docs/assets/examples/service-manual-composite-region.png"
       alt="维修手册中的复杂设备图、引线和参数信息被保留为一个视觉区域"
       width="620">
</p>

### 表格与尺寸图分离
规则表格与相邻的尺寸矢量图分别进入表格通道（PNG + CSV）与视觉区域通道（完整尺寸图 PNG）：

<table>
  <tr>
    <td width="56%" align="center">
      <img src="docs/assets/examples/product-manual-table.png"
           alt="从产品手册中提取的参数表格">
    </td>
    <td width="44%" align="center">
      <img src="docs/assets/examples/product-manual-dimension-drawing.png"
           alt="与参数表格分离保留的产品尺寸矢量图">
    </td>
  </tr>
  <tr>
    <td align="center">参数表：PNG + CSV</td>
    <td align="center">尺寸图：视觉区域 PNG</td>
  </tr>
</table>

### 编号图与说明表保持关联
保留编号设备图的整体几何关系，并让对应说明表紧随其后输出，便于阅读与 RAG 分块：

<p align="center">
  <img src="docs/assets/examples/operation-manual-numbered-diagram.png"
       alt="操作手册中的编号设备图"
       width="820">
</p>

<p align="center">
  <img src="docs/assets/examples/operation-manual-index-table.png"
       alt="与编号设备图对应的说明表"
       width="820">
</p>

```markdown
![Page 17 Visual Region 1](visual_regions/page_017_visual_region_01.png)

> **图内文字（PDF原生文本）**
> X100
> X101 IN

### Table 1 (20 × 2)

![Page 17 Table 1](table_images_auto_rotated/page_017_table_01_rotated_+0.png)

[CSV data](tables/page_017_table_01_rotated_+0.csv)
```

---

## 快速开始

### 最简运行（Markdown + 引用资源 + `triage_manifest.json`）
```bash
python -m nativePDF_structurer input.pdf -o output/
```

### 多进程运行并指定页码（从 1 开始）
```bash
nativePDF-structurer input.pdf -o output/ --pages 1-60 --workers 4
```

### RAG 精简输出（去固定说明 + 段落自然重排 + 纯文本表直出）
```bash
nativePDF-structurer input.pdf -o output/ \
  --no-page-notes \
  --reflow-paragraphs \
  --force-pure-text-table-to-markdown \
  --table-header-detection \
  --workers 4
```

### 调试与审计模式（IR `0.2`、JSON 台账、报告与 GapTree 调试图）
```bash
nativePDF-structurer input.pdf -o output-debug/ --pages 1-60 --debug-output
```

### 常用 CLI 选项

| 选项 | 默认值 | 说明 |
| --- | :---: | --- |
| `-o, --output DIR` | *（必填）* | 输出目录（支持绝对路径与相对路径） |
| `--pages SPEC` | 全部页 | 从 1 开始的页码表达式，例如 `1-20,24,28` |
| `--workers N` | `1` | 页级多进程并行数（`>= 1`） |
| `--debug-output / --no-debug-output` | `关闭` | 输出 `document_ir.json`、JSON 台账、报告和 GapTree 调试图 |
| `--triage-manifest / --no-triage-manifest` | `开启` | 输出面向下游 VLM/OCR 路由的 `triage_manifest.json` |
| `--strip-header-footer-text / --no-strip-header-footer-text` | `开启` | 剔除已确认重复页眉/页脚带内的文字 |
| `--keep-header-text / --no-keep-header-text` | `关闭` | 在 Markdown 中显式保留命中的页眉文字 |
| `--page-number-output {json,field,inline}` | `json` | 印刷页码输出模式：`json`（默认，仅写入 JSON 元数据）、`field`（Markdown 独立行 `页码:<值>`）或 `inline`（Markdown 正文流原位保留页码行，仍清理页尾文字） |
| `--include-page-number-in-title / --no-include-page-number-in-title` | `开启` | 为大纲命名页标题追加物理 `(Page N)` 来源标注 |
| `--page-notes / --no-page-notes` | `开启` | 在含表格/视觉区的页面顶部输出固定说明 blockquote |
| `--reflow-paragraphs / --no-reflow-paragraphs` | `关闭` | 将逐行硬换行合并为自然段落 |
| `--heading-detection / --no-heading-detection` | `开启` | 启用大纲/文本标题处理 |
| `--pdf-outline-heading-assignment / --no-pdf-outline-heading-assignment` | `开启` | 使用匹配的 PDF 大纲条目生成 Markdown 标题 |
| `--font-heading-inference / --no-font-heading-inference` | `关闭` | 启用全文档字号聚类标题推断 |
| `--force-pure-text-table-to-markdown / --no-force-pure-text-table-to-markdown` | `关闭` | 忽略单元格阈值，将纯文本表直接输出为 Markdown |
| `--table-header-detection / --no-table-header-detection` | `关闭` | 为纯文本 Markdown 表格启用简单表头行格式化 |
| `--formula-detection / --no-formula-detection` | `开启` | 启用独立公式区域检测 |
| `--formula-output {image,latex,hybrid}` | `image` | 公式输出模式：`image`（默认 PNG）、保守原生 `latex` 或 `hybrid` |

> [!NOTE]
> 公式默认渲染为 PNG，以避免复杂上下标、分式和混合字体被错误改写。`--formula-output latex` / `hybrid` 仅对原生文字层可明确线性化的简单公式尝试输出 `$$ ... $$`（其余自动回退 PNG），不承诺数学语义完全等价，渲染需下游提供 MathJax 或 KaTeX。

---

## 输出结构与分流清单

最简模式只保留最终存活且被引用的资产（零孤儿文件）：

```text
output/
├── document_with_reflowed_text_and_tables.md
├── triage_manifest.json              # 统一页面/区域分流清单（--triage-manifest）
├── tables/                           # UTF-8 BOM CSV（必要时已自动转正）
├── table_images_auto_rotated/        # 自动转正后的表格截图 PNG
├── visual_regions/                   # 复合矢量/图文视觉区域 PNG
├── source_images/                    # 直接提取或渲染的原始图片
├── formula_images/                   # 产出公式图片时创建
└── scanned_pages/                    # 仅在扫描页无整页原图可复用时补渲整页 PNG
```

调试模式（`--debug-output`）额外输出 `document_ir.json`（`schema_version = "0.2"`）、检测器与 Claim JSON 台账（`pages_with_text_reflow.json`、`tables_with_rotation.json`、`visual_regions.json`、`source_images.json`、`detector_claims.json` 等）、Markdown 审计报告和 `gaptree_debug/` 阅读顺序调试图。

### `triage_manifest.json` 示例
所有 `asset_path` 与 `csv_path` 均为相对输出根目录的 POSIX 路径，与 Markdown 中的链接逐字一致（无论 `-o` 传入绝对路径还是相对路径）：

```json
{
  "schema": "nativePDF-structurer/triage-manifest",
  "schema_version": "0.1",
  "markdown_path": "document_with_reflowed_text_and_tables.md",
  "summary": {
    "page_count": 60,
    "scanned_page_count": 2,
    "active_escalation_count": 163,
    "superseded_item_count": 2
  },
  "pages": [
    {
      "page_number": 3,
      "printed_page_number": "1",
      "page_kind": "scanned_page",
      "needs_ocr": true,
      "escalation_target": "scanned_page",
      "escalation_priority": "high",
      "native_confidence": 0.05,
      "reason_codes": ["full_page_raster_no_text"],
      "asset_path": "source_images/page_003_composite_01.png",
      "asset_source": "reused_full_page_asset",
      "item_ids": ["page#3", "page#3:source_image#1"]
    }
  ],
  "items": [
    {
      "item_id": "page#3:source_image#1",
      "page_number": 3,
      "kind": "source_image",
      "escalation_target": "none",
      "escalation_priority": "none",
      "native_confidence": 0.45,
      "confidence_tier": "low",
      "reason_codes": [
        "source_image_rendered_composite",
        "superseded_by_scanned_page_escalation"
      ],
      "superseded_by_page_escalation": true,
      "superseded_by_item_id": "page#3",
      "asset_path": "source_images/page_003_composite_01.png"
    },
    {
      "item_id": "page#8:table#1",
      "page_number": 8,
      "kind": "table",
      "escalation_target": "table",
      "escalation_priority": "high",
      "native_confidence": 0.35,
      "confidence_tier": "low",
      "reason_codes": [
        "table_has_embedded_images",
        "table_auto_rotated",
        "rendered_as_table_image"
      ],
      "asset_path": "table_images_auto_rotated/page_008_table_01_rotated_-90.png",
      "csv_path": "tables/page_008_table_01_rotated_-90.csv"
    }
  ]
}
```

当整页被升级为 `scanned_page` 时，该页内的所有子区域项会自动标记 `superseded_by_page_escalation: true`，避免下游路由器将同一页重复送给 VLM。无论 `--page-number-output` 取 `json`、`field` 还是 `inline`，每页记录都会包含 `printed_page_number`（未检测到时为 `null`），便于将 PDF 物理页号与文档印刷页码对齐。

### 置信度与 `reason_codes` 排序说明
每个页面与 `items[]` 条目统一输出**单一 `native_confidence`**（`0.05–0.95`，表示**仅靠原生提取、不调用 VLM/OCR 即可完整表达语义的可信度**）与 `confidence_tier`（`high >= 0.80` / `medium >= 0.50` / `low < 0.50`）。`reason_codes` **按影响权重从高到低排序**，`reason_codes[0]` 即为置信度不足/升级的最主要原因，中性上下文标签排在末尾：

| `kind` | 分值规则（确定性规则，非 ML 概率） | `reason_codes` 优先级顺序（高 → 低） |
| --- | --- | --- |
| `page` | 正常原生页 `0.95`；高图少字 `0.15`；乱码编码 `0.10`；全页无字栅格 `0.05` | `garbled_native_text_encoding` / `full_page_raster_no_text` / `high_image_low_body_text` → `high_image_coverage` |
| `table` | 高置信纯文本表 `0.95`；其余从 `0.90` 起按问题累加扣分（下限 `0.05`） | `table_anomalous_single_value`（-0.35）→ `table_has_embedded_images`（-0.35）→ `table_has_math_fonts`（-0.25）→ `table_auto_rotated`（-0.20）→ `table_merged_or_sparse_cells`（-0.20）→ `table_fallback_detector:*`（-0.15）→ `table_has_non_rule_vectors`（-0.15）→ `table_low_text_fill_ratio`（-0.10）→ `table_large_pure_text_grid`（-0.10）→ `rendered_as_table_image` |
| `visual_region` | 高复杂无字 `0.25`、高复杂含字 `0.35`；常规矢量区 `0.55` | `no_native_text` → `composite_table_visual_group` → `high_vector_complexity` → `embedded_source_images` → 区域类型标签 → `contains_native_text_labels` |
| `source_image` | 小图标（≤ 120 px 且无字）`0.75`；普通原图 `0.45`；含文字/矢量/引线叠加复合图 `0.35` | `small_icon_image`（仅图标）或 `text_overlay` → `vector_overlay` → `external_connector_overlay` → 其余叠加原因 → `source_image_<mode>` → `contains_native_text_labels` |
| `formula` | 纯原生 `latex` `0.85`；带 `latex` 锚点 PNG `0.55`；纯 PNG `0.30` | `formula_<output_mode>` → `latex_anchor_available` |

---

## Python API

```python
from pathlib import Path

from nativePDF_structurer import RunConfig, run

config = RunConfig(
    source_pdf=Path("input.pdf"),
    output_dir=Path("output"),
    pages=(1, 2, 3),
    workers=4,
    emit_triage_manifest=True,
    strip_header_footer_text=True,
    page_number_output_mode="json",  # "json" | "field" | "inline"
    emit_page_notes=False,
    reflow_paragraphs=True,
    debug_output=False,
)
result = run(config)
print(result.summary["triage_summary"])
print(len(result.triage_manifest["items"]))
```

---

## 安装

### 环境要求
- **Python 3.12+**（CI 覆盖 **3.12、3.13 和 3.14**；本地回归基线为 Python 3.12.13）
- 使用官方无模型核心包 **`pymupdf-lite>=2.2,<3`**（`requirements.txt` / `environment.yml` 锁定已验证基线 `pymupdf-lite==2.2`，不安装布局模型或 ONNX Runtime）

| 组件 | 验证版本 | 用途 |
| --- | ---: | --- |
| PyMuPDF（`pymupdf-lite`） | `2.2` | PDF 文字、图片、绘图、表格和渲染 |
| NumPy | `2.5.1` | 掩码和几何数组 |
| OpenCV headless | `5.0.0.93` | 形态学处理和连通域 |
| Pillow | `12.3.0` | 图片输出和调试覆盖层 |

> [!CAUTION]
> 请在独立环境安装，不要混装 `pymupdf`、`pymupdf-mid` 和 `pymupdf-lite`；OpenCV 仅安装 `opencv-python-headless`，避免同名模块覆盖或二进制依赖冲突。

### Conda 安装（推荐）
```bash
git clone https://github.com/crunz-ailab/nativePDF-structurer.git
cd nativePDF-structurer
conda env create -f environment.yml
conda activate nativePDF-structurer
python -m nativePDF_structurer --help
```

### pip 安装
```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1      # Windows PowerShell

python -m pip install .
nativePDF-structurer --help
```

参与开发时使用 editable install 并锁定验证过的依赖版本：
```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

### 验证安装与运行测试
```bash
python -c "import nativePDF_structurer; print(nativePDF_structurer.__version__)"  # 0.2.0
python -m unittest discover -s tests -v                                            # 237 个单元测试
```

---

## v0.2.0 更新与性能表现

当前版本 **`0.2.0`**（基于 PyMuPDF `2.2` 无模型核心包）：
- **分流清单与切分保真**：新增 `triage_manifest.json`（`triage.py`）与 IR schema `0.2`；引入基于闭区间相交与共线覆盖的显式网格边界校验（`evaluate_table_grid_evidence`，同时兼容单多线段网格与独立零厚度线段网格），拦截 CAD/爆炸图稀疏假表并保住复合视觉区完整 `composite_structure_bbox`。
- **RAG 文本治理与阅读顺序**：新增康熙部首精准规范化与最小必要 Markdown 转义（`text_normalization.py`）、重复页眉/页脚文本剔除、大纲页物理页码 `(Page N)`、原图图题归属、`--no-page-notes`、`--reflow-paragraphs`、视觉区局部 GapTree 排序、左窄栏小标题交错重排以及全宽水平线垂直切分屏障。
- **提速降内存与输出卫生**：延迟单次写盘在 3 份工业手册（共 180 页）回归基准上将孤儿文件从 **136 个清零至 0**；惰性 2D 空间网格索引让规则带预分类最高提速 **5.5×**；消除模块级全局变量后支持 `--workers 4` 多进程并行（端到端提速 **3.17×**，输出逐字节一致）。
- **PyMuPDF 2.2 基线与工程清理**：`pyproject.toml` 声明兼容范围 `pymupdf-lite>=2.2,<3`（参考锁文件固定已验证版本 `2.2`，不再维护 1.x 兼容），全包迁移至 `import pymupdf` 消除弃用警告，并包含确定性表格候选去重与互补片段拼接。

完整模块边界、页面阶段契约与 Claim 所有权模型见 [`docs/architecture.md`](docs/architecture.md)。

---

## 适用范围与非目标

项目面向文字层和矢量/图片对象保存完整的**大体量数字原生技术文档**。按设计边界，本项目**不做**：
- 纯扫描 PDF 的 OCR 识别或损坏文字层修复（会将其标记为 `scanned_page` 并附整页 PNG，交给下游 OCR/VLM 处理）；
- 内置 ML/VLM 推理、设备图片语义描述或故障解释；
- 学术论文的复杂 LaTeX 公式还原、引用关系或双栏论文专项建模（短篇论文或强依赖公式/OCR/图表理解的场景更推荐 [MinerU](https://github.com/opendatalab/MinerU) 等模型方案）。

### 输出回归校验
按相对路径、文件大小与 SHA-256 校验输出目录：
```bash
python -m nativePDF_structurer.regression_manifest create output manifest.json
python -m nativePDF_structurer.regression_manifest verify output manifest.json
```

---

## 许可证与致谢

除明确注明的第三方内容外，本项目原创代码采用 [Apache License 2.0](LICENSE) 授权。第三方边界详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：
- **GapTree**（`nativePDF_structurer/_vendor/gap_tree.py`）：遵循 MIT License（[`GapTree_LICENSE.txt`](nativePDF_structurer/_vendor/GapTree_LICENSE.txt)）。阅读顺序排序受 hiroi-sora 开源的 [GapTree Sort Algorithm](https://github.com/hiroi-sora/GapTree_Sort_Algorithm) 启发并在其基础上扩展。
- **PyMuPDF**（`pymupdf-lite`）：遵循 AGPL-3.0 / Artifex 商业双授权的外部运行时依赖，重新分发前请确认其许可要求。
- **示例图片**（`docs/assets/examples/`）：仅用于说明输出形态的厂商手册节选，不属于 Apache-2.0 再授权范围。
