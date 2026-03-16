const {
  Document,
  Packer,
  Paragraph,
  TextRun,
  HeadingLevel,
  AlignmentType,
  Table,
  TableRow,
  TableCell,
  WidthType,
  BorderStyle,
  ShadingType,
  PageNumber,
  NumberFormat,
  Footer,
  Header,
  HeaderFooterType,
  TableOfContents,
  PageBreak,
  LevelFormat,
  Tab,
  TabStopType,
  TabStopPosition,
  convertInchesToTwip,
  SectionType,
} = require("/Users/srinivaasant/OCR/ocr-aws-textract/docs/pptx-workspace/node_modules/docx");
const fs = require("fs");

// ─── Color Constants ───
const DARK_BLUE = "1B3A5C";
const HEADER_BG = "D5E8F0";
const WHITE = "FFFFFF";
const BLACK = "000000";
const LIGHT_GRAY = "F5F5F5";

// ─── Helper: Create a styled heading paragraph ───
function heading(text, level, options = {}) {
  const fontSize = level === HeadingLevel.HEADING_1 ? 28 : level === HeadingLevel.HEADING_2 ? 24 : 20;
  return new Paragraph({
    heading: level,
    spacing: { before: level === HeadingLevel.HEADING_1 ? 400 : 300, after: 200 },
    ...options,
    children: [
      new TextRun({
        text,
        bold: true,
        font: "Arial",
        size: fontSize,
        color: DARK_BLUE,
      }),
    ],
  });
}

// ─── Helper: Body paragraph ───
function bodyText(text, options = {}) {
  return new Paragraph({
    spacing: { after: 120 },
    ...options,
    children: [
      new TextRun({
        text,
        font: "Arial",
        size: 22,
        color: BLACK,
      }),
    ],
  });
}

// ─── Helper: Bold body text ───
function boldBodyText(text, options = {}) {
  return new Paragraph({
    spacing: { after: 120 },
    ...options,
    children: [
      new TextRun({
        text,
        font: "Arial",
        size: 22,
        color: BLACK,
        bold: true,
      }),
    ],
  });
}

// ─── Helper: Bullet point ───
function bullet(text, level = 0) {
  return new Paragraph({
    numbering: { reference: "bullet-list", level },
    spacing: { after: 80 },
    children: [
      new TextRun({
        text,
        font: "Arial",
        size: 22,
        color: BLACK,
      }),
    ],
  });
}

// ─── Helper: Numbered item ───
function numbered(text, level = 0) {
  return new Paragraph({
    numbering: { reference: "numbered-list", level },
    spacing: { after: 80 },
    children: [
      new TextRun({
        text,
        font: "Arial",
        size: 22,
        color: BLACK,
      }),
    ],
  });
}

// ─── Helper: Table cell (header) ───
function headerCell(text, widthPct) {
  return new TableCell({
    width: { size: widthPct, type: WidthType.PERCENTAGE },
    shading: { type: ShadingType.CLEAR, fill: HEADER_BG, color: "auto" },
    children: [
      new Paragraph({
        spacing: { before: 60, after: 60 },
        children: [
          new TextRun({
            text,
            bold: true,
            font: "Arial",
            size: 20,
            color: DARK_BLUE,
          }),
        ],
      }),
    ],
  });
}

// ─── Helper: Table cell (body) ───
function dataCell(text, widthPct, options = {}) {
  const shading = options.shaded
    ? { type: ShadingType.CLEAR, fill: LIGHT_GRAY, color: "auto" }
    : { type: ShadingType.CLEAR, fill: WHITE, color: "auto" };
  return new TableCell({
    width: { size: widthPct, type: WidthType.PERCENTAGE },
    shading,
    children: [
      new Paragraph({
        spacing: { before: 40, after: 40 },
        children: [
          new TextRun({
            text,
            font: "Arial",
            size: 20,
            color: BLACK,
          }),
        ],
      }),
    ],
  });
}

// ─── Helper: Build table with borders ───
function createTable(headers, rows, colWidths) {
  const borderStyle = {
    style: BorderStyle.SINGLE,
    size: 1,
    color: "B0B0B0",
  };
  const borders = {
    top: borderStyle,
    bottom: borderStyle,
    left: borderStyle,
    right: borderStyle,
    insideHorizontal: borderStyle,
    insideVertical: borderStyle,
  };

  const headerRow = new TableRow({
    tableHeader: true,
    children: headers.map((h, i) => headerCell(h, colWidths[i])),
  });

  const dataRows = rows.map(
    (row, rowIdx) =>
      new TableRow({
        children: row.map((cell, colIdx) =>
          dataCell(cell, colWidths[colIdx], { shaded: rowIdx % 2 === 1 })
        ),
      })
  );

  return new Table({
    width: { size: 100, type: WidthType.PERCENTAGE },
    borders,
    rows: [headerRow, ...dataRows],
  });
}

// ─── Helper: Page break paragraph ───
function pageBreak() {
  return new Paragraph({
    children: [new PageBreak()],
  });
}

// ─── Helper: Empty paragraph for spacing ───
function spacer(pts = 200) {
  return new Paragraph({ spacing: { after: pts }, children: [] });
}

// ═══════════════════════════════════════════════════
//  BUILD DOCUMENT
// ═══════════════════════════════════════════════════

const doc = new Document({
  styles: {
    default: {
      document: {
        run: {
          font: "Arial",
          size: 22,
          color: BLACK,
        },
      },
      heading1: {
        run: {
          font: "Arial",
          size: 28,
          bold: true,
          color: DARK_BLUE,
        },
        paragraph: {
          spacing: { before: 400, after: 200 },
        },
      },
      heading2: {
        run: {
          font: "Arial",
          size: 24,
          bold: true,
          color: DARK_BLUE,
        },
        paragraph: {
          spacing: { before: 300, after: 200 },
        },
      },
      heading3: {
        run: {
          font: "Arial",
          size: 20,
          bold: true,
          color: DARK_BLUE,
        },
        paragraph: {
          spacing: { before: 240, after: 160 },
        },
      },
    },
  },
  numbering: {
    config: [
      {
        reference: "bullet-list",
        levels: [
          {
            level: 0,
            format: LevelFormat.BULLET,
            text: "\u2022",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: convertInchesToTwip(0.5), hanging: convertInchesToTwip(0.25) } } },
          },
          {
            level: 1,
            format: LevelFormat.BULLET,
            text: "\u2013",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: convertInchesToTwip(1.0), hanging: convertInchesToTwip(0.25) } } },
          },
          {
            level: 2,
            format: LevelFormat.BULLET,
            text: "\u2022",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: convertInchesToTwip(1.5), hanging: convertInchesToTwip(0.25) } } },
          },
        ],
      },
      {
        reference: "numbered-list",
        levels: [
          {
            level: 0,
            format: LevelFormat.DECIMAL,
            text: "%1.",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: convertInchesToTwip(0.5), hanging: convertInchesToTwip(0.25) } } },
          },
          {
            level: 1,
            format: LevelFormat.LOWER_LETTER,
            text: "%2.",
            alignment: AlignmentType.LEFT,
            style: { paragraph: { indent: { left: convertInchesToTwip(1.0), hanging: convertInchesToTwip(0.25) } } },
          },
        ],
      },
    ],
  },
  features: {
    updateFields: true,
  },
  sections: [
    // ═══════════════════════════════════════════
    //  TITLE PAGE
    // ═══════════════════════════════════════════
    {
      properties: {
        page: {
          margin: {
            top: convertInchesToTwip(1),
            bottom: convertInchesToTwip(1),
            left: convertInchesToTwip(1),
            right: convertInchesToTwip(1),
          },
        },
      },
      children: [
        spacer(1600),
        spacer(1600),
        spacer(1600),
        // Decorative line
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 400 },
          border: {
            bottom: { style: BorderStyle.SINGLE, size: 6, color: DARK_BLUE, space: 1 },
          },
          children: [],
        }),
        // Title
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 200 },
          children: [
            new TextRun({
              text: "FHIR Conversion Service",
              bold: true,
              font: "Arial",
              size: 52,
              color: DARK_BLUE,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 100 },
          children: [
            new TextRun({
              text: "Architecture Design",
              bold: true,
              font: "Arial",
              size: 44,
              color: DARK_BLUE,
            }),
          ],
        }),
        // Decorative line
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { before: 400, after: 600 },
          border: {
            top: { style: BorderStyle.SINGLE, size: 6, color: DARK_BLUE, space: 1 },
          },
          children: [],
        }),
        // Subtitle
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 200 },
          children: [
            new TextRun({
              text: "ABDM HI Type Classification & Structured Extraction",
              font: "Arial",
              size: 28,
              color: "4A4A4A",
              italics: true,
            }),
          ],
        }),
        spacer(600),
        // Metadata table
        new Table({
          width: { size: 50, type: WidthType.PERCENTAGE },
          alignment: AlignmentType.CENTER,
          borders: {
            top: { style: BorderStyle.NONE, size: 0 },
            bottom: { style: BorderStyle.NONE, size: 0 },
            left: { style: BorderStyle.NONE, size: 0 },
            right: { style: BorderStyle.NONE, size: 0 },
            insideHorizontal: { style: BorderStyle.NONE, size: 0 },
            insideVertical: { style: BorderStyle.NONE, size: 0 },
          },
          rows: [
            new TableRow({
              children: [
                new TableCell({
                  width: { size: 30, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      alignment: AlignmentType.RIGHT,
                      children: [new TextRun({ text: "Date:", bold: true, font: "Arial", size: 22, color: DARK_BLUE })],
                    }),
                  ],
                }),
                new TableCell({
                  width: { size: 70, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      children: [new TextRun({ text: "  March 2026", font: "Arial", size: 22, color: BLACK })],
                    }),
                  ],
                }),
              ],
            }),
            new TableRow({
              children: [
                new TableCell({
                  width: { size: 30, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      alignment: AlignmentType.RIGHT,
                      children: [new TextRun({ text: "Status:", bold: true, font: "Arial", size: 22, color: DARK_BLUE })],
                    }),
                  ],
                }),
                new TableCell({
                  width: { size: 70, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      children: [new TextRun({ text: "  Draft", font: "Arial", size: 22, color: BLACK })],
                    }),
                  ],
                }),
              ],
            }),
            new TableRow({
              children: [
                new TableCell({
                  width: { size: 30, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      alignment: AlignmentType.RIGHT,
                      children: [new TextRun({ text: "Version:", bold: true, font: "Arial", size: 22, color: DARK_BLUE })],
                    }),
                  ],
                }),
                new TableCell({
                  width: { size: 70, type: WidthType.PERCENTAGE },
                  borders: {
                    top: { style: BorderStyle.NONE },
                    bottom: { style: BorderStyle.NONE },
                    left: { style: BorderStyle.NONE },
                    right: { style: BorderStyle.NONE },
                  },
                  children: [
                    new Paragraph({
                      children: [new TextRun({ text: "  1.0", font: "Arial", size: 22, color: BLACK })],
                    }),
                  ],
                }),
              ],
            }),
          ],
        }),
      ],
    },

    // ═══════════════════════════════════════════
    //  TABLE OF CONTENTS + ALL CONTENT SECTIONS
    // ═══════════════════════════════════════════
    {
      properties: {
        page: {
          margin: {
            top: convertInchesToTwip(1),
            bottom: convertInchesToTwip(1),
            left: convertInchesToTwip(1),
            right: convertInchesToTwip(1),
          },
          pageNumbers: { start: 1 },
        },
      },
      headers: {
        default: new Header({
          children: [
            new Paragraph({
              alignment: AlignmentType.RIGHT,
              border: {
                bottom: { style: BorderStyle.SINGLE, size: 1, color: DARK_BLUE, space: 4 },
              },
              children: [
                new TextRun({
                  text: "FHIR Conversion Service \u2014 Architecture Design",
                  font: "Arial",
                  size: 16,
                  color: DARK_BLUE,
                  italics: true,
                }),
              ],
            }),
          ],
        }),
      },
      footers: {
        default: new Footer({
          children: [
            new Paragraph({
              alignment: AlignmentType.CENTER,
              border: {
                top: { style: BorderStyle.SINGLE, size: 1, color: DARK_BLUE, space: 4 },
              },
              children: [
                new TextRun({
                  text: "Page ",
                  font: "Arial",
                  size: 18,
                  color: DARK_BLUE,
                }),
                new TextRun({
                  children: [PageNumber.CURRENT],
                  font: "Arial",
                  size: 18,
                  color: DARK_BLUE,
                }),
              ],
            }),
          ],
        }),
      },
      children: [
        // ─── TABLE OF CONTENTS ───
        heading("Table of Contents", HeadingLevel.HEADING_1),
        new TableOfContents("Table of Contents", {
          hyperlink: true,
          headingStyleRange: "1-3",
        }),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 1: OVERVIEW
        // ═══════════════════════════════════════════
        heading("1. Overview", HeadingLevel.HEADING_1),

        heading("1.1 Purpose", HeadingLevel.HEADING_2),
        bodyText(
          "The FHIR Conversion Service converts OCR output into ABDM-compliant Health Information (HI) Type JSON. It accepts three input formats: plain text from Surya OCR, HTML from LightOnOCR, and digital text from PyMuPDF. The service produces structured, validated JSON conforming to ABDM HI Type schemas."
        ),

        heading("1.2 Role in the Pipeline", HeadingLevel.HEADING_2),
        bodyText(
          "This service replaces the Post-Extraction service in the OCR pipeline. It sits downstream of the OCR Orchestrator and upstream of the storage and delivery layers. The service consumes completed OCR jobs and produces structured medical data ready for FHIR bundle generation and ABDM submission."
        ),

        heading("1.3 Repository Location", HeadingLevel.HEADING_2),
        bodyText(
          "The FHIR Conversion Service lives at src/fhir_service/ within the same monorepo as the OCR services, sharing common utilities and configuration."
        ),

        heading("1.4 Processing Model", HeadingLevel.HEADING_2),
        bodyText(
          "The service uses a two-step processing model:"
        ),
        numbered("Classify the document into one of the ABDM HI Types using BioLORD-2023 embeddings (with Gemma 3 fallback)."),
        numbered("Extract structured data by loading the appropriate HI Type template and performing DSPy-driven extraction via Gemma 3 27B."),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 2: ARCHITECTURE
        // ═══════════════════════════════════════════
        heading("2. Architecture", HeadingLevel.HEADING_1),

        heading("2.1 Service Topology", HeadingLevel.HEADING_2),
        bodyText(
          "The architecture comprises two independently deployable services that communicate via an OpenAI-compatible API:"
        ),

        bullet("FHIR Service (CPU): Handles normalization, classification, validation, and orchestration. Scales horizontally via KEDA based on Redis Streams backlog."),
        bullet("vLLM Server (GPU): Hosts Gemma 3 27B Q4 on a single A100 24GB GPU. Provides continuous batching and an OpenAI-compatible API for inference requests."),

        heading("2.2 FHIR Service Components", HeadingLevel.HEADING_2),
        bullet("Normalizer: Converts three input formats (plain text, HTML, digital text) into a unified text representation."),
        bullet("BioLORD-2023 Classifier: Fine-tuned embedding model for fast CPU-based HI Type classification (~15ms)."),
        bullet("DSPy Modules: Structured extraction using typed signatures, assertions, and optimized few-shot prompts."),
        bullet("JSON Validator: Schema validation with retry logic for malformed outputs."),

        heading("2.3 vLLM Server", HeadingLevel.HEADING_2),
        bullet("Model: Gemma 3 27B quantized to Q4 (~16GB VRAM)"),
        bullet("Runtime: vLLM with continuous batching for high throughput"),
        bullet("Interface: OpenAI-compatible REST API (chat/completions endpoint)"),
        bullet("Context Window: 128K tokens, sufficient for full multi-page documents"),

        heading("2.4 ABDM HI Types", HeadingLevel.HEADING_2),
        bodyText(
          "The service classifies documents into one of the following eight ABDM Health Information Types:"
        ),

        createTable(
          ["#", "HI Type", "Description"],
          [
            ["1", "Diagnostic Report", "Lab results, radiology reports, pathology findings"],
            ["2", "Discharge Summary", "Hospital discharge documentation with treatment summary"],
            ["3", "Health Document Record", "General health records not fitting other categories"],
            ["4", "Immunization Record", "Vaccination records and immunization certificates"],
            ["5", "OP Consultation", "Outpatient consultation notes and prescriptions"],
            ["6", "Prescription", "Medication prescriptions from healthcare providers"],
            ["7", "Wellness Record", "Preventive health checkups, wellness assessments"],
            ["8", "UNKNOWN", "Documents that cannot be classified into any HI Type"],
          ],
          [8, 30, 62]
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 3: DATA FLOW
        // ═══════════════════════════════════════════
        heading("3. Data Flow", HeadingLevel.HEADING_1),

        heading("3.1 Input", HeadingLevel.HEADING_2),
        bodyText(
          "The service consumes messages from the jobs:merge:complete Redis Stream, published by the OCR Orchestrator upon successful page assembly and merging."
        ),

        heading("3.2 Processing Steps", HeadingLevel.HEADING_2),

        numbered("Normalize: Convert input from one of three formats (plain text, HTML, digital text) into a unified text representation. (~50ms)"),
        numbered("Classify HI Type: Use BioLORD-2023 embeddings to classify the document into one of 8 ABDM HI Types. (~15ms on CPU)"),
        numbered("Fallback Classification: If BioLORD confidence falls below the configurable threshold, fall back to Gemma 3 27B for classification. This occurs for approximately 20% of documents. (~2-3s)"),
        numbered("Template Loading & DSPy Extraction: Load the HI Type-specific template and invoke Gemma 3 27B via DSPy for structured data extraction. (~8-12s)"),
        numbered("Validate JSON: Validate the extracted JSON against the HI Type schema. Retry up to 3 times with corrective prompts if validation fails. (~0-3s)"),
        numbered("Upload & Publish: Upload the validated JSON to S3 and publish a jobs:done message to Redis Streams. (~200ms)"),

        heading("3.3 Output", HeadingLevel.HEADING_2),
        bodyText(
          "The output is a structured HI Type JSON document stored in S3. The JSON conforms to the ABDM schema for the classified HI Type and contains all extracted medical data fields."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 4: MODELS
        // ═══════════════════════════════════════════
        heading("4. Models", HeadingLevel.HEADING_1),

        bodyText(
          "The service relies on two machine learning models and a curated training corpus:"
        ),

        createTable(
          ["Model", "Purpose", "Size", "Runs On", "Speed"],
          [
            ["BioLORD-2023 (fine-tuned)", "HI Type classification", "420 MB", "CPU", "~15ms"],
            ["Gemma 3 27B (Q4)", "Classification fallback + structured extraction", "~16 GB VRAM", "A100 24GB via vLLM", "~8-12s"],
            ["Mega Corpus", "Training data for fine-tuning BioLORD", "3,200+ lines", "Offline training", "N/A"],
          ],
          [25, 25, 15, 20, 15]
        ),

        spacer(200),

        heading("4.1 BioLORD-2023 (Fine-tuned)", HeadingLevel.HEADING_2),
        bodyText(
          "BioLORD-2023 is a biomedical sentence embedding model fine-tuned on the mega corpus of Indian medical documents. It produces embeddings that are compared against HI Type reference vectors for classification. At 420MB, it runs efficiently on CPU with ~15ms inference time."
        ),

        heading("4.2 Gemma 3 27B", HeadingLevel.HEADING_2),
        bodyText(
          "Gemma 3 27B (Google, Apache 2.0 license) is quantized to Q4 for deployment on a single A100 24GB GPU. It serves dual purposes: fallback classification when BioLORD confidence is low, and structured data extraction via DSPy. The 128K context window enables processing of full multi-page documents in a single call."
        ),

        heading("4.3 Mega Corpus", HeadingLevel.HEADING_2),
        bodyText(
          "The mega corpus contains 3,200+ lines of Indian medical vocabulary, document samples, and labeled examples. It is used for fine-tuning BioLORD-2023 and generating few-shot examples for DSPy optimization."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 5: DSPy INTEGRATION
        // ═══════════════════════════════════════════
        heading("5. DSPy Integration", HeadingLevel.HEADING_1),

        bodyText(
          "DSPy provides a programmatic framework for LLM interactions, replacing brittle prompt templates with typed signatures and automated optimization."
        ),

        heading("5.1 Signatures", HeadingLevel.HEADING_2),
        bullet("ClassifyHIType: Accepts normalized text, returns one of 8 HI Type labels with confidence score."),
        bullet("ExtractToTemplate: Accepts normalized text and HI Type template, returns structured JSON matching the template schema."),

        heading("5.2 Assertions", HeadingLevel.HEADING_2),
        bodyText(
          "DSPy assertions enforce output quality at runtime, triggering automatic retries when constraints are violated:"
        ),
        bullet("valid_json: Output must be parseable JSON"),
        bullet("matches_schema: JSON must conform to the HI Type schema"),
        bullet("valid_dates: All date fields must be valid and in expected formats"),
        bullet("non_empty_pii: Patient identifiers (name, age, gender) must not be empty when present in the source"),
        bullet("medications_have_name: Each medication entry must include a drug name"),
        bullet("lab_values_have_units: Lab results must include measurement units"),

        heading("5.3 Optimizer", HeadingLevel.HEADING_2),
        bodyText(
          "The DSPy pipeline uses BootstrapFewShot and MIPROv2 optimizers to generate and select few-shot examples from the mega corpus. Optimization is performed offline and the compiled programs are loaded at service startup."
        ),

        heading("5.4 Retry Logic", HeadingLevel.HEADING_2),
        bodyText(
          "When extraction fails validation, the service retries up to 3 times with corrective prompts. Each retry includes the validation error message, guiding the model to fix specific issues (e.g., missing fields, invalid date formats, schema violations)."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 6: MULTI-PAGE HANDLING
        // ═══════════════════════════════════════════
        heading("6. Multi-Page Handling", HeadingLevel.HEADING_1),

        heading("6.1 Page Assembly", HeadingLevel.HEADING_2),
        bodyText(
          "Multi-page documents are assembled by detecting page order from metadata and OCR output. Duplicate headers and footers (common in hospital-generated PDFs) are identified and stripped to produce a clean, continuous document text."
        ),

        heading("6.2 Multi-Report Detection", HeadingLevel.HEADING_2),
        bodyText(
          "The service detects cases where a single PDF contains multiple distinct reports (e.g., different patients or different facilities). When detected, the document is split into separate processing units, each classified and extracted independently."
        ),

        heading("6.3 Context Window", HeadingLevel.HEADING_2),
        bodyText(
          "Gemma 3 27B provides a 128K token context window, which is sufficient to handle full multi-page medical documents in a single LLM call. This eliminates the need for chunking and ensures cross-page references (e.g., a diagnosis on page 1 linked to lab values on page 3) are captured correctly."
        ),

        heading("6.4 Page Markers", HeadingLevel.HEADING_2),
        bodyText(
          "Page boundaries are preserved in the normalized text using markers: [PAGE 1], [PAGE 2], etc. These markers enable the extraction model to reference specific pages in its output and assist with debugging and traceability."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 7: THREE INPUT PATHS
        // ═══════════════════════════════════════════
        heading("7. Three Input Paths", HeadingLevel.HEADING_1),

        bodyText(
          "The FHIR Conversion Service accepts documents from three distinct input paths, each producing a different format that the normalizer unifies before classification and extraction:"
        ),

        createTable(
          ["Path", "Source", "Format", "OCR Involved?"],
          [
            ["Printed Text", "Surya OCR", "Plain text", "Yes"],
            ["Handwriting", "LightOnOCR", "HTML", "Yes"],
            ["Digital Text", "PyMuPDF", "Plain text", "No"],
          ],
          [22, 22, 28, 28]
        ),

        spacer(200),

        heading("7.1 Printed Text (Surya OCR)", HeadingLevel.HEADING_2),
        bodyText(
          "Printed documents (typed medical records, lab reports, prescriptions) are processed by Surya OCR, which produces plain text output. Surya is GPU-accelerated and serves as the primary OCR engine for printed content."
        ),

        heading("7.2 Handwriting (LightOnOCR)", HeadingLevel.HEADING_2),
        bodyText(
          "Handwritten medical documents (doctor's notes, handwritten prescriptions) are processed by LightOnOCR, which produces HTML output preserving spatial layout information. The normalizer strips HTML tags while retaining structural information relevant for extraction."
        ),

        heading("7.3 Digital Text (PyMuPDF)", HeadingLevel.HEADING_2),
        bodyText(
          "Digitally-generated PDFs (electronic prescriptions, system-generated lab reports) have extractable text layers. PyMuPDF extracts this text directly without OCR, producing plain text output. This path is faster and more accurate since no OCR is involved."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 8: DEPLOYMENT
        // ═══════════════════════════════════════════
        heading("8. Deployment", HeadingLevel.HEADING_1),

        heading("8.1 Component Resources", HeadingLevel.HEADING_2),

        createTable(
          ["Component", "Runs On", "Resources", "Scaling"],
          [
            ["FHIR Service", "CPU", "2Gi RAM, 1 CPU", "KEDA on jobs:merge:complete (2-8 replicas)"],
            ["vLLM Server", "A100 24GB", "Full GPU", "Fixed (1 pod, continuous batching)"],
          ],
          [22, 18, 25, 35]
        ),

        spacer(200),

        heading("8.2 GPU Budget", HeadingLevel.HEADING_2),
        bodyText(
          "The total GPU count for the complete OCR pipeline is 3 GPUs:"
        ),
        numbered("Surya OCR engine (1 GPU)"),
        numbered("LightOnOCR engine (1 GPU)"),
        numbered("vLLM Server for Gemma 3 27B (1 GPU \u2014 A100 24GB)"),

        heading("8.3 Scaling Strategy", HeadingLevel.HEADING_2),
        bodyText(
          "The FHIR Service scales horizontally using KEDA, which monitors the jobs:merge:complete Redis Stream for backlog. The service scales between 2 and 8 replicas based on pending message count. The vLLM Server runs as a single pod with continuous batching, handling concurrent requests efficiently without horizontal scaling."
        ),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 9: PERFORMANCE
        // ═══════════════════════════════════════════
        heading("9. Performance", HeadingLevel.HEADING_1),

        heading("9.1 Time Budget (6-page Report)", HeadingLevel.HEADING_2),
        bodyText(
          "The following table shows the expected processing time for a typical 6-page medical report:"
        ),

        createTable(
          ["Step", "Duration", "Notes"],
          [
            ["Normalize", "~50ms", "Convert input format to unified text"],
            ["BioLORD classify", "~15ms", "CPU-based embedding classification"],
            ["Fallback Gemma (20%)", "~2-3s", "Only for low-confidence classifications"],
            ["Template load + DSPy prompt", "~10ms", "Load HI Type template, prepare prompt"],
            ["Gemma extraction", "~8-12s", "Structured data extraction via vLLM"],
            ["Validate + retry", "~0-3s", "JSON schema validation, up to 3 retries"],
            ["S3 upload + publish", "~200ms", "Store result and publish completion event"],
            ["Total", "~10-15s", "Within 30-second budget"],
          ],
          [30, 20, 50]
        ),

        spacer(200),

        heading("9.2 Performance Characteristics", HeadingLevel.HEADING_2),
        bullet("P50 latency: ~10s (no fallback, no retry)"),
        bullet("P90 latency: ~15s (includes fallback or single retry)"),
        bullet("P99 latency: ~25s (fallback + multiple retries, within 30s budget)"),
        bullet("Throughput: ~6-8 documents/minute per vLLM pod (continuous batching)"),
        bullet("The 30-second budget is the overall SLA for the FHIR conversion step"),

        pageBreak(),

        // ═══════════════════════════════════════════
        //  SECTION 10: TECHNOLOGY STACK
        // ═══════════════════════════════════════════
        heading("10. Technology Stack", HeadingLevel.HEADING_1),

        createTable(
          ["Component", "Technology"],
          [
            ["Language", "Python 3.12"],
            ["LLM Framework", "DSPy"],
            ["Inference Server", "vLLM"],
            ["LLM Model", "Gemma 3 27B (Google, Apache 2.0)"],
            ["Embedding Model", "BioLORD-2023 (fine-tuned)"],
            ["Training Corpus", "Mega Corpus (3,200+ lines Indian medical)"],
            ["Message Bus", "Redis Streams"],
            ["Storage", "S3"],
            ["Container", "Docker"],
            ["Orchestration", "Kubernetes"],
          ],
          [35, 65]
        ),

        spacer(400),

        // ─── Document end marker ───
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { before: 600 },
          border: {
            top: { style: BorderStyle.SINGLE, size: 2, color: DARK_BLUE, space: 8 },
          },
          children: [
            new TextRun({
              text: "End of Document",
              font: "Arial",
              size: 20,
              color: DARK_BLUE,
              italics: true,
            }),
          ],
        }),
      ],
    },
  ],
});

// ─── Generate and save ───
async function generate() {
  const buffer = await Packer.toBuffer(doc);
  const outputPath = "/Users/srinivaasant/OCR/ocr-aws-textract/docs/fhir-conversion-service-design.docx";
  fs.writeFileSync(outputPath, buffer);
  console.log(`Document saved to: ${outputPath}`);
  console.log(`File size: ${(buffer.length / 1024).toFixed(1)} KB`);
}

generate().catch((err) => {
  console.error("Error generating document:", err);
  process.exit(1);
});
