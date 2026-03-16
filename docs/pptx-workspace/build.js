const pptxgen = require('pptxgenjs');
const html2pptx = require('/Users/srinivaasant/OCR/ocr-aws-textract/.claude/skills/pptx/scripts/html2pptx');
const sharp = require('sharp');
const fs = require('fs');
const path = require('path');

const SLIDES_DIR = path.join(__dirname, 'slides');
const OUT = path.join(__dirname, '..', 'ocr-microservices-architecture.pptx');

// Colors (no # for pptxgenjs)
const C = {
  bg: '0F172A', card: '1E293B', accent: '0EA5E9', orange: 'F97316',
  green: '22C55E', text: 'F8FAFC', muted: '94A3B8', red: 'EF4444',
  purple: 'A855F7', cardLight: '334155'
};

async function createGradient(file, c1, c2, w = 1000, h = 563) {
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">
    <defs><linearGradient id="g" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:${c1}"/><stop offset="100%" style="stop-color:${c2}"/>
    </linearGradient></defs><rect width="100%" height="100%" fill="url(#g)"/>
  </svg>`;
  await sharp(Buffer.from(svg)).png().toFile(path.join(SLIDES_DIR, file));
}

async function buildSlides() {
  // Create gradient backgrounds
  await createGradient('bg-title.png', '#0F172A', '#1E3A5F');
  await createGradient('bg-dark.png', '#0F172A', '#162032');
  await createGradient('accent-bar.png', '#0EA5E9', '#0284C7', 1000, 8);

  // Slide 1: Title
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide01.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;justify-content:center;background-image:url('bg-title.png');background-size:cover}
.top-bar{height:6pt;background:#0EA5E9;width:100%}
.content{margin:0 60pt;flex:1;display:flex;flex-direction:column;justify-content:center}
h1{color:#F8FAFC;font-size:36pt;margin:0 0 8pt 0}
h2{color:#0EA5E9;font-size:18pt;margin:0 0 30pt 0;font-weight:normal}
.meta{color:#94A3B8;font-size:11pt;margin:0}
.tag{display:inline-block;background:#1E293B;border:1pt solid #334155;border-radius:4pt;padding:4pt 10pt;margin:3pt 4pt 3pt 0}
.tags{margin-top:20pt}
</style></head><body>
<div class="top-bar"></div>
<div class="content">
<h1>OCR Microservices Pipeline</h1>
<h2>Event-Driven Architecture Design Spec</h2>
<p class="meta">Cloud Agnostic | GPU-Accelerated | Industry-Pluggable</p>
<div class="tags">
<div class="tag"><p style="color:#0EA5E9;font-size:9pt;margin:0">Surya OCR</p></div>
<div class="tag"><p style="color:#F97316;font-size:9pt;margin:0">LightOnOCR</p></div>
<div class="tag"><p style="color:#22C55E;font-size:9pt;margin:0">Redis Streams</p></div>
<div class="tag"><p style="color:#A855F7;font-size:9pt;margin:0">Kubernetes</p></div>
</div>
</div>
</body></html>`);

  // Slide 2: Design Principles
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide02.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 15pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.grid{display:flex;flex-wrap:wrap;padding:0 30pt;gap:10pt}
.card{background:#1E293B;border-radius:6pt;padding:12pt;width:305pt;border-left:4pt solid #0EA5E9}
.card h2{color:#0EA5E9;font-size:12pt;margin:0 0 4pt 0}
.card p{color:#94A3B8;font-size:9pt;margin:0;line-height:1.3}
.card:nth-child(2){border-left-color:#F97316}
.card:nth-child(2) h2{color:#F97316}
.card:nth-child(3){border-left-color:#22C55E}
.card:nth-child(3) h2{color:#22C55E}
.card:nth-child(4){border-left-color:#A855F7}
.card:nth-child(4) h2{color:#A855F7}
</style></head><body>
<div class="header"><h1>Design Principles</h1><div class="bar"></div></div>
<div class="grid">
<div class="card"><h2>Cloud Agnostic</h2><p>Runs on any K8s provider: EKS, GKE, AKS, or bare metal. No vendor lock-in except S3 for object storage.</p></div>
<div class="card"><h2>Event-Driven</h2><p>Redis Streams connects all services. GPU pods pull work at their own pace with natural backpressure.</p></div>
<div class="card"><h2>GPU-Efficient</h2><p>Surya batches pages in single GPU calls. LightOnOCR handles only handwriting crops. Two dedicated A100 24GB pods.</p></div>
<div class="card"><h2>Industry-Pluggable</h2><p>Document Validator and Post-Extraction are swappable per vertical: medical, legal, finance, insurance.</p></div>
</div>
</body></html>`);

  // Slide 3: 7 Microservices
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide03.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.services{padding:0 30pt;display:flex;flex-direction:column;gap:6pt}
.svc{display:flex;align-items:center;background:#1E293B;border-radius:4pt;padding:8pt 14pt;gap:12pt}
.num{background:#0EA5E9;color:#0F172A;font-size:11pt;font-weight:bold;width:22pt;height:22pt;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.svc-name{width:140pt;flex-shrink:0}
.svc-name p{color:#F8FAFC;font-size:11pt;margin:0;font-weight:bold}
.svc-type{width:80pt;flex-shrink:0}
.svc-type p{font-size:9pt;margin:0}
.cpu p{color:#0EA5E9}
.gpu p{color:#22C55E}
.svc-desc p{color:#94A3B8;font-size:9pt;margin:0}
.svc:nth-child(5) .num,.svc:nth-child(6) .num{background:#22C55E}
</style></head><body>
<div class="header"><h1>7 Microservices</h1><div class="bar"></div></div>
<div class="services">
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">1</p></div><div class="svc-name"><p>Gateway API</p></div><div class="svc-type cpu"><p>CPU | 2-5 replicas</p></div><div class="svc-desc"><p>Upload endpoint, document dedup, job tracking, status webhook</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">2</p></div><div class="svc-name"><p>Prep Service</p></div><div class="svc-type cpu"><p>CPU | 2-8 replicas</p></div><div class="svc-desc"><p>PDF type detection, page rendering, image cleanup, digital text extraction</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">3</p></div><div class="svc-name"><p>Document Validator</p></div><div class="svc-type cpu"><p>CPU | 2-4 replicas</p></div><div class="svc-desc"><p>Industry-pluggable classification, reject non-target documents early</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">4</p></div><div class="svc-name"><p>Orchestrator</p></div><div class="svc-type cpu"><p>CPU | 2-4 replicas</p></div><div class="svc-desc"><p>Layout-driven region routing, GPU fan-out, result merging in reading order</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">5</p></div><div class="svc-name"><p>Surya GPU</p></div><div class="svc-type gpu"><p>A100 24GB | Fixed</p></div><div class="svc-desc"><p>Layout analysis + batch OCR for printed text and tables</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">6</p></div><div class="svc-name"><p>LightOnOCR GPU</p></div><div class="svc-type gpu"><p>A100 24GB | Fixed</p></div><div class="svc-desc"><p>VLM-based handwriting OCR, outputs HTML-formatted text</p></div></div>
<div class="svc"><div class="num"><p style="margin:0;color:#0F172A;font-size:11pt">7</p></div><div class="svc-name"><p>Post-Extraction</p></div><div class="svc-type cpu"><p>CPU | 2-6 replicas</p></div><div class="svc-desc"><p>Normalize mixed OCR output to structured JSON, industry-pluggable templates</p></div></div>
</div>
</body></html>`);

  // Slide 4: Architecture Flow
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide04.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.flow{padding:10pt 25pt;display:flex;flex-direction:column;align-items:center;gap:6pt}
.row{display:flex;align-items:center;gap:8pt}
.box{border-radius:5pt;padding:8pt 14pt;text-align:center}
.box p{margin:0;font-size:9pt}
.cpu-box{background:#1E293B;border:1.5pt solid #0EA5E9}
.cpu-box p{color:#0EA5E9}
.gpu-box{background:#1E293B;border:1.5pt solid #22C55E}
.gpu-box p{color:#22C55E}
.infra-box{background:#1E293B;border:1.5pt solid #F97316}
.infra-box p{color:#F97316}
.arrow{color:#94A3B8;font-size:14pt}
.arrow p{margin:0;color:#94A3B8;font-size:14pt}
.split-row{display:flex;gap:30pt;align-items:flex-start;margin-top:4pt}
.branch{display:flex;flex-direction:column;align-items:center;gap:6pt}
.label p{color:#94A3B8;font-size:8pt;margin:0;font-style:italic}
</style></head><body>
<div class="header"><h1>Architecture Flow</h1><div class="bar"></div></div>
<div class="flow">
<div class="row">
<div class="box cpu-box"><p>Upload</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box infra-box"><p>Redis Stream</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Prep Service</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Validator</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Orchestrator</p></div>
</div>
<div class="arrow"><p>&#8595;</p></div>
<div class="row">
<div class="box gpu-box" style="padding:10pt 20pt"><p>Surya Layout</p><p style="font-size:8pt;color:#94A3B8">(A100 GPU)</p></div>
</div>
<div class="arrow"><p>&#8595;</p></div>
<div class="row"><div class="label"><p>Orchestrator routes by region type</p></div></div>
<div class="split-row">
<div class="branch">
<div class="box gpu-box"><p>Surya OCR</p><p style="font-size:8pt;color:#94A3B8">Printed text + tables</p></div>
<div class="label"><p>Full page + bbox</p></div>
</div>
<div class="branch">
<div class="box gpu-box" style="border-color:#F97316"><p style="color:#F97316">LightOnOCR</p><p style="font-size:8pt;color:#94A3B8">Handwriting crops</p></div>
<div class="label"><p>Pre-cropped regions</p></div>
</div>
</div>
<div class="arrow"><p>&#8595;</p></div>
<div class="row">
<div class="box cpu-box"><p>Orchestrator Merge</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Post-Extraction</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box infra-box"><p>Structured JSON</p></div>
</div>
</div>
</body></html>`);

  // Slide 5: Redis Streams Data Flow — placeholder for table
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide05.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.subtitle{color:#94A3B8;font-size:11pt;margin:6pt 0 0 0}
.table-area{padding:8pt 30pt}
<div id="streams-table" class="placeholder" style="width:660pt;height:290pt;background:#1E293B;border-radius:6pt"></div>
</style></head><body>
<div class="header"><h1>Redis Streams — Data Flow</h1><div class="bar"></div><p class="subtitle">Lightweight metadata on Redis, heavy data on S3</p></div>
<div class="table-area"><div id="streams-table" class="placeholder" style="width:660pt;height:290pt;background:#1E293B;border-radius:6pt"></div></div>
</body></html>`);

  // Slide 6: End-to-End Lifecycle
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide06.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:20pt 40pt 8pt 40pt}
h1{color:#F8FAFC;font-size:22pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.steps{padding:6pt 25pt;display:flex;flex-direction:column;gap:4pt}
.step{display:flex;align-items:flex-start;gap:10pt}
.step-num{background:#0EA5E9;color:#0F172A;font-size:9pt;font-weight:bold;min-width:18pt;height:18pt;border-radius:50%;display:flex;align-items:center;justify-content:center;margin-top:2pt;flex-shrink:0}
.step-num p{margin:0;color:#0F172A;font-size:9pt}
.step-text p{color:#94A3B8;font-size:9pt;margin:0;line-height:1.3}
.step-text p span{font-weight:bold}
.gpu-step .step-num{background:#22C55E}
</style></head><body>
<div class="header"><h1>End-to-End Lifecycle</h1><div class="bar"></div></div>
<div class="steps">
<div class="step"><div class="step-num"><p>1</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Gateway</span> — Upload to S3, hash check for dedup, publish to jobs:incoming</p></div></div>
<div class="step"><div class="step-num"><p>2</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Prep</span> — Detect PDF type, render pages at adaptive DPI, quality analysis, preprocess if score &lt; 70</p></div></div>
<div class="step"><div class="step-num"><p>3</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Validator</span> — Classify document type (prescription, lab report, etc.), reject non-target</p></div></div>
<div class="step"><div class="step-num"><p>4</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Orchestrator</span> — Dispatch all page images to Surya for layout analysis</p></div></div>
<div class="step gpu-step"><div class="step-num"><p>5</p></div><div class="step-text"><p><span style="color:#22C55E;font-weight:bold">Surya Layout</span> — Batch all pages in ONE GPU call, identify regions: text, handwriting, table, figure</p></div></div>
<div class="step"><div class="step-num"><p>6</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Orchestrator</span> — Route printed regions to Surya OCR (page + bbox), crop handwriting to LightOnOCR</p></div></div>
<div class="step gpu-step"><div class="step-num"><p>7</p></div><div class="step-text"><p><span style="color:#22C55E;font-weight:bold">Surya OCR</span> — Batch all printed regions in ONE GPU call, return text + confidence per region</p></div></div>
<div class="step gpu-step"><div class="step-num"><p>8</p></div><div class="step-text"><p><span style="color:#F97316;font-weight:bold">LightOnOCR</span> — Process handwriting crops via VLM inference, return HTML-formatted text</p></div></div>
<div class="step"><div class="step-num"><p>9</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Orchestrator</span> — Collect all region results, merge in reading order (top-to-bottom, left-to-right)</p></div></div>
<div class="step"><div class="step-num"><p>10</p></div><div class="step-text"><p><span style="color:#0EA5E9;font-weight:bold">Post-Extraction</span> — Normalize mixed text/HTML, apply industry template, output structured JSON</p></div></div>
</div>
</body></html>`);

  // Slide 7: Surya GPU Service
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide07.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#22C55E;width:60pt;margin-top:8pt}
.content{display:flex;padding:0 30pt;gap:20pt}
.left{flex:1}
.right{flex:1}
.card{background:#1E293B;border-radius:6pt;padding:14pt;margin-bottom:10pt}
.card h2{color:#22C55E;font-size:12pt;margin:0 0 8pt 0}
.card p{color:#94A3B8;font-size:9pt;margin:0 0 4pt 0;line-height:1.4}
.mem-row{display:flex;justify-content:space-between;padding:3pt 0;border-bottom:1pt solid #334155}
.mem-row p{margin:0;font-size:9pt}
.mem-label p{color:#94A3B8}
.mem-val p{color:#F8FAFC}
.highlight p{color:#22C55E;font-weight:bold}
</style></head><body>
<div class="header"><h1>Surya GPU Service — A100 24GB</h1><div class="bar"></div></div>
<div class="content">
<div class="left">
<div class="card">
<h2>Architecture</h2>
<p>Single pod, two operations on shared GPU memory:</p>
<ul style="color:#94A3B8;font-size:9pt;margin:6pt 0;padding-left:16pt">
<li><p style="color:#94A3B8;font-size:9pt;margin:2pt 0">Shared FoundationPredictor (4-6 GB)</p></li>
<li><p style="color:#94A3B8;font-size:9pt;margin:2pt 0">RecognitionPredictor (shares foundation)</p></li>
<li><p style="color:#94A3B8;font-size:9pt;margin:2pt 0">DetectionPredictor (2 GB)</p></li>
<li><p style="color:#94A3B8;font-size:9pt;margin:2pt 0">LayoutPredictor (shares foundation)</p></li>
</ul>
</div>
<div class="card">
<h2>Concurrency Model</h2>
<p>Single-threaded async event loop with priority queue. OCR takes priority over layout. No lock contention.</p>
</div>
</div>
<div class="right">
<div class="card">
<h2>VRAM Budget</h2>
<div class="mem-row"><div class="mem-label"><p>FoundationPredictor</p></div><div class="mem-val"><p>4-6 GB</p></div></div>
<div class="mem-row"><div class="mem-label"><p>Recognition + Detection</p></div><div class="mem-val"><p>3 GB</p></div></div>
<div class="mem-row"><div class="mem-label"><p>LayoutPredictor</p></div><div class="mem-val"><p>1 GB</p></div></div>
<div class="mem-row"><div class="mem-label"><p>Batch buffers</p></div><div class="mem-val"><p>8-10 GB</p></div></div>
<div class="mem-row highlight"><div class="mem-label"><p style="color:#22C55E">Headroom</p></div><div class="mem-val"><p>4-6 GB</p></div></div>
</div>
<div class="card">
<h2>Batch Sizes (24GB)</h2>
<p>Detection: 128 | Recognition: 256</p>
<p>Layout: 16 pages/batch | OCR: 64 regions/batch</p>
<p>Timeout: 500ms collect window</p>
</div>
</div>
</div>
</body></html>`);

  // Slide 8: LightOnOCR GPU Service
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide08.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#F97316;width:60pt;margin-top:8pt}
.content{display:flex;padding:0 30pt;gap:20pt}
.left{flex:1}
.right{flex:1}
.card{background:#1E293B;border-radius:6pt;padding:14pt;margin-bottom:10pt}
.card h2{color:#F97316;font-size:12pt;margin:0 0 8pt 0}
.card p{color:#94A3B8;font-size:9pt;margin:0 0 4pt 0;line-height:1.4}
.stat-row{display:flex;gap:10pt;margin-top:8pt}
.stat{background:#334155;border-radius:4pt;padding:10pt;flex:1;text-align:center}
.stat h3{color:#F97316;font-size:18pt;margin:0}
.stat p{color:#94A3B8;font-size:8pt;margin:4pt 0 0 0}
</style></head><body>
<div class="header"><h1>LightOnOCR GPU Service — A100 24GB</h1><div class="bar"></div></div>
<div class="content">
<div class="left">
<div class="card">
<h2>Model Details</h2>
<p>LightOnOCR-2-1B: 1B parameter VLM built on Mistral-3 vision-language backbone, fine-tuned for OCR.</p>
<p>Uses bfloat16 on CUDA for optimal speed/memory balance.</p>
<p>HuggingFace transformers direct inference (no vLLM).</p>
</div>
<div class="card">
<h2>When It Fires</h2>
<p>Only for handwriting regions identified by Surya layout analysis. Receives pre-cropped region images, not full pages.</p>
<p>Typically 5-10% of regions in a medical document.</p>
</div>
</div>
<div class="right">
<div class="card">
<h2>VRAM Budget</h2>
<p>Model (bfloat16): ~2 GB</p>
<p>Processor + KV cache: ~2-4 GB</p>
<p style="color:#22C55E;font-weight:bold">Headroom: ~18 GB (dynamic batching possible)</p>
</div>
<div class="card">
<h2>Output Format</h2>
<p>Returns HTML-formatted text — preserves table structures, formatting. Post-Extraction normalizes to JSON.</p>
</div>
<div class="stat-row">
<div class="stat"><h3>1-3s</h3><p>per crop (A100)</p></div>
<div class="stat"><h3>HTML</h3><p>output format</p></div>
<div class="stat"><h3>4-8</h3><p>concurrent crops</p></div>
</div>
</div>
</div>
</body></html>`);

  // Slide 9: Smart Region Routing
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide09.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#A855F7;width:60pt;margin-top:8pt}
.content{padding:8pt 30pt;display:flex;gap:20pt}
.left{flex:1}
.right{flex:1;display:flex;flex-direction:column;gap:10pt}
.route{background:#1E293B;border-radius:6pt;padding:8pt;display:flex;align-items:center;gap:10pt;margin-bottom:4pt}
.route-label{background:#334155;border-radius:4pt;padding:4pt 10pt;min-width:90pt;text-align:center}
.route-label p{margin:0;font-size:9pt;color:#F8FAFC}
.route-arrow p{margin:0;color:#94A3B8;font-size:12pt}
.route-dest p{margin:0;font-size:9pt}
.surya-dest p{color:#22C55E}
.vlm-dest p{color:#F97316}
.skip-dest p{color:#94A3B8}
.note{background:#1E293B;border-radius:6pt;padding:10pt;border-left:4pt solid #A855F7}
.note h2{color:#A855F7;font-size:11pt;margin:0 0 4pt 0}
.note p{color:#94A3B8;font-size:8pt;margin:0 0 3pt 0;line-height:1.3}
</style></head><body>
<div class="header"><h1>Smart Region Routing</h1><div class="bar"></div></div>
<div class="content">
<div class="left">
<div class="route"><div class="route-label"><p>Text / Paragraph</p></div><div class="route-arrow"><p>&#8594;</p></div><div class="surya-dest"><p>Surya OCR (page + bbox)</p></div></div>
<div class="route"><div class="route-label"><p>Title / Header</p></div><div class="route-arrow"><p>&#8594;</p></div><div class="surya-dest"><p>Surya OCR (page + bbox)</p></div></div>
<div class="route"><div class="route-label"><p>Table</p></div><div class="route-arrow"><p>&#8594;</p></div><div class="surya-dest"><p>Surya OCR (page + bbox)</p></div></div>
<div class="route"><div class="route-label" style="background:#F97316"><p>Handwriting</p></div><div class="route-arrow"><p>&#8594;</p></div><div class="vlm-dest"><p>LightOnOCR (pre-cropped)</p></div></div>
<div class="route"><div class="route-label" style="background:#334155"><p>Figure / Image</p></div><div class="route-arrow"><p>&#8594;</p></div><div class="skip-dest"><p>Skip (no OCR needed)</p></div></div>
</div>
<div class="right">
<div class="note">
<h2>Key Insight</h2>
<p>Printed regions send full page images + bounding box coordinates. Surya crops internally — no extra S3 uploads needed.</p>
<p>Only handwriting regions are pre-cropped by the Orchestrator and uploaded to S3 as isolated images for the VLM.</p>
</div>
<div class="note" style="border-left-color:#22C55E">
<h2 style="color:#22C55E">Merge Strategy</h2>
<p>All region results collected by Orchestrator. Merged in spatial reading order: sort by page number, then by bbox position (top-to-bottom, left-to-right).</p>
<p>Each region tagged with source (surya/lightonocr/pymupdf) and format (plain/html).</p>
</div>
</div>
</div>
</body></html>`);

  // Slide 10: Kubernetes Deployment — placeholder for table
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide10.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#A855F7;width:60pt;margin-top:8pt}
.content{padding:8pt 30pt;display:flex;gap:20pt}
.left{flex:1.2}
.right{flex:0.8;display:flex;flex-direction:column;gap:10pt}
.pool{background:#1E293B;border-radius:6pt;padding:10pt;margin-bottom:6pt}
.pool h2{font-size:11pt;margin:0 0 4pt 0}
.pool p{color:#94A3B8;font-size:8pt;margin:0 0 2pt 0}
.note{background:#1E293B;border-radius:6pt;padding:10pt;border-left:4pt solid #0EA5E9}
.note h2{color:#0EA5E9;font-size:10pt;margin:0 0 4pt 0}
.note p{color:#94A3B8;font-size:8pt;margin:0 0 2pt 0;line-height:1.3}
</style></head><body>
<div class="header"><h1>Kubernetes Deployment</h1><div class="bar"></div></div>
<div class="content">
<div class="left">
<div class="pool"><h2 style="color:#0EA5E9">CPU Node Pool</h2><p>Instance: General purpose (c6i.xlarge)</p><p>Auto-scale: 2-10 nodes</p><p>Services: Gateway, Prep, Validator, Orchestrator, Post-Extraction, Redis</p><p>Scaling: KEDA watching Redis Stream queue depths</p></div>
<div class="pool"><h2 style="color:#22C55E">GPU Node Pool — Surya</h2><p>Instance: A100 24GB GPU</p><p>Nodes: 1 (fixed)</p><p>Startup probe: 120s timeout (model loading)</p><p>Readiness: Redis connection + models loaded in VRAM</p></div>
<div class="pool"><h2 style="color:#F97316">GPU Node Pool — LightOnOCR</h2><p>Instance: A100 24GB GPU</p><p>Nodes: 1 (fixed)</p><p>Startup probe: 120s timeout (model loading)</p><p>Readiness: Redis connection + model loaded in VRAM</p></div>
</div>
<div class="right">
<div class="note"><h2>Auto-Scaling</h2><p>CPU services scale via KEDA on Redis Stream lengths. GPU pods are fixed — scaling GPU = capacity decision, not auto-scale.</p></div>
<div class="note" style="border-left-color:#22C55E"><h2 style="color:#22C55E">GPU Lifecycle</h2><p>Startup: Load models, warm-up inference, mark ready.</p><p>Running: Consume streams, batch process.</p><p>Shutdown: Finish batch, clear VRAM.</p><p>OOM: K8s restarts, batch size reduced via env var.</p></div>
</div>
</div>
</body></html>`);

  // Slide 11: Performance — placeholder for table
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide11.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.subtitle{color:#94A3B8;font-size:11pt;margin:6pt 0 0 0}
.table-area{padding:8pt 30pt;display:flex;gap:20pt}
.left{flex:1.2}
.right{flex:0.8;display:flex;flex-direction:column;gap:10pt}
.stat-big{background:#1E293B;border-radius:6pt;padding:18pt;text-align:center}
.stat-big h2{color:#22C55E;font-size:32pt;margin:0}
.stat-big p{color:#94A3B8;font-size:10pt;margin:4pt 0 0 0}
.compare{background:#1E293B;border-radius:6pt;padding:14pt;text-align:center}
.compare p{color:#94A3B8;font-size:10pt;margin:0 0 4pt 0}
</style></head><body>
<div class="header"><h1>Performance Estimates</h1><div class="bar"></div><p class="subtitle">10-page scanned medical PDF benchmark</p></div>
<div class="table-area">
<div class="left"><div id="perf-table" class="placeholder" style="width:400pt;height:280pt;background:#1E293B;border-radius:6pt"></div></div>
<div class="right">
<div class="stat-big"><h2>~3.5s</h2><p>Total pipeline time</p></div>
<div class="stat-big" style="background:#334155"><h2 style="color:#0EA5E9">3x</h2><p>faster than monolith</p></div>
<div class="compare"><p>Monolith: ~10s sequential</p><p>Microservices: ~3.5s parallel</p></div>
</div>
</div>
</body></html>`);

  // Slide 12: Tech Stack
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide12.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 12pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.grid{display:flex;flex-wrap:wrap;padding:8pt 30pt;gap:10pt}
.item{background:#1E293B;border-radius:6pt;padding:10pt 14pt;width:200pt;display:flex;align-items:center;gap:10pt}
.item-label p{color:#94A3B8;font-size:9pt;margin:0}
.item-val p{color:#F8FAFC;font-size:10pt;margin:0;font-weight:bold}
</style></head><body>
<div class="header"><h1>Technology Stack</h1><div class="bar"></div></div>
<div class="grid">
<div class="item"><div class="item-label"><p>Language</p></div><div class="item-val"><p>Python 3.12</p></div></div>
<div class="item"><div class="item-label"><p>API Framework</p></div><div class="item-val"><p>FastAPI</p></div></div>
<div class="item"><div class="item-label"><p>Message Bus</p></div><div class="item-val"><p>Redis Streams</p></div></div>
<div class="item"><div class="item-label"><p>Object Storage</p></div><div class="item-val"><p>S3</p></div></div>
<div class="item"><div class="item-label"><p>Results DB</p></div><div class="item-val"><p>PostgreSQL</p></div></div>
<div class="item"><div class="item-label"><p>Orchestration</p></div><div class="item-val"><p>Kubernetes</p></div></div>
<div class="item"><div class="item-label"><p>Auto-scaling</p></div><div class="item-val"><p>KEDA</p></div></div>
<div class="item"><div class="item-label"><p>OCR (printed)</p></div><div class="item-val"><p>Surya OCR</p></div></div>
<div class="item"><div class="item-label"><p>OCR (handwriting)</p></div><div class="item-val"><p>LightOnOCR 1B</p></div></div>
<div class="item"><div class="item-label"><p>PDF Processing</p></div><div class="item-val"><p>PyMuPDF</p></div></div>
<div class="item"><div class="item-label"><p>Image Processing</p></div><div class="item-val"><p>OpenCV + PIL</p></div></div>
<div class="item"><div class="item-label"><p>GPU Hardware</p></div><div class="item-val"><p>A100 24GB x 2</p></div></div>
<div class="item"><div class="item-label"><p>Monitoring</p></div><div class="item-val"><p>Prometheus + Grafana</p></div></div>
<div class="item"><div class="item-label"><p>Container</p></div><div class="item-val"><p>Docker</p></div></div>
</div>
</body></html>`);

  // Slide 13: FHIR Conversion Service Overview
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide13.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 10pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.sub{color:#94A3B8;font-size:11pt;margin:6pt 0 0 0}
.bar{height:3pt;background:#A855F7;width:60pt;margin-top:8pt}
.boxes{display:flex;padding:10pt 30pt;gap:16pt}
.box{flex:1;background:#1E293B;border-radius:6pt;padding:14pt;border-top:4pt solid #A855F7}
.box h2{color:#A855F7;font-size:13pt;margin:0 0 8pt 0}
.box p{color:#94A3B8;font-size:9pt;margin:0 0 5pt 0;line-height:1.4}
.box .highlight{color:#0EA5E9;font-weight:bold}
.box .val{color:#22C55E;font-weight:bold}
.box:nth-child(2){border-top-color:#F97316}
.box:nth-child(2) h2{color:#F97316}
.bottom-bar{margin:8pt 30pt 0 30pt;background:#1E293B;border-radius:6pt;padding:10pt 16pt;text-align:center}
.bottom-bar p{color:#94A3B8;font-size:10pt;margin:0}
</style></head><body>
<div class="header"><h1>FHIR Conversion Service</h1><p class="sub">ABDM HI Type Classification + Structured Extraction</p><div class="bar"></div></div>
<div class="boxes">
<div class="box">
<h2>Step 1: Classify</h2>
<p><span class="highlight">Model:</span> BioLORD-2023 (sentence-transformers)</p>
<p><span class="highlight">Runtime:</span> CPU only</p>
<p><span class="highlight">Latency:</span> <span class="val">~15ms</span></p>
<p><span class="highlight">Fallback:</span> Cascade to Gemma 3 if confidence &lt; threshold</p>
<p>Cosine similarity against 8 ABDM HI type embeddings. Fast, lightweight, no GPU needed.</p>
</div>
<div class="box">
<h2>Step 2: Extract</h2>
<p><span class="highlight">Model:</span> Gemma 3 27B via vLLM</p>
<p><span class="highlight">Runtime:</span> A100 GPU (vLLM server)</p>
<p><span class="highlight">Latency:</span> <span class="val">~8-12s</span></p>
<p><span class="highlight">Framework:</span> DSPy modules</p>
<p>Type-specific prompt templates with structured JSON output. Schema validation per HI type.</p>
</div>
</div>
<div class="bottom-bar"><p><span style="color:#0EA5E9;font-weight:bold">Replaces Post-Extraction</span> &nbsp;|&nbsp; <span style="color:#22C55E;font-weight:bold">8 HI Types</span> &nbsp;|&nbsp; <span style="color:#F97316;font-weight:bold">3 Input Paths</span></p></div>
</body></html>`);

  // Slide 14: Two-Step Processing Flow
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide14.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 10pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#A855F7;width:60pt;margin-top:8pt}
.flow{padding:8pt 20pt;display:flex;flex-direction:column;align-items:center;gap:5pt}
.row{display:flex;align-items:center;gap:6pt;flex-wrap:wrap;justify-content:center}
.box{border-radius:5pt;padding:6pt 10pt;text-align:center}
.box p{margin:0;font-size:8pt}
.cpu-box{background:#1E293B;border:1.5pt solid #0EA5E9}
.cpu-box p{color:#0EA5E9}
.gpu-box{background:#1E293B;border:1.5pt solid #22C55E}
.gpu-box p{color:#22C55E}
.infra-box{background:#1E293B;border:1.5pt solid #F97316}
.infra-box p{color:#F97316}
.check-box{background:#1E293B;border:1.5pt solid #A855F7}
.check-box p{color:#A855F7}
.arrow p{margin:0;color:#94A3B8;font-size:12pt}
.split{display:flex;gap:30pt;margin-top:2pt}
.branch{display:flex;flex-direction:column;align-items:center;gap:5pt;background:#1E293B;border-radius:6pt;padding:10pt 14pt}
.branch-title p{margin:0;font-size:9pt;font-weight:bold}
.hi-title p{color:#22C55E}
.lo-title p{color:#F97316}
</style></head><body>
<div class="header"><h1>Classification &#8594; Extraction Pipeline</h1><div class="bar"></div></div>
<div class="flow">
<div class="row">
<div class="box cpu-box"><p>OCR Text</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Normalize</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box" style="border-color:#A855F7"><p style="color:#A855F7">BioLORD Classify</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box check-box"><p>Confidence?</p></div>
</div>
<div class="split">
<div class="branch">
<div class="branch-title hi-title"><p>High Confidence (&gt; 0.7)</p></div>
<div class="row">
<div class="box cpu-box"><p>Load Template</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box gpu-box"><p>Gemma 3 Extract</p></div>
</div>
<div class="row">
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Validate JSON</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box infra-box"><p>S3 Output</p></div>
</div>
</div>
<div class="branch">
<div class="branch-title lo-title"><p>Low Confidence (&lt; 0.7)</p></div>
<div class="row">
<div class="box gpu-box"><p>Gemma 3 Classify</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Load Template</p></div>
</div>
<div class="row">
<div class="arrow"><p>&#8594;</p></div>
<div class="box gpu-box"><p>Gemma 3 Extract</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box cpu-box"><p>Validate JSON</p></div>
<div class="arrow"><p>&#8594;</p></div>
<div class="box infra-box"><p>S3 Output</p></div>
</div>
</div>
</div>
</div>
</body></html>`);

  // Slide 15: 8 HI Types
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide15.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:25pt 40pt 10pt 40pt}
h1{color:#F8FAFC;font-size:24pt;margin:0}
.bar{height:3pt;background:#A855F7;width:60pt;margin-top:8pt}
.grid{display:flex;flex-wrap:wrap;padding:6pt 25pt;gap:8pt}
.card{background:#1E293B;border-radius:6pt;padding:8pt 10pt;width:155pt;border-left:3pt solid #0EA5E9}
.card h2{font-size:9pt;margin:0 0 4pt 0;color:#0EA5E9}
.card p{color:#94A3B8;font-size:7pt;margin:0 0 2pt 0;line-height:1.3}
.card:nth-child(2){border-left-color:#F97316}
.card:nth-child(2) h2{color:#F97316}
.card:nth-child(3){border-left-color:#22C55E}
.card:nth-child(3) h2{color:#22C55E}
.card:nth-child(4){border-left-color:#A855F7}
.card:nth-child(4) h2{color:#A855F7}
.card:nth-child(5){border-left-color:#0EA5E9}
.card:nth-child(5) h2{color:#0EA5E9}
.card:nth-child(6){border-left-color:#F97316}
.card:nth-child(6) h2{color:#F97316}
.card:nth-child(7){border-left-color:#22C55E}
.card:nth-child(7) h2{color:#22C55E}
.card:nth-child(8){border-left-color:#94A3B8}
.card:nth-child(8) h2{color:#94A3B8}
</style></head><body>
<div class="header"><h1>ABDM Health Information Types</h1><div class="bar"></div></div>
<div class="grid">
<div class="card"><h2>Diagnostic Report</h2><p>Lab name, test panels, results, reference ranges, abnormal flags, methodology</p></div>
<div class="card"><h2>Discharge Summary</h2><p>Admission/discharge dates, diagnosis, procedures, medications at discharge, follow-up</p></div>
<div class="card"><h2>Health Document Record</h2><p>General health documents, clinical notes, referral letters, certificates</p></div>
<div class="card"><h2>Immunization Record</h2><p>Vaccine name, dose number, date administered, batch/lot, next due date</p></div>
<div class="card"><h2>OP Consultation</h2><p>Chief complaint, vitals, examination findings, diagnosis, treatment plan</p></div>
<div class="card"><h2>Prescription</h2><p>Medications, dosage, frequency, duration, route, refill instructions</p></div>
<div class="card"><h2>Wellness Record</h2><p>BMI, blood pressure, sugar levels, lifestyle data, preventive screenings</p></div>
<div class="card"><h2>UNKNOWN</h2><p>Fallback type for unclassifiable documents. Generic key-value extraction applied.</p></div>
</div>
</body></html>`);

  // Slide 16: Updated System Architecture
  fs.writeFileSync(path.join(SLIDES_DIR, 'slide16.html'), `<!DOCTYPE html><html><head><style>
html{background:#0F172A}body{width:720pt;height:405pt;margin:0;padding:0;font-family:Arial,sans-serif;display:flex;flex-direction:column;background-image:url('bg-dark.png');background-size:cover}
.header{padding:20pt 40pt 8pt 40pt}
h1{color:#F8FAFC;font-size:22pt;margin:0}
.sub{color:#94A3B8;font-size:10pt;margin:4pt 0 0 0}
.bar{height:3pt;background:#0EA5E9;width:60pt;margin-top:8pt}
.services{padding:4pt 25pt;display:flex;flex-direction:column;gap:4pt}
.svc{display:flex;align-items:center;background:#1E293B;border-radius:4pt;padding:6pt 12pt;gap:10pt}
.num{background:#0EA5E9;color:#0F172A;font-size:10pt;font-weight:bold;width:20pt;height:20pt;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0}
.num p{margin:0;color:#0F172A;font-size:10pt}
.svc-name{width:160pt;flex-shrink:0}
.svc-name p{color:#F8FAFC;font-size:10pt;margin:0;font-weight:bold}
.svc-type{width:100pt;flex-shrink:0}
.svc-type p{font-size:8pt;margin:0}
.cpu p{color:#0EA5E9}
.gpu p{color:#22C55E}
.svc-desc p{color:#94A3B8;font-size:8pt;margin:0}
.svc:nth-child(5) .num,.svc:nth-child(6) .num{background:#22C55E}
.svc:nth-child(7) .num{background:#A855F7}
.svc:nth-child(8) .num{background:#F97316}
.new-tag{background:#A855F7;color:#F8FAFC;font-size:7pt;padding:1pt 5pt;border-radius:3pt}
</style></head><body>
<div class="header"><h1>Complete System — 8 Services, 3 GPUs</h1><p class="sub">Updated architecture with FHIR Conversion Service</p><div class="bar"></div></div>
<div class="services">
<div class="svc"><div class="num"><p>1</p></div><div class="svc-name"><p>Gateway API</p></div><div class="svc-type cpu"><p>CPU | 2-5 replicas</p></div><div class="svc-desc"><p>Upload, dedup, job tracking, status webhook</p></div></div>
<div class="svc"><div class="num"><p>2</p></div><div class="svc-name"><p>Prep Service</p></div><div class="svc-type cpu"><p>CPU | 2-8 replicas</p></div><div class="svc-desc"><p>PDF detection, page rendering, image cleanup</p></div></div>
<div class="svc"><div class="num"><p>3</p></div><div class="svc-name"><p>Document Validator</p></div><div class="svc-type cpu"><p>CPU | 2-4 replicas</p></div><div class="svc-desc"><p>Industry-pluggable classification, reject non-target</p></div></div>
<div class="svc"><div class="num"><p>4</p></div><div class="svc-name"><p>Orchestrator</p></div><div class="svc-type cpu"><p>CPU | 2-4 replicas</p></div><div class="svc-desc"><p>Layout-driven routing, GPU fan-out, result merging</p></div></div>
<div class="svc"><div class="num"><p>5</p></div><div class="svc-name"><p>Surya GPU</p></div><div class="svc-type gpu"><p>A100 24GB (#1)</p></div><div class="svc-desc"><p>Layout analysis + batch OCR for printed text and tables</p></div></div>
<div class="svc"><div class="num"><p>6</p></div><div class="svc-name"><p>LightOnOCR GPU</p></div><div class="svc-type gpu"><p>A100 24GB (#2)</p></div><div class="svc-desc"><p>VLM-based handwriting OCR, HTML-formatted output</p></div></div>
<div class="svc"><div class="num"><p>7</p></div><div class="svc-name"><p>FHIR Service (NEW)</p></div><div class="svc-type cpu"><p>CPU | 2-6 replicas</p></div><div class="svc-desc"><p>BioLORD classify + Gemma 3 extract, replaces Post-Extraction</p></div></div>
<div class="svc"><div class="num"><p>8</p></div><div class="svc-name"><p>vLLM Server (NEW)</p></div><div class="svc-type gpu"><p>A100 24GB (#3)</p></div><div class="svc-desc"><p>Gemma 3 27B inference server for classification fallback + extraction</p></div></div>
</div>
</body></html>`);

  // Now build the PPTX
  const pptx = new pptxgen();
  pptx.layout = 'LAYOUT_16x9';
  pptx.author = 'OCR Pipeline Team';
  pptx.title = 'OCR Microservices Pipeline Architecture';

  const slideFiles = [
    'slide01.html', 'slide02.html', 'slide03.html', 'slide04.html',
    'slide05.html', 'slide06.html', 'slide07.html', 'slide08.html',
    'slide09.html', 'slide10.html', 'slide11.html', 'slide12.html',
    'slide13.html', 'slide14.html', 'slide15.html', 'slide16.html'
  ];

  const placeholdersMap = {};
  for (const file of slideFiles) {
    const { slide, placeholders } = await html2pptx(path.join(SLIDES_DIR, file), pptx);
    placeholdersMap[file] = { slide, placeholders };
  }

  // Add table to slide 5 (Redis Streams)
  const s5 = placeholdersMap['slide05.html'];
  if (s5.placeholders.length > 0) {
    const p = s5.placeholders[0];
    const streamData = [
      [
        { text: 'Stream', options: { fill: { color: '0EA5E9' }, color: '0F172A', bold: true, fontSize: 8 } },
        { text: 'Producer', options: { fill: { color: '0EA5E9' }, color: '0F172A', bold: true, fontSize: 8 } },
        { text: 'Consumer', options: { fill: { color: '0EA5E9' }, color: '0F172A', bold: true, fontSize: 8 } }
      ],
      ['jobs:incoming', 'Gateway', 'Prep Service'],
      ['jobs:prepped', 'Prep Service', 'Validator'],
      ['jobs:validated', 'Validator', 'Orchestrator'],
      ['jobs:layout', 'Orchestrator', 'Surya GPU'],
      ['jobs:layout:results', 'Surya GPU', 'Orchestrator'],
      ['jobs:ocr:surya', 'Orchestrator', 'Surya GPU'],
      ['jobs:ocr:lightonocr', 'Orchestrator', 'LightOnOCR'],
      ['jobs:ocr:results', 'Surya / LightOnOCR', 'Orchestrator'],
      ['jobs:merge:complete', 'Orchestrator', 'Post-Extraction'],
      ['jobs:done', 'Post-Extraction', 'Gateway']
    ];
    s5.slide.addTable(streamData, {
      x: p.x, y: p.y, w: p.w, h: p.h,
      colW: [3.2, 2.8, 3.2],
      border: { pt: 0.5, color: '334155' },
      color: 'F8FAFC', fontSize: 8,
      fill: { color: '1E293B' },
      align: 'left', valign: 'middle',
      rowH: [0.35, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
    });
  }

  // Add table to slide 11 (Performance)
  const s11 = placeholdersMap['slide11.html'];
  if (s11.placeholders.length > 0) {
    const p = s11.placeholders[0];
    const perfData = [
      [
        { text: 'Phase', options: { fill: { color: '0EA5E9' }, color: '0F172A', bold: true, fontSize: 9 } },
        { text: 'Time', options: { fill: { color: '0EA5E9' }, color: '0F172A', bold: true, fontSize: 9 } }
      ],
      ['Gateway + S3 upload', '~200ms'],
      ['Prep (render + cleanup)', '~500ms'],
      ['Document Validator', '~100ms'],
      ['Surya Layout (10 pages)', '~200ms'],
      ['Orchestrator routing', '~50ms'],
      ['Surya OCR (~25 regions)', '~500ms'],
      ['LightOnOCR (1 crop)', '~2s'],
      ['Orchestrator merge', '~50ms'],
      ['Post-Extraction', '~200ms']
    ];
    s11.slide.addTable(perfData, {
      x: p.x, y: p.y, w: p.w, h: p.h,
      colW: [3.5, 2.0],
      border: { pt: 0.5, color: '334155' },
      color: 'F8FAFC', fontSize: 9,
      fill: { color: '1E293B' },
      align: 'left', valign: 'middle',
      rowH: [0.35, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3]
    });
  }

  await pptx.writeFile({ fileName: OUT });
  console.log(`Presentation saved to: ${OUT}`);
}

buildSlides().catch(e => { console.error(e); process.exit(1); });
